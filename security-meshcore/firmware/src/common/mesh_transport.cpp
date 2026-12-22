#include "mesh_transport.h"

#include <esp_system.h>
#include <frames.h>
#include <helpers/ArduinoHelpers.h>
#include <helpers/SimpleMeshTables.h>
#include <helpers/StaticPoolPacketManager.h>
#include <monocypher.h>
#include <string.h>
#include <target.h>

namespace {

constexpr char kChannelLabel[] = "SM1 channel";
constexpr size_t kChannelSecret = 16;
constexpr int8_t kMinTxDbm = -9;
#ifdef MAX_LORA_TX_POWER
constexpr int8_t kMaxTxDbm = MAX_LORA_TX_POWER;
#else
constexpr int8_t kMaxTxDbm = 22;
#endif
// Наибольший запрос (DATA 115 Б -> 128 Б AES + 5 Б MeshCore) и ответ (HS2 58 Б -> 64 + 5 Б).
constexpr int kMaxReqRaw = 136;
constexpr int kMaxRespRaw = 72;
constexpr uint32_t kRttMarginMs = 2000;

// Объекты MeshCore, нужные Mesh. Глобальные, чтобы быть готовыми к вызову конструктора
// MeshTransport (Dispatcher читает часы уже в конструкторе).
constexpr int kPoolSize = 16;
ArduinoMillis ms_clock;
StdRNG mesh_rng;   // только задержки MeshCore; Arduino random() = esp_random()
SimpleMeshTables tables;
StaticPoolPacketManager pool(kPoolSize);

}  // namespace

static_assert(sm::kMaxFrame <= MAX_GROUP_DATA_LENGTH, "kMaxFrame помещается в GRP_DATA");

extern RADIO_CLASS radio;

MeshTransport::MeshTransport() : mesh::Mesh(radio_driver, ms_clock, mesh_rng, rtc_clock, pool, tables) {
  memset(&ch_, 0, sizeof ch_);
  memset(&scope_, 0, sizeof scope_);
}

bool MeshTransport::begin(const sm::NetCode& net, sm::Rng* rng) {
  ready_ = false;
  asleep_ = false;
  rng_ = rng;
  memset(&scope_, 0, sizeof scope_);
  if (!sm::netFieldsValid(net)) return false;
  if (!radio_init()) {
    board.loRaFEMControl.setSleepModeEnable();
    return false;
  }
  // На Heltec V4.3 (KCT8103L) приёмный LNA в LoRaFEMControl по умолчанию выключен
  // (bypass, минус ~13..15 дБ чувствительности). Как в штатных прошивках MeshCore
  // (radio_fem_rxgain = 1), включаем LNA; на V4.2 (GC1109) вызов безопасен.
  board.loRaFEMControl.setLNAEnable(true);
  board.loRaFEMControl.setRxModeEnable();

  uint8_t h[64];
  crypto_blake2b_ctx ctx;
  crypto_blake2b_init(&ctx, sizeof h);
  crypto_blake2b_update(&ctx, (const uint8_t*)kChannelLabel, sizeof kChannelLabel - 1);
  crypto_blake2b_update(&ctx, net.base_pub, sizeof net.base_pub);
  crypto_blake2b_final(&ctx, h);
  memset(ch_.secret, 0, sizeof ch_.secret);
  memcpy(ch_.secret, h, kChannelSecret);
  crypto_wipe(h, sizeof h);
  mesh::Utils::sha256(ch_.hash, sizeof ch_.hash, ch_.secret, kChannelSecret);

  if (net.region[0] != '\0') {
    // Ключ публичного хэштег-региона MeshCore: SHA-256("#name")[0..15] (как TransportKeyStore::getAutoKeyFor).
    mesh::Utils::sha256(scope_.key, sizeof scope_.key,
                        (const uint8_t*)net.region, (int)strlen(net.region));
  }
  path_hash_size_ = net.path_hash_size;

  mesh::Mesh::begin();
  radio_driver.setParams(net.freq_khz / 1000.0f, net.bw_hz100 / 10.0f, net.sf, net.cr);
  int8_t tx_dbm = net.tx_dbm;
  if (tx_dbm < kMinTxDbm) tx_dbm = kMinTxDbm;
  if (tx_dbm > kMaxTxDbm) tx_dbm = kMaxTxDbm;
  tx_dbm_ = tx_dbm;
  radio_driver.setTxPower(tx_dbm);
  int scope_extra = scope_.isNull() ? 0 : 4;   // transport_codes[2] (4 байта) при ROUTE_TYPE_TRANSPORT_FLOOD
  uint32_t rtt = radio_driver.getEstAirtimeFor(kMaxReqRaw + scope_extra) +
                 radio_driver.getEstAirtimeFor(kMaxRespRaw + scope_extra);
  fast_retry_ms_ = rtt + rtt / 2 + kRttMarginMs;
  ready_ = true;
  return true;
}

bool MeshTransport::send(const uint8_t* frame, size_t n) {
  if (!ready_ || frame == nullptr || n == 0 || n > MAX_GROUP_DATA_LENGTH) return false;
  if (asleep_ && !setSleep(false)) return false;
  uint8_t padded[16];
  if (frame[0] == sm::kNoSess && n == sm::kHdrLen + sm::kNoSessBody) {
    // NOSESS без счётчика: соль в хвосте того же блока AES не меняет длину пакета в эфире
    // и не даёт SimpleMeshTables::wasSeen() отбросить повторный NOSESS на тот же sid.
    static_assert(sm::kHdrLen + sm::kNoSessBody + 4 <= sizeof(padded), "NOSESS + seq помещаются в блок");
    memcpy(padded, frame, n);
    sm::putU32(padded + n, ++nosess_seq_);
    if (rng_ != nullptr)
      rng_->fill(padded + n + 4, sizeof(padded) - n - 4);
    else
      esp_fill_random(padded + n + 4, sizeof(padded) - n - 4);
    frame = padded;
    n = sizeof(padded);
  }
  mesh::Packet* pkt = createGroupDatagram(PAYLOAD_TYPE_GRP_DATA, ch_, frame, n);
  if (pkt == nullptr) return false;
  // При нескольких базовых в одной сети ответ HS2 отправляем со случайной задержкой 0..400 мс,
  // чтобы их ответы на широковещательный HS1 не сталкивались одновременно в эфире.
  uint32_t delay_ms = 0;
  if (frame[0] == sm::kHs2) {
    uint8_t rnd[2];
    if (rng_ != nullptr)
      rng_->fill(rnd, sizeof rnd);
    else
      esp_fill_random(rnd, sizeof rnd);
    delay_ms = (uint32_t)((unsigned)rnd[0] | ((unsigned)rnd[1] << 8)) % 401u;
  }
  if (scope_.isNull()) {
    sendFlood(pkt, delay_ms, path_hash_size_);
  } else {
    uint16_t codes[2];
    codes[0] = scope_.calcTransportCode(pkt);
    codes[1] = 0;
    sendFlood(pkt, codes, delay_ms, path_hash_size_);
  }
  return true;
}

void MeshTransport::loop() {
  if (!ready_ || asleep_) return;
  mesh::Mesh::loop();
  int nf = radio_driver.getNoiseFloor();
  if (nf < 0) {
    last_noise_dbm_ = (int16_t)nf;
    has_noise_ = true;
  } else if (radio_driver.isInRecvMode() && !radio_driver.isReceivingPacket()) {
    float cur = radio_driver.getCurrentRSSI();
    if (cur < -1.0f && cur > -150.0f) {
      last_noise_dbm_ = (int16_t)(cur - 0.5f);
      has_noise_ = true;
    }
  }
}

bool MeshTransport::isBusy() const {
  if (!ready_ || asleep_) return false;
  if (pool.getFreeCount() != kPoolSize) return true;
  if (!radio_driver.isInRecvMode()) return true;
  if (radio_driver.isReceiving()) return true;
  return false;
}

bool MeshTransport::setSleep(bool sleep) {
  if (!ready_) return false;
  if (sleep == asleep_) return true;
  if (sleep) {
    // Сначала забираем возможно уже завершившийся приём из FIFO SX1262.
    mesh::Mesh::loop();
    if (isBusy()) return false;
    uint32_t irq = radio.getIrqFlags();
    if ((irq & (RADIOLIB_SX126X_IRQ_RX_DONE | RADIOLIB_SX126X_IRQ_PREAMBLE_DETECTED |
                RADIOLIB_SX126X_IRQ_HEADER_VALID)) != 0) {
      mesh::Mesh::loop();
      return false;
    }
    if (radio.sleep(true) != RADIOLIB_ERR_NONE) return false;   // warm sleep: сохраняет настройки
    board.loRaFEMControl.setSleepModeEnable();
    asleep_ = true;
    return true;
  }
  board.loRaFEMControl.setRxModeEnable();
  if (radio.standby() != RADIOLIB_ERR_NONE) return false;
  delay(2);   // стабилизация FEM и TCXO перед переходом в RX/TX
#ifdef SX126X_RX_BOOSTED_GAIN
  radio.setRxBoostedGainMode(true);
#endif
  if (radio.startReceive() != RADIOLIB_ERR_NONE) return false;
  asleep_ = false;
  return true;
}

void MeshTransport::onFrame(void (*cb)(const uint8_t* f, size_t n, void* ctx), void* ctx) {
  cb_ = cb;
  ctx_ = ctx;
}

int16_t MeshTransport::lastRssi() const { return rssi_; }

int16_t MeshTransport::lastSnrDb10() const { return snr_db10_; }

uint32_t MeshTransport::fastRetryMs() const { return fast_retry_ms_; }

bool MeshTransport::allowPacketForward(const mesh::Packet*) { return false; }

// Оконечный прибор, не ретранслятор: задержка приёма MeshCore (до 6× airtime на слабом SNR) не нужна.
int MeshTransport::calcRxDelay(float, uint32_t) const { return 0; }

int MeshTransport::searchChannelsByHash(const uint8_t* hash, mesh::GroupChannel channels[],
                                        int max_matches) {
  if (max_matches < 1 || hash[0] != ch_.hash[0]) return 0;
  channels[0] = ch_;
  return 1;
}

void MeshTransport::onGroupDataRecv(mesh::Packet*, uint8_t type, const mesh::GroupChannel&,
                                    uint8_t* data, size_t len) {
  if (type != PAYLOAD_TYPE_GRP_DATA) return;
  rssi_ = (int16_t)radio_driver.getLastRSSI();
  float snr = radio_driver.getLastSNR();
  snr_db10_ = (int16_t)(snr >= 0.0f ? (snr * 10.0f + 0.5f) : (snr * 10.0f - 0.5f));
  has_rx_ = true;
  ch_rx_count_++;
  if (cb_ != nullptr) cb_(data, len, ctx_);
}

sm::RadioDiag MeshTransport::diag() const {
  sm::RadioDiag d;
  d.radio_ok = ready_;
  d.radio_asleep = asleep_;
  d.lna_on = board.loRaFEMControl.isLNAEnabled();
  d.has_noise = has_noise_;
  d.noise_dbm = last_noise_dbm_;
  if (ready_) {
    if (!asleep_ && radio_driver.isInRecvMode() && !radio_driver.isReceivingPacket()) {
      float cur = radio_driver.getCurrentRSSI();
      if (cur < -1.0f && cur > -150.0f) {
        d.noise_dbm = (int16_t)(cur - 0.5f);
        d.has_noise = true;
      }
    }
    d.lora_rx_ok = radio_driver.getPacketsRecv();
    d.lora_crc_err = radio_driver.getPacketsRecvErrors();
    d.lora_tx = radio_driver.getPacketsSent();
    d.ch_rx = ch_rx_count_;
    d.err_flags = _err_flags;
  }
  return d;
}
