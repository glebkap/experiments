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

extern RADIO_CLASS radio;

MeshTransport::MeshTransport() : mesh::Mesh(radio_driver, ms_clock, mesh_rng, rtc_clock, pool, tables) {
  memset(&ch_, 0, sizeof ch_);
}

bool MeshTransport::begin(const sm::NetCode& net) {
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

  if (!radio_init()) return false;
  mesh::Mesh::begin();
  radio_driver.setParams(net.freq_khz / 1000.0f, net.bw_hz100 / 10.0f, net.sf, net.cr);
  int8_t tx_dbm = net.tx_dbm;
  if (tx_dbm < kMinTxDbm) tx_dbm = kMinTxDbm;
  if (tx_dbm > kMaxTxDbm) tx_dbm = kMaxTxDbm;
  radio_driver.setTxPower(tx_dbm);
  uint32_t rtt = radio_driver.getEstAirtimeFor(kMaxReqRaw) + radio_driver.getEstAirtimeFor(kMaxRespRaw);
  fast_retry_ms_ = rtt + rtt / 2 + kRttMarginMs;
  return true;
}

bool MeshTransport::send(const uint8_t* frame, size_t n) {
  if (frame == nullptr || n == 0 || n > MAX_GROUP_DATA_LENGTH) return false;
  if (asleep_) setSleep(false);
  uint8_t padded[16];
  if (frame[0] == sm::kNoSess && n == sm::kHdrLen + sm::kNoSessBody) {
    // NOSESS без счётчика: соль в хвосте того же блока AES не меняет длину пакета в эфире
    // и не даёт SimpleMeshTables::wasSeen() отбросить повторный NOSESS на тот же sid.
    static_assert(sm::kHdrLen + sm::kNoSessBody + 4 <= sizeof(padded), "NOSESS + seq помещаются в блок");
    memcpy(padded, frame, n);
    sm::putU32(padded + n, ++nosess_seq_);
    esp_fill_random(padded + n + 4, sizeof(padded) - n - 4);
    frame = padded;
    n = sizeof(padded);
  }
  mesh::Packet* pkt = createGroupDatagram(PAYLOAD_TYPE_GRP_DATA, ch_, frame, n);
  if (pkt == nullptr) return false;
  sendFlood(pkt);
  return true;
}

void MeshTransport::loop() {
  if (asleep_) return;
  mesh::Mesh::loop();
}

bool MeshTransport::isBusy() const {
  if (asleep_) return false;
  if (pool.getFreeCount() != kPoolSize) return true;
  if (!radio_driver.isInRecvMode()) return true;
  if (radio_driver.isReceiving()) return true;
  return false;
}

bool MeshTransport::setSleep(bool sleep) {
  if (sleep == asleep_) return true;
  if (sleep) {
    if (isBusy()) return false;
    radio.sleep(true);   // warm sleep: сохраняет частоту, полосу, SF, CR и мощность
    board.loRaFEMControl.setSleepModeEnable();
    asleep_ = true;
    return true;
  }
  board.loRaFEMControl.setRxModeEnable();
  radio.standby();
  delay(2);   // стабилизация FEM и TCXO перед переходом в RX/TX
  radio.startReceive();
  asleep_ = false;
  return true;
}

void MeshTransport::onFrame(void (*cb)(const uint8_t* f, size_t n, void* ctx), void* ctx) {
  cb_ = cb;
  ctx_ = ctx;
}

int16_t MeshTransport::lastRssi() const { return rssi_; }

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
  if (cb_ != nullptr) cb_(data, len, ctx_);
}
