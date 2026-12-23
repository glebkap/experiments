#include "mesh_transport.h"

#include <esp_system.h>
#include <frames.h>
#include <helpers/AdvertDataHelpers.h>
#include <helpers/ArduinoHelpers.h>
#include <helpers/SimpleMeshTables.h>
#include <helpers/StaticPoolPacketManager.h>
#include <monocypher.h>
#include <string.h>
#include <target.h>

// На Heltec V4 (HeltecV4Board.cpp) onBeforeTransmit() жёстко включает белый светодиод
// P_LORA_TX_LED (GPIO35) на всю длительность передачи. Переопределяем слабый Arduino
// digitalWrite() на уровне линковки (esp32-hal-gpio.c: __attribute__((weak, alias("__digitalWrite")))),
// чтобы подавить яркую вспышку светодиода TX без правки внешней библиотеки MeshCore.
#ifdef P_LORA_TX_LED
extern "C" void __digitalWrite(uint8_t pin, uint8_t val);
extern "C" void ARDUINO_ISR_ATTR digitalWrite(uint8_t pin, uint8_t val) {
  if (pin == P_LORA_TX_LED) {
    __digitalWrite(pin, LOW);
    return;
  }
  __digitalWrite(pin, val);
}
#endif

namespace {

constexpr char kChannelLabel[] = "SM1 channel";
constexpr size_t kChannelSecret = 16;
constexpr int8_t kMinChipTxDbm = -9;
// На Heltec WiFi LoRa 32 V4 внешний PA (KCT8103L на V4.3 / GC1109 на V4.2) имеет нелинейную
// характеристику (см. MeshCore docs/faq.md §7.7):
//   - линейная зона (target <= 22 дБм): 10 дБм на SX1262 -> ~22 дБм на антенне (усиление +12 дБ);
//   - зона компрессии (22 < target <= 28 дБм): 10..22 дБм на SX1262 -> ~22..28 дБм на антенне
//     (27 дБм -> 20 дБм на SX1262, 28 дБм -> 22 дБм на SX1262 — полный паспортный максимум V4).
// В коде сети SMN1 хранится целевая мощность на антенне (дБм); пересчитываем её в мощность SX1262.
constexpr int8_t kHeltecV4PaGainDb = 12;
constexpr int8_t kHeltecV4LinearMaxDbm = 22;
constexpr int8_t kMinTargetTxDbm = -9;
constexpr int8_t kMaxTargetTxDbm = 28;
#ifdef MAX_LORA_TX_POWER
constexpr int8_t kMaxChipTxDbm = MAX_LORA_TX_POWER;
#else
constexpr int8_t kMaxChipTxDbm = 22;
#endif
// Периодический сброс AGC SX1262 раз в 8 с (MeshCore FAQ §3.7 рекомендует шаг 4..8 с против
// «глухоты» при сильных помехах рядом с частотой; не прерывает идущий приём пакета).
constexpr int kAgcResetIntervalMs = 8000;
// Наибольший запрос (DATA 115 Б -> 128 Б AES + 5 Б MeshCore) и ответ (HS2 58 Б -> 64 + 5 Б).
constexpr int kMaxReqRaw = 136;
constexpr int kMaxRespRaw = 72;
constexpr uint32_t kRttMarginMs = 2000;
// Нижняя граница быстрого интервала повторов (и окна приёма RX до сна в редком режиме)
// для многохоповой сети MeshCore (6..16 хопов туда-обратно с задержками ретрансляторов).
constexpr uint32_t kMinMeshFastRetryMs = 15000;
// Задержка ответа базы (HS2 / ACK / NOSESS):
// - Для FLOOD-ответов (включая 0-хоп) и HS2 выдерживаем базовую паузу (kBaseReplyMinDelayMs),
//   чтобы ретрансляторы успели допередать входящую волну и вернуться на приём.
constexpr uint32_t kBaseReplyMinDelayMs = 300;
constexpr uint32_t kHs2JitterMs = 400;
// После стольки подряд DATA/HS1 без нового входящего маршрута объект возвращается к FLOOD.
constexpr uint8_t kDirectMaxFails = 2;

int8_t targetToChipTxDbm(int8_t target_dbm, int8_t* effective_target_out) {
  int8_t eff = target_dbm;
  if (eff < kMinTargetTxDbm) eff = kMinTargetTxDbm;
  if (eff > kMaxTargetTxDbm) eff = kMaxTargetTxDbm;
  int16_t chip;
  if (eff <= kHeltecV4LinearMaxDbm) {
    chip = (int16_t)eff - kHeltecV4PaGainDb;
  } else {
    // 22..28 дБм на антенне -> 10..22 дБм на SX1262 (шаг 2 дБ на чипе на 1 дБ на антенне).
    chip = (int16_t)(kHeltecV4LinearMaxDbm - kHeltecV4PaGainDb) +
           (int16_t)(eff - kHeltecV4LinearMaxDbm) * 2;
  }
  if (chip < kMinChipTxDbm) chip = kMinChipTxDbm;
  if (chip > kMaxChipTxDbm) chip = kMaxChipTxDbm;
  if (effective_target_out != nullptr) *effective_target_out = eff;
  return (int8_t)chip;
}

// Маркер встроенного обратного маршрута в хвосте GRP_DATA после SM-кадра HS2/ACK
// (обратно совместим: sm::parseFrame() читает только kHdrLen + frame[1] байт и хвост игнорирует).
// Формат хвоста: [0x50 ('P')][0x52 ('R')][path_len][path[hop_count * hash_size]]
constexpr uint8_t kRouteTag0 = 0x50;
constexpr uint8_t kRouteTag1 = 0x52;

// Обёртка над radio.setRxBoostedGainMode / DIO2 / 0x8B5 (как в MeshCore SX126xReset.h).
void reapplySx1262HeltecRxSettings(RADIO_CLASS& r) {
#ifdef SX126X_DIO2_AS_RF_SWITCH
  r.setDio2AsRfSwitch(SX126X_DIO2_AS_RF_SWITCH);
#endif
#ifdef SX126X_RX_BOOSTED_GAIN
  r.setRxBoostedGainMode(SX126X_RX_BOOSTED_GAIN != 0);
#endif
#ifdef SX126X_REGISTER_PATCH
  // Патч регистра 0x8B5 для Heltec V4 (см. MeshCore SX126xReset.h) — теряется после sleep().
  uint8_t r_data = 0;
  r.readRegister(0x8B5, &r_data, 1);
  r_data |= 0x01;
  r.writeRegister(0x8B5, &r_data, 1);
#endif
}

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
  const float freq_mhz = net.freq_khz / 1000.0f;
  radio_driver.setParams(freq_mhz, net.bw_hz100 / 10.0f, net.sf, net.cr);
  // Гарантируем image-калибровку под реальную частоту сети (RadioLib пропускает её при |Δf| < 30 МГц)
  // и повторно применяем Heltec V4 RX-настройки (DIO2 RF switch, boosted gain, патч 0x8B5).
  radio.calibrateImage(freq_mhz);
  reapplySx1262HeltecRxSettings(radio);
  chip_tx_dbm_ = targetToChipTxDbm(net.tx_dbm, &tx_dbm_);
  radio_driver.setTxPower(chip_tx_dbm_);
  int scope_extra = scope_.isNull() ? 0 : 4;   // transport_codes[2] (4 байта) при ROUTE_TYPE_TRANSPORT_FLOOD
  uint32_t rtt = radio_driver.getEstAirtimeFor(kMaxReqRaw + scope_extra) +
                 radio_driver.getEstAirtimeFor(kMaxRespRaw + scope_extra);
  uint32_t mesh_rtt = rtt * 10u + kRttMarginMs;
  fast_retry_ms_ = mesh_rtt > kMinMeshFastRetryMs ? mesh_rtt : kMinMeshFastRetryMs;
  in_rx_reply_ = false;
  rx_reply_route_.valid = false;
  rx_fwd_route_.valid = false;
  memset(sid_routes_, 0, sizeof sid_routes_);
  sid_route_clock_ = 0;
  obj_direct_.valid = false;
  obj_direct_fails_ = 0;
  rx_learn_mode_ = RxLearnMode::None;
  rx_learn_route_.valid = false;
  has_rx_ = false;
  last_rx_ms_ = 0;
  last_rx_route_type_ = 0;
  last_rx_path_len_ = 0;
  memset(last_rx_path_, 0, sizeof last_rx_path_);
  last_rx_frame_type_ = 0;
  last_rx_len_ = 0;
  repeaters_.clear();
  last_rx_recovery_ms_ = 0;
  err_flags_set_ms_ = 0;
  ready_ = true;
  return true;
}

void MeshTransport::setTxPowerDbm(int8_t target_dbm) {
  int8_t eff = tx_dbm_;
  int8_t chip = targetToChipTxDbm(target_dbm, &eff);
  tx_dbm_ = eff;
  chip_tx_dbm_ = chip;
  if (ready_ && !asleep_) {
    radio_driver.setTxPower(chip_tx_dbm_);
  }
}

void MeshTransport::saveSidRoute(uint32_t sid, const RouteCache& r) {
  if (!r.valid) return;
  size_t slot = kSidRouteCap;
  for (size_t i = 0; i < kSidRouteCap; i++) {
    if (sid_routes_[i].used && sid_routes_[i].sid == sid) {
      slot = i;
      break;
    }
    if (!sid_routes_[i].used) {
      if (slot == kSidRouteCap) slot = i;
    } else if (slot == kSidRouteCap ||
               (sid_routes_[slot].used &&
                (int32_t)(sid_routes_[i].stamp - sid_routes_[slot].stamp) < 0)) {
      slot = i;
    }
  }
  sid_routes_[slot].used = true;
  sid_routes_[slot].sid = sid;
  sid_routes_[slot].stamp = ++sid_route_clock_;
  sid_routes_[slot].route = r;
}

const MeshTransport::RouteCache* MeshTransport::findSidRoute(uint32_t sid) const {
  for (size_t i = 0; i < kSidRouteCap; i++) {
    if (sid_routes_[i].used && sid_routes_[i].sid == sid && sid_routes_[i].route.valid) {
      return &sid_routes_[i].route;
    }
  }
  return nullptr;
}

void MeshTransport::dropSidRoute(uint32_t sid) {
  for (size_t i = 0; i < kSidRouteCap; i++) {
    if (sid_routes_[i].used && sid_routes_[i].sid == sid) {
      sid_routes_[i].used = false;
      sid_routes_[i].route.valid = false;
    }
  }
}

bool MeshTransport::reversePacketPath(const mesh::Packet* pkt, RouteCache* out) {
  if (pkt == nullptr || out == nullptr) return false;
  out->valid = false;
  if (!pkt->isRouteFlood()) return false;
  uint8_t hops = pkt->getPathHashCount();
  uint8_t hsz = pkt->getPathHashSize();
  if (hops == 0 || hsz == 0 || hsz > 3) return false;
  if ((size_t)hops * hsz > MAX_PATH_SIZE) return false;
  // В FLOOD-пакете path хранится от отправителя к получателю: [H0, H1, ..., H(n-1)].
  // Для DIRECT-ответа в обратную сторону порядок хопов переворачивается: [H(n-1), ..., H1, H0].
  for (uint8_t i = 0; i < hops; i++) {
    memcpy(&out->path[i * hsz], &pkt->path[(hops - 1u - i) * hsz], hsz);
  }
  out->path_len = (uint8_t)(((hsz - 1u) << 6) | (hops & 63u));
  out->valid = true;
  return true;
}

bool MeshTransport::extractEmbeddedRoute(const uint8_t* data, size_t len, RouteCache* out) {
  if (data == nullptr || out == nullptr || len < sm::kHdrLen) return false;
  out->valid = false;
  const uint8_t ftype = data[0];
  if (ftype != sm::kHs2 && ftype != sm::kAck) return false;
  size_t flen = sm::kHdrLen + (size_t)data[1];
  if (flen + 3 > len) return false;
  if (data[flen] != kRouteTag0 || data[flen + 1] != kRouteTag1) return false;
  uint8_t plen = data[flen + 2];
  if (!mesh::Packet::isValidPathLen(plen)) return false;
  uint8_t hsz = (plen >> 6) + 1u;
  uint8_t hops = plen & 63u;
  size_t blen = (size_t)hops * hsz;
  if (hops == 0 || blen > MAX_PATH_SIZE || flen + 3 + blen > len) return false;
  out->path_len = plen;
  memcpy(out->path, data + flen + 3, blen);
  out->valid = true;
  return true;
}

bool MeshTransport::send(const uint8_t* frame, size_t n) {
  if (!ready_ || frame == nullptr || n == 0 || n > MAX_GROUP_DATA_LENGTH) return false;
  if (asleep_ && !setSleep(false)) return false;
  const uint8_t ftype = frame[0];
  uint8_t wire[MAX_GROUP_DATA_LENGTH];
  if (ftype == sm::kNoSess && n == sm::kHdrLen + sm::kNoSessBody) {
    // NOSESS без счётчика: соль в хвосте того же блока AES не меняет длину пакета в эфире
    // и не даёт SimpleMeshTables::wasSeen() отбросить повторный NOSESS на тот же sid.
    static_assert(sm::kHdrLen + sm::kNoSessBody + 4 <= 16, "NOSESS + seq помещаются в блок");
    memcpy(wire, frame, n);
    sm::putU32(wire + n, ++nosess_seq_);
    if (rng_ != nullptr)
      rng_->fill(wire + n + 4, 16 - n - 4);
    else
      esp_fill_random(wire + n + 4, 16 - n - 4);
    frame = wire;
    n = 16;
  } else if (in_rx_reply_ && rx_fwd_route_.valid && (ftype == sm::kHs2 || ftype == sm::kAck)) {
    // По аналогии с MeshCore createPathReturn(): вкладываем прямой путь (объект -> база)
    // в хвост зашифрованного GRP_DATA после SM-кадра HS2/ACK, чтобы объект выучил
    // DIRECT-маршрут до базы даже когда сам HS2/ACK пришёл по DIRECT (с path_len == 0).
    uint8_t hsz = (rx_fwd_route_.path_len >> 6) + 1u;
    uint8_t hops = rx_fwd_route_.path_len & 63u;
    size_t blen = (size_t)hops * hsz;
    if (hops > 0 && n + 3 + blen <= MAX_GROUP_DATA_LENGTH) {
      memcpy(wire, frame, n);
      wire[n] = kRouteTag0;
      wire[n + 1] = kRouteTag1;
      wire[n + 2] = rx_fwd_route_.path_len;
      memcpy(wire + n + 3, rx_fwd_route_.path, blen);
      frame = wire;
      n = n + 3 + blen;
    }
  }
  mesh::Packet* pkt = createGroupDatagram(PAYLOAD_TYPE_GRP_DATA, ch_, frame, n);
  if (pkt == nullptr) return false;

  // Задержка ответа базы (HS2 / ACK / NOSESS):
  // - При нескольких базовых в сети добавляем случайный разброс 0..400 мс на HS2.
  // - При ответе на FLOOD-кадр выдерживаем базовую паузу (kBaseReplyMinDelayMs = 300 мс,
  //   как SERVER_RESPONSE_DELAY в MeshCore), чтобы ближайшие ретрансляторы успели
  //   передать входящий кадр и снова перейти на приём.
  uint32_t delay_ms = 0;
  if (ftype == sm::kHs2 || ftype == sm::kAck || ftype == sm::kNoSess) {
    delay_ms = kBaseReplyMinDelayMs;
    if (ftype == sm::kHs2) {
      uint8_t rnd[2];
      if (rng_ != nullptr)
        rng_->fill(rnd, sizeof rnd);
      else
        esp_fill_random(rnd, sizeof rnd);
      delay_ms += (uint32_t)((unsigned)rnd[0] | ((unsigned)rnd[1] << 8)) % (kHs2JitterMs + 1u);
    }
  }

  // 1) База, отвечая на принятый через ретрансляторы кадр:
  //    - HS2 на FLOOD HS1: при наличии маршрута шлёт DIRECT по обратному пути (приоритет 0,
  //      без коллизий flood-волны). Если ответ HS2 по DIRECT потерялся — объект повторит HS1,
  //      поэтому на нечётных повторах пробуем DIRECT, а для надёжности (и для 0-хопа) — FLOOD.
  //      Проще и надёжнее как в MeshCore: запоминаем маршрут по sid из DATA, а для HS2
  //      (размер 70 Б) отправляем DIRECT если пришёл с хопами, а на повторный HS1 (в пределах
  //      одного окна) — или всегда DIRECT? В MeshCore при потере DIRECT-ответа клиент при
  //      повторе снова шлёт FLOOD. Если ретрансляторы асимметричны (прямой путь A->B есть,
  //      обратный B->A не бьёт), чистый DIRECT на HS2 будет проигрывать FLOOD!
  //      Поэтому: на HS2 чередуем DIRECT (1-я попытка) и FLOOD (2-я попытка), чтобы работать
  //      и в плотной сети без коллизий, и при асимметричном канале!
  if (in_rx_reply_ && (ftype == sm::kHs2 || ftype == sm::kAck || ftype == sm::kNoSess)) {
    const RouteCache* direct = nullptr;
    if (rx_reply_route_.valid) {
      direct = &rx_reply_route_;
      if (ftype == sm::kAck && n >= sm::kHdrLen + 4) {
        saveSidRoute(sm::getU32(frame + sm::kHdrLen), rx_reply_route_);
      }
    } else if (ftype == sm::kAck && n >= sm::kHdrLen + 4) {
      direct = findSidRoute(sm::getU32(frame + sm::kHdrLen));
    }
    if (ftype == sm::kNoSess && n >= sm::kHdrLen + 4) {
      dropSidRoute(sm::getU32(frame + sm::kHdrLen));
    }
    bool use_direct = (direct != nullptr && direct->valid);
    if (use_direct && ftype == sm::kHs2) {
      hs2_tx_seq_++;
      if ((hs2_tx_seq_ & 1u) == 0u) use_direct = false;  // чётный HS2 идёт FLOOD (страховка асимметрии)
    } else if (use_direct && ftype == sm::kAck) {
      ack_tx_seq_++;
      if ((ack_tx_seq_ & 1u) == 0u) use_direct = false;  // чётный ACK идёт FLOOD (страховка асимметрии)
    }
    if (use_direct) {
      sendDirect(pkt, direct->path, direct->path_len, delay_ms);
      return true;
    }
  }

  // 2) Объектовый прибор: HS1 всегда идёт FLOOD (поиск маршрута / ретрансляторов / базы);
  //    DATA пробует выученный DIRECT-маршрут из HS2/ACK, а после kDirectMaxFails попыток
  //    без ответа сбрасывает маршрут и переключается на FLOOD.
  if (ftype == sm::kHs1) {
    obj_direct_.valid = false;
    obj_direct_fails_ = 0;
  } else if (ftype == sm::kData && obj_direct_.valid) {
    if (obj_direct_fails_ < kDirectMaxFails) {
      obj_direct_fails_++;
      sendDirect(pkt, obj_direct_.path, obj_direct_.path_len, delay_ms);
      return true;
    }
    obj_direct_.valid = false;
    obj_direct_fails_ = 0;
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
  uint32_t now = millis();
  // Автовосстановление при E04 (ERR_EVENT_STARTRX_TIMEOUT): если Dispatcher зафиксировал,
  // что радио не в RX > 8 с, принудительно переводим SX1262 + FEM в приём и сбрасываем
  // зависший флаг после подтверждённого возврата в RX (чтобы E04 не висел вечно).
  if ((_err_flags & ERR_EVENT_STARTRX_TIMEOUT) != 0) {
    if (err_flags_set_ms_ == 0) err_flags_set_ms_ = now;
    if (!radio_driver.isInRecvMode() && (uint32_t)(now - last_rx_recovery_ms_) >= 5000u) {
      last_rx_recovery_ms_ = now;
      board.loRaFEMControl.setRxModeEnable();
      radio_driver.resetAGC();
      reapplySx1262HeltecRxSettings(radio);
      radio_driver.setTxPower(chip_tx_dbm_);
      mesh::Mesh::loop();
    } else if (radio_driver.isInRecvMode() && (uint32_t)(now - err_flags_set_ms_) >= 5000u) {
      _err_flags &= (uint16_t)~ERR_EVENT_STARTRX_TIMEOUT;
      err_flags_set_ms_ = 0;
    }
  } else if (_err_flags != 0) {
    if (err_flags_set_ms_ == 0) err_flags_set_ms_ = now;
    else if ((uint32_t)(now - err_flags_set_ms_) >= 30000u) {
      _err_flags = 0;
      err_flags_set_ms_ = 0;
    }
  } else {
    err_flags_set_ms_ = 0;
  }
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
  // Пробуждение из warm sleep: восстанавливаем все RX-настройки SX1262 (как в MeshCore SX126xReset.h),
  // включая DIO2 RF switch, boosted gain и Heltec V4 патч регистра 0x8B5, которые сбрасываются
  // после radio.sleep(true).
  board.loRaFEMControl.setRxModeEnable();
  if (radio.standby(RADIOLIB_SX126X_STANDBY_RC, true) != RADIOLIB_ERR_NONE) return false;
  delay(2);   // стабилизация FEM и TCXO перед переходом в RX/TX
  reapplySx1262HeltecRxSettings(radio);
  radio_driver.setTxPower(chip_tx_dbm_);
  // После пробуждения синхронизируем состояние RadioLibWrapper, чтобы Dispatcher::loop()
  // не счёл время сна за простой вне RX (ложный ERR_EVENT_STARTRX_TIMEOUT / E04).
  radio_driver.resetAGC();
  if (radio.startReceive() != RADIOLIB_ERR_NONE) return false;
  asleep_ = false;
  mesh::Mesh::loop();
  _err_flags &= (uint16_t)~ERR_EVENT_STARTRX_TIMEOUT;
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

int MeshTransport::getAGCResetInterval() const { return kAgcResetIntervalMs; }

int MeshTransport::searchChannelsByHash(const uint8_t* hash, mesh::GroupChannel channels[],
                                        int max_matches) {
  if (max_matches < 1 || hash[0] != ch_.hash[0]) return 0;
  channels[0] = ch_;
  return 1;
}

void MeshTransport::logRx(mesh::Packet* packet, int, float) {
  if (packet == nullptr) return;
  if (!packet->isRouteFlood()) return;
  uint8_t hops = packet->getPathHashCount();
  uint8_t hsz = packet->getPathHashSize();
  if (hops == 0 || hsz == 0 || hsz > 3) return;
  size_t off = (size_t)(hops - 1u) * hsz;
  if (off + hsz > MAX_PATH_SIZE) return;
  // Последний хоп в path — ближайший ретранслятор, от которого мы напрямую приняли пакет.
  int16_t rssi = (int16_t)radio_driver.getLastRSSI();
  float snr = radio_driver.getLastSNR();
  int16_t snr10 = (int16_t)(snr >= 0.0f ? (snr * 10.0f + 0.5f) : (snr * 10.0f - 0.5f));
  repeaters_.note(packet->path + off, hsz, rssi, snr10, millis(), nullptr);
}

void MeshTransport::onAdvertRecv(mesh::Packet* packet, const mesh::Identity& id, uint32_t,
                                 const uint8_t* app_data, size_t app_data_len) {
  if (packet == nullptr) return;
  AdvertDataParser parser(app_data, (uint8_t)(app_data_len > 255 ? 255 : app_data_len));
  if (!parser.isValid() || parser.getType() != ADV_TYPE_REPEATER) return;
  // Прямой 0-хоповый ADVERT ретранслятора даёт его имя и реальный RSSI/SNR до него.
  if (packet->getPathHashCount() != 0) return;
  int16_t rssi = (int16_t)radio_driver.getLastRSSI();
  float snr = radio_driver.getLastSNR();
  int16_t snr10 = (int16_t)(snr >= 0.0f ? (snr * 10.0f + 0.5f) : (snr * 10.0f - 0.5f));
  uint8_t hsz = path_hash_size_ >= 1 && path_hash_size_ <= 3 ? path_hash_size_ : 2;
  repeaters_.note(id.pub_key, hsz, rssi, snr10, millis(),
                  parser.hasName() ? parser.getName() : nullptr);
}

size_t MeshTransport::repeatersSnapshot(sm::RepeaterEntry* out, size_t max) const {
  return repeaters_.snapshot(out, max);
}

size_t MeshTransport::repeatersCount() const { return repeaters_.count(); }

void MeshTransport::onGroupDataRecv(mesh::Packet* packet, uint8_t type, const mesh::GroupChannel&,
                                    uint8_t* data, size_t len) {
  if (type != PAYLOAD_TYPE_GRP_DATA) return;
  rssi_ = (int16_t)radio_driver.getLastRSSI();
  float snr = radio_driver.getLastSNR();
  snr_db10_ = (int16_t)(snr >= 0.0f ? (snr * 10.0f + 0.5f) : (snr * 10.0f - 0.5f));
  has_rx_ = true;
  last_rx_ms_ = millis();
  last_rx_frame_type_ = len > 0 ? data[0] : 0;
  last_rx_len_ = (uint16_t)(len > 0xFFFFu ? 0xFFFFu : len);
  if (packet != nullptr) {
    last_rx_route_type_ = packet->getRouteType();
    last_rx_path_len_ = packet->path_len;
    size_t blen = (size_t)packet->getPathHashCount() * packet->getPathHashSize();
    if (blen > MAX_PATH_SIZE) blen = MAX_PATH_SIZE;
    if (blen > 0) memcpy(last_rx_path_, packet->path, blen);
  } else {
    last_rx_route_type_ = 0;
    last_rx_path_len_ = 0;
  }
  ch_rx_count_++;
  rx_learn_mode_ = RxLearnMode::None;
  rx_learn_route_.valid = false;
  if (len > 0 && (data[0] == sm::kHs2 || data[0] == sm::kAck)) {
    // Готовим кандидат DIRECT-маршрута, но применяем его только после подтверждения в
    // confirmObjDirectRoute() (когда ObjectSession принял именно наш HS2/ACK).
    // Приоритет 1: встроенный путь из хвоста HS2/ACK (точный путь объект -> база).
    // Приоритет 2: перевёрнутый путь входящего FLOOD HS2/ACK.
    // Приоритет 3: DIRECT без встроенного пути подтверждает текущий маршрут.
    RouteCache learned{};
    if (extractEmbeddedRoute(data, len, &learned)) {
      rx_learn_route_ = learned;
      rx_learn_mode_ = RxLearnMode::Set;
    } else if (packet != nullptr && packet->isRouteFlood()) {
      if (reversePacketPath(packet, &learned)) {
        rx_learn_route_ = learned;
        rx_learn_mode_ = RxLearnMode::Set;
      } else {
        rx_learn_mode_ = RxLearnMode::Clear;
      }
    } else {
      rx_learn_mode_ = RxLearnMode::Confirm;
    }
  }
  in_rx_reply_ = true;
  rx_reply_route_.valid = false;
  rx_fwd_route_.valid = false;
  if (packet != nullptr && reversePacketPath(packet, &rx_reply_route_)) {
    // Сохраняем и прямой путь (объект -> база) из входящего FLOOD-пакета, чтобы встроить его
    // в ответ HS2/ACK.
    uint8_t hsz = packet->getPathHashSize();
    uint8_t hops = packet->getPathHashCount();
    size_t blen = (size_t)hops * hsz;
    if (hops > 0 && blen <= MAX_PATH_SIZE) {
      rx_fwd_route_.path_len = (uint8_t)(((hsz - 1u) << 6) | (hops & 63u));
      memcpy(rx_fwd_route_.path, packet->path, blen);
      rx_fwd_route_.valid = true;
    }
  }
  if (cb_ != nullptr) cb_(data, len, ctx_);
  in_rx_reply_ = false;
  rx_reply_route_.valid = false;
  rx_fwd_route_.valid = false;
  rx_learn_mode_ = RxLearnMode::None;
  rx_learn_route_.valid = false;
}

void MeshTransport::confirmObjDirectRoute() {
  switch (rx_learn_mode_) {
    case RxLearnMode::Set:
      obj_direct_ = rx_learn_route_;
      obj_direct_fails_ = 0;
      break;
    case RxLearnMode::Clear:
      obj_direct_.valid = false;
      obj_direct_fails_ = 0;
      break;
    case RxLearnMode::Confirm:
      obj_direct_fails_ = 0;
      break;
    case RxLearnMode::None:
      break;
  }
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

MeshTransport::RouteDiag MeshTransport::routeDiag() const {
  RouteDiag r;
  r.direct_valid = obj_direct_.valid;
  r.direct_path_len = obj_direct_.path_len;
  if (obj_direct_.valid) {
    size_t blen = (size_t)(obj_direct_.path_len & 63u) * ((obj_direct_.path_len >> 6) + 1u);
    if (blen > MAX_PATH_SIZE) blen = MAX_PATH_SIZE;
    if (blen > 0) memcpy(r.direct_path, obj_direct_.path, blen);
  }
  r.direct_fails = obj_direct_fails_;
  r.last_rx_valid = has_rx_;
  r.last_rx_ms = last_rx_ms_;
  r.last_rx_route_type = last_rx_route_type_;
  r.last_rx_path_len = last_rx_path_len_;
  if (has_rx_) {
    size_t blen = (size_t)(last_rx_path_len_ & 63u) * ((last_rx_path_len_ >> 6) + 1u);
    if (blen > MAX_PATH_SIZE) blen = MAX_PATH_SIZE;
    if (blen > 0) memcpy(r.last_rx_path, last_rx_path_, blen);
  }
  r.last_rx_frame_type = last_rx_frame_type_;
  r.last_rx_len = last_rx_len_;
  r.last_rx_rssi = rssi_;
  r.last_rx_snr_db10 = snr_db10_;
  return r;
}
