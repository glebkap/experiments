// Объектовый прибор (Heltec WiFi LoRa 32 V4).
// Без настроек — только USB-протокол настройки и «не настроен» на экране; с настройками —
// ObjectCore (входы, батарея, кнопка, радио MeshCore) и USB-протокол.
// После успешных set и erase прибор перезапускается: новое состояние берётся из flash. После
// неудачной записи set, сменившего владельца очереди, — тоже (см. cfgproto.cpp, doSet).
#include <Arduino.h>
#include <cfgproto.h>
#include <esp_attr.h>
#include <esp_log.h>
#include <esp_sleep.h>
#include <esp_system.h>
#include <monocypher.h>
#include <netcode.h>
#include <noise_ik.h>
#include <object_core.h>
#include <optional>
#include <sealing_kv.h>
#include <soc/usb_serial_jtag_struct.h>
#include <string.h>
#include <target.h>

#include "../common/esp_rng.h"
#include "../common/hw_security.h"
#include "../common/nvs_kv.h"
#include "../common/mesh_transport.h"
#include "../common/usb_lines.h"
#include "board_inputs.h"
#include "ui.h"

namespace {

#ifndef SM_FW_VERSION
#define SM_FW_VERSION "0.1.0"
#endif
constexpr char kVer[] = SM_FW_VERSION;
constexpr uint16_t kDefaultScreenS = 60;

// Ключи хранилища (evq — у EventQueue).
constexpr char kKeyDev[] = "devkey";   // 32 байта закрытого ключа прибора
constexpr char kKeySet[] = "objset";   // настройки: сеть и ObjectCfg одной записью (v2 или v3)

constexpr uint8_t kSetVersionV2 = 2;   // 1(ver) + 43(net без региона) + 93(cfg 7 входов) = 137 Б
constexpr uint8_t kSetVersionV3 = 3;   // 1(ver) + 1(net_len) + net(43..74) + 93(cfg 7 входов)
constexpr uint8_t kSetVersionV4 = 4;   // 1(ver) + 1(net_len) + net(43..74) + 177(cfg 14 входов, base_id=1)
constexpr uint8_t kSetVersionV5 = 5;   // 1(ver) + 1(net_len) + net(43..74) + 178(cfg 14 входов + base_id)
constexpr uint8_t kSetVersionV6 = 6;   // 1(ver) + 1(net_len) + net(43..74) + 154(cfg 12 входов + base_id)
constexpr size_t kInputRec = 12;
constexpr size_t kCfgLegacyBinLen = 9 + kInputRec * sm::LEGACY_INPUT_COUNT;
constexpr size_t kCfgV4BinLen = 9 + kInputRec * sm::LEGACY_INPUT_COUNT_V4;
constexpr size_t kCfgV5BinLen = 10 + kInputRec * sm::LEGACY_INPUT_COUNT_V4;
constexpr size_t kCfgBinLen = 10 + kInputRec * sm::INPUT_COUNT;
constexpr size_t kSetV2Len = 1 + sm::kNetCodeBinLen + kCfgLegacyBinLen;
constexpr size_t kSetMaxLen = 2 + sm::kNetCodeMaxBinLen + kCfgV5BinLen;

EspRng rng;
NvsKv raw_kv;
std::optional<sm::SealingKv> sealed_kv;
sm::KvStore* kv_store = &raw_kv;
sm::SecurityStatus sec_status;
UsbLines usb;
BoardInputs io;
Ui ui;

// Параметры энергосбережения (light sleep).
constexpr uint32_t kUsbGraceMs = 5000;      // задержка после загрузки / последней активности USB
constexpr uint32_t kBtnWakeGraceMs = 30000; // окно для подключения USB после пробуждения кнопкой
constexpr uint32_t kMinLightSleepMs = 50;   // короче — не тратим время на вход/выход из сна
constexpr uint32_t kEolSleepMs = 250;       // верхний предел опроса EOL/EOL2 во сне
constexpr uint32_t kMaxSleepMs = 60000;     // не дольше интервала проверки батареи

uint32_t last_sof_idx = 0;
uint32_t last_usb_ms = 0;
uint32_t awake_until_ms = 0;
bool awake_hold = false;
uint32_t sleep_retry_ms = 0;
bool sleep_retry_wait = false;
uint32_t sleep_count = 0;
uint32_t sleep_total_ms = 0;

// Радио, если модуль не запустился: прибор копит события, связи нет.
struct NoRadio : sm::Radio {
  bool send(const uint8_t*, size_t) override { return false; }
} no_radio;

// Радио не запустилось: прибор работает дальше (входы, очередь, USB) и раз в 10 мин
// перезапускается, чтобы попробовать снова — радио запускается только до usb.begin().
constexpr uint32_t kRadioRetryMs = 10UL * 60UL * 1000UL;
constexpr uint32_t kRadioRetryMark = 0x52414449u;   // "RADI"
uint32_t started_ms = 0;

MeshTransport* radio = nullptr;
sm::ObjectCore* core = nullptr;
sm::ObjectCfg cfg;   // настройки работающего ядра (при core != nullptr)
sm::NetCode net;
bool restart_pending = false;

bool has_valid_rx = false;
int16_t last_valid_rssi = 0;
int16_t last_valid_snr_db10 = 0;

char line[sm::kCfgMaxLine + 16];
char out[2560];

}  // namespace

// Метка «перезапуск ради радио»: RTC-память без инициализации переживает программный сброс;
// годна только вместе с причиной сброса ESP_RST_SW. Такой запуск не ставит E305.
RTC_NOINIT_ATTR uint32_t radio_retry_mark;

namespace {

// --- записи хранилища (LE) ---

void put16(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
}
uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// Настройки — одна запись, пишется одним put (сеть и номер объекта не расходятся):
// v2 (устаревший, 7 входов, без региона):  version(2) | net(43) | cfg(93)
// v3 (устаревший, 7 входов, с регионом):   version(3) | net_len u8 | net(net_len) | cfg(93)
// v4 (устаревший, 14 входов, base_id=1):   version(4) | net_len u8 | net(net_len) | cfg(177)
// v5 (устаревший, 14 входов + base_id):    version(5) | net_len u8 | net(net_len) | cfg(178)
// v6 (актуальный, 12 входов + base_id):    version(6) | net_len u8 | net(net_len) | cfg(154)
size_t encodeSettings(const sm::ObjectCfg& c, const sm::NetCode& n, uint8_t rec[kSetMaxLen]) {
  uint8_t nb[sm::kNetCodeMaxBinLen];
  size_t nlen = sm::encodeNetBin(n, nb, sizeof nb);
  if (nlen == 0) return 0;
  rec[0] = kSetVersionV6;
  rec[1] = (uint8_t)nlen;
  memcpy(rec + 2, nb, nlen);
  size_t off = 2 + nlen;
  uint8_t* b = rec + off;
  put16(b + 0, c.object);
  put16(b + 2, c.test_period_min);
  b[4] = c.fast_retries;
  put16(b + 5, c.batt_low_mv);
  put16(b + 7, c.screen_s);
  b[9] = c.base_id;
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    const sm::InputCfg& x = c.in[i];
    uint8_t* p = b + 10 + i * kInputRec;
    p[0] = (uint8_t)x.purpose;
    p[1] = (uint8_t)x.contact;
    put16(p + 2, x.zone);
    p[4] = x.part;
    put16(p + 5, x.debounce_ms);
    p[7] = x.report_restore ? 1 : 0;
    put16(p + 8, x.min_interval_s);
    put16(p + 10, x.custom_code);
  }
  return off + kCfgBinLen;
}

bool decodeSettings(const uint8_t* rec, size_t len, sm::ObjectCfg* c, sm::NetCode* n) {
  if (len < 1) return false;
  const uint8_t* net_ptr = nullptr;
  size_t net_len = 0;
  const uint8_t* b = nullptr;
  size_t in_count = sm::INPUT_COUNT;
  bool has_base_id = false;
  bool skip_gpio15_16 = false;
  if (rec[0] == kSetVersionV2) {
    if (len != kSetV2Len) return false;
    net_ptr = rec + 1;
    net_len = sm::kNetCodeBinLen;
    b = rec + 1 + sm::kNetCodeBinLen;
    in_count = sm::LEGACY_INPUT_COUNT;
    skip_gpio15_16 = true;
  } else if (rec[0] == kSetVersionV3) {
    if (len < 2 + sm::kNetCodeBinLen + kCfgLegacyBinLen) return false;
    net_len = rec[1];
    if (len != 2 + net_len + kCfgLegacyBinLen) return false;
    net_ptr = rec + 2;
    b = rec + 2 + net_len;
    in_count = sm::LEGACY_INPUT_COUNT;
    skip_gpio15_16 = true;
  } else if (rec[0] == kSetVersionV4) {
    if (len < 2 + sm::kNetCodeBinLen + kCfgV4BinLen || len > kSetMaxLen) return false;
    net_len = rec[1];
    if (len != 2 + net_len + kCfgV4BinLen) return false;
    net_ptr = rec + 2;
    b = rec + 2 + net_len;
    in_count = sm::LEGACY_INPUT_COUNT_V4;
    skip_gpio15_16 = true;
  } else if (rec[0] == kSetVersionV5) {
    if (len < 2 + sm::kNetCodeBinLen + kCfgV5BinLen || len > kSetMaxLen) return false;
    net_len = rec[1];
    if (len != 2 + net_len + kCfgV5BinLen) return false;
    net_ptr = rec + 2;
    b = rec + 2 + net_len;
    in_count = sm::LEGACY_INPUT_COUNT_V4;
    has_base_id = true;
    skip_gpio15_16 = true;
  } else if (rec[0] == kSetVersionV6) {
    if (len < 2 + sm::kNetCodeBinLen + kCfgBinLen || len > kSetMaxLen) return false;
    net_len = rec[1];
    if (len != 2 + net_len + kCfgBinLen) return false;
    net_ptr = rec + 2;
    b = rec + 2 + net_len;
    in_count = sm::INPUT_COUNT;
    has_base_id = true;
  } else {
    return false;
  }
  sm::NetCode nc;
  if (!sm::decodeNetBin(net_ptr, net_len, &nc)) return false;
  sm::ObjectCfg r{};
  r.object = get16(b + 0);
  r.test_period_min = get16(b + 2);
  r.fast_retries = b[4];
  r.batt_low_mv = get16(b + 5);
  r.screen_s = get16(b + 7);
  r.base_id = has_base_id ? b[9] : 1;
  size_t in_off = has_base_id ? 10 : 9;
  size_t dst_i = 0;
  for (size_t i = 0; i < in_count; i++) {
    const uint8_t* p = b + in_off + i * kInputRec;
    if (p[0] > (uint8_t)sm::Purpose::Custom || p[1] > (uint8_t)sm::Contact::EOL2 || p[7] > 1) return false;
    // В версиях v2..v5 индексы 2 и 3 были GPIO15/GPIO16 (XTAL_32K на Heltec V4.3) —
    // пропускаем их при миграции, сохраняя остальные пины на своих физических выводах.
    if (skip_gpio15_16 && (i == 2 || i == 3)) continue;
    if (dst_i >= sm::INPUT_COUNT) break;
    sm::InputCfg& x = r.in[dst_i++];
    x.purpose = (sm::Purpose)p[0];
    x.contact = (sm::Contact)p[1];
    x.zone = get16(p + 2);
    x.part = p[4];
    x.debounce_ms = get16(p + 5);
    x.report_restore = p[7] == 1;
    x.min_interval_s = get16(p + 8);
    x.custom_code = get16(p + 10);
  }
  for (size_t i = dst_i; i < sm::INPUT_COUNT; i++) {
    sm::InputCfg& x = r.in[i];
    x.purpose = sm::Purpose::Off;
    x.contact = sm::Contact::NC;
    x.zone = (uint16_t)(i + 1);
    x.part = 1;
    x.debounce_ms = 300;
    x.report_restore = true;
    x.min_interval_s = 30;
    x.custom_code = 0;
  }
  if (!sm::validObjectCfg(r)) return false;
  *c = r;
  *n = nc;
  return true;
}

bool loadSettings(sm::ObjectCfg* c, sm::NetCode* n) {
  uint8_t b[kSetMaxLen];
  size_t len = 0;
  return kv_store->get(kKeySet, b, sizeof b, &len) && decodeSettings(b, len, c, n);
}

bool loadDeviceKey(sm::KeyPair* kp) {
  uint8_t priv[32];
  size_t len = 0;
  bool ok = kv_store->get(kKeyDev, priv, sizeof priv, &len) && len == sizeof priv;
  if (ok) sm::keypairFromPriv(priv, kp);
  crypto_wipe(priv, sizeof priv);
  return ok;
}

// Активен ли USB-хост: используем встроенный 1-мс монитор SOF в HWCDC (не сбрасывая int_clr!)
// и счётчик кадров SOF. На батарее или сетевом БП без USB-хоста оба стоят.
bool usbActive(uint32_t now) {
  uint32_t sof = USB_SERIAL_JTAG.fram_num.sof_frame_index;
  if (HWCDC::isPlugged() || sof != last_sof_idx || Serial.available() > 0) {
    last_sof_idx = sof;
    last_usb_ms = now;
  }
  if (awake_hold) {
    if ((int32_t)(now - awake_until_ms) >= 0) awake_hold = false;
    else return true;
  }
  return (uint32_t)(now - last_usb_ms) < kUsbGraceMs;
}

uint32_t eolSleepCapMs() {
  uint32_t cap = kEolSleepMs;
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    if (cfg.in[i].purpose == sm::Purpose::Off) continue;
    if (cfg.in[i].contact != sm::Contact::EOL && cfg.in[i].contact != sm::Contact::EOL2) continue;
    uint32_t half = (uint32_t)cfg.in[i].debounce_ms / 2u;
    if (half < kMinLightSleepMs) half = kMinLightSleepMs;
    if (half < cap) cap = half;
  }
  return cap;
}

uint32_t computeSleepMs(uint32_t now) {
  if (core == nullptr || ui.isOn() || io.buttonBusy()) return 0;
  if (radio != nullptr && radio->isBusy()) return 0;
  uint32_t dt = core->nextWakeMs(now);
  if (dt < kMinLightSleepMs) return 0;
  uint32_t batt = io.nextBatteryMs(now);
  if (batt < dt) dt = batt;
  if (dt > kMaxSleepMs) dt = kMaxSleepMs;
  if (BoardInputs::hasAnalogActive(cfg.in)) {
    uint32_t eol_cap = eolSleepCapMs();
    if (dt > eol_cap) dt = eol_cap;
  }
  if (radio == nullptr) {
    uint32_t el = now - started_ms;
    uint32_t retry = el >= kRadioRetryMs ? 0 : kRadioRetryMs - el;
    if (retry < dt) dt = retry;
  }
  return dt < kMinLightSleepMs ? 0 : dt;
}

const char* loopName(sm::Loop l) {
  switch (l) {
    case sm::Loop::Normal: return "normal";
    case sm::Loop::Alarm: return "alarm";
    case sm::Loop::Open: return "open";
    case sm::Loop::Short: return "short";
  }
  return "normal";
}

// --- USB-протокол ---

class Handlers final : public sm::CfgHandlers {
 public:
  bool loadObject(sm::ObjectCfg* c, sm::NetCode* n) override { return loadSettings(c, n); }

  bool saveObject(const sm::ObjectCfg& c, const sm::NetCode& n) override {
    uint8_t b[kSetMaxLen];
    size_t len = encodeSettings(c, n, b);
    return len > 0 && kv_store->put(kKeySet, b, len);
  }

  // Настройки, от имени которых ядро ставит события в очередь (загружены при запуске).
  bool runningObject(sm::ObjectCfg* c, sm::NetCode* n) override {
    if (core == nullptr) return false;
    *c = cfg;
    *n = net;
    return true;
  }

  void requestRestart() override { restart_pending = true; }

  bool devicePub(uint8_t pub[32]) override {
    sm::KeyPair kp;
    bool ok = loadDeviceKey(&kp);
    if (ok) memcpy(pub, kp.pub, 32);
    crypto_wipe(&kp, sizeof kp);
    return ok;
  }

  bool ensureDeviceKey() override {
    uint8_t priv[32];
    size_t len = 0;
    bool have = kv_store->get(kKeyDev, priv, sizeof priv, &len) && len == sizeof priv;
    if (!have) {
      // ГСЧ уже засеян от шума SAR-АЦП в setup() до инициализации АЦП (не сбрасываем АЦП).
      rng.fill(priv, sizeof priv);
      have = kv_store->put(kKeyDev, priv, sizeof priv);
    }
    crypto_wipe(priv, sizeof priv);
    return have;
  }

  void fillState(JsonObject o) override {
    JsonArray in = o["inputs"].to<JsonArray>();
    for (uint8_t i = 0; i < sm::INPUT_COUNT; i++)
      in.add(loopName(core ? core->inputState(i) : sm::classify(sm::Contact::NC, io.mv(i))));
    JsonArray mv = o["mv"].to<JsonArray>();
    for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) mv.add(io.mv(i));
    o["batt_mv"] = io.battMv();
    // Ключи взятия/снятия: по входам arm_key в порядке входов; без настройки — пусто.
    // Не длиннее ~37 знаков на ключ, до 7 ключей — с остальным ответом далеко от out[1536].
    JsonArray arm = o["arm"].to<JsonArray>();
    if (core != nullptr) {
      for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) {
        if (cfg.in[i].purpose != sm::Purpose::ArmKey) continue;
        JsonObject k = arm.add<JsonObject>();
        k["input"] = i + 1;
        k["part"] = cfg.in[i].part;
        k["armed"] = core->armed(cfg.in[i].part);
      }
    }
    JsonObject link = o["link"].to<JsonObject>();
    uint32_t now = millis();
    if (core == nullptr) {
      link["ready"] = false;
      link["last_ack_s"] = nullptr;
      link["queued"] = 0;
      link["radio"] = radio != nullptr;
    } else {
      sm::ObjectStatus st = core->status();
      link["ready"] = st.link_ready;
      if (st.ever_acked) link["last_ack_s"] = (uint32_t)(now - st.last_ack_ms) / 1000;
      else link["last_ack_s"] = nullptr;
      link["queued"] = st.queued;
      link["radio"] = radio != nullptr;
    }
    JsonObject pwr = o["power"].to<JsonObject>();
    pwr["usb"] = usbActive(now);
    pwr["radio_asleep"] = radio != nullptr && radio->isAsleep();
    pwr["sleep_ready"] = computeSleepMs(now) > 0;
    pwr["sleeps"] = sleep_count;
    pwr["sleep_ms"] = sleep_total_ms;
  }

  bool eraseAll() override {
    if (!raw_kv.wipe()) return false;
    restart_pending = true;
    return true;
  }

  bool provisioned() override {
    sm::ObjectCfg c;
    sm::NetCode n;
    return loadSettings(&c, &n);
  }

  sm::SecurityStatus security() const override { return sec_status; }

  sm::ProvisionResult provisionBase(const uint8_t*, const sm::NetCode&, uint8_t, uint8_t, uint8_t) override {
    return sm::ProvisionResult::Store;
  }

  // Очередь — у работающего ObjectCore; без него (прибор не настроен) — временная
  // EventQueue над тем же хранилищем.
  size_t queuedEvents() override {
    if (core != nullptr) return core->status().queued;
    sm::EventQueue q(*kv_store, rng);
    return q.size();
  }

  bool dropQueue() override {
    if (core != nullptr) return core->dropQueue();
    sm::EventQueue q(*kv_store, rng);
    return q.clear();
  }
} handlers;

void onRadioFrame(const uint8_t* f, size_t n, void*) {
  if (core == nullptr) return;
  sm::ObjectCore::RxKind kind = core->onFrameResult(f, n, millis());
  if ((kind == sm::ObjectCore::RxKind::HandshakeDone || kind == sm::ObjectCore::RxKind::Ack) &&
      radio != nullptr && radio->hasRx()) {
    has_valid_rx = true;
    last_valid_rssi = radio->lastRssi();
    last_valid_snr_db10 = radio->lastSnrDb10();
  }
}

void handleButton(uint32_t now) {
  sm::ButtonEvent ev = io.pollButton(now);
  ui.onHoldProgress(io.buttonHolding(now), now);
  bool configured = core != nullptr;
  if (ui.onButton(ev, configured, now) && configured) {
    uint32_t start_att = core->status().attempts;
    uint32_t evno = (radio != nullptr) ? core->triggerManualTest(now) : 0;
    ui.startLinkTest(evno, core->status().epoch, start_att, radio != nullptr, now);
  }
}

void serveUsb() {
  size_t n = 0;
  if (!usb.poll(line, sizeof line, &n)) return;
  size_t k = sm::handleLine(line, n, false, kVer, handlers, out, sizeof out);
  if (k > 0) usb.reply(out);   // 0 — ответ не уместился: запрос остаётся без ответа
  // Перезапуск — в этом же вызове: после set (и после неудачной записи set, сменившего владельца)
  // ObjectCore больше не вызывается, и событие со старыми настройками (номер объекта, сеть) в
  // очередь уже не попадёт.
  if (restart_pending) {
    Serial.setTxTimeoutMs(500);
    Serial.flush();
    delay(100);   // последний пакет USB уходит к хосту
    ESP.restart();
  }
}

UiView view(uint32_t now) {
  UiView v{};
  v.batt_mv = io.battMv();
  v.hold_active = io.buttonHolding(now);
  v.hold_pct = io.buttonHoldPercent(now);
  for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) {
    v.mv[i] = io.mv(i);
    v.contact[i] = sm::Contact::NC;
    v.purpose[i] = sm::Purpose::Off;
  }
  if (core == nullptr) return v;
  v.configured = true;
  v.object = cfg.object;
  v.base_id = cfg.base_id;
  for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) {
    v.in[i] = core->inputState(i);
    v.contact[i] = cfg.in[i].contact;
    v.purpose[i] = cfg.in[i].purpose;
    v.part_armed[i] = core->armed(cfg.in[i].part);
    if (cfg.in[i].purpose == sm::Purpose::ArmKey) {
      v.keys++;
      if (v.part_armed[i]) v.keys_armed++;
    }
  }
  sm::ObjectStatus st = core->status();
  v.ever_acked = st.ever_acked;
  v.ack_age_s = (now - st.last_ack_ms) / 1000;
  v.queued = st.queued;
  v.retries = (st.queued > 0 && st.unanswered > 1) ? (uint8_t)(st.unanswered - 1) : st.last_retries;
  v.radio_ok = radio != nullptr;
  v.has_rx = has_valid_rx;
  v.last_rssi = last_valid_rssi;
  v.last_snr_db10 = last_valid_snr_db10;
  v.net = net;
  v.actual_tx_dbm = radio != nullptr ? radio->txDbm() : net.tx_dbm;
  v.odiag = core->diag(now);
  if (radio != nullptr) v.rdiag = radio->diag();
  return v;
}

}  // namespace

void setup() {
  esp_log_level_set("*", ESP_LOG_NONE);   // порт несёт только протокол с первого байта
  const bool radio_retry = esp_reset_reason() == ESP_RST_SW && radio_retry_mark == kRadioRetryMark;
  radio_retry_mark = 0;
  rng.begin();   // до первого использования АЦП (board.begin() подключает вывод батареи)
  board.begin();
  uint8_t kek[32];
  bool sec_ok = hwSecurityInit(&sec_status, kek);
  bool fs_ok = sec_ok && raw_kv.begin(!sec_status.kv_enc);
  if (fs_ok && sec_status.kv_enc) {
    sealed_kv.emplace(raw_kv, rng, kek);
    kv_store = &*sealed_kv;
  }
  crypto_wipe(kek, sizeof kek);

  sm::KeyPair kp;
  bool configured = fs_ok && loadSettings(&cfg, &net) && loadDeviceKey(&kp);

  sm::Contact contact[sm::INPUT_COUNT];
  for (size_t i = 0; i < sm::INPUT_COUNT; i++)
    contact[i] = configured ? cfg.in[i].contact : sm::Contact::NC;
  io.begin(contact);
  uint32_t now = millis();
  io.battery(now);
  io.sample(now);   // первый замер до usb.begin(), чтобы state сразу видел реальные мВ
  ui.begin(configured ? cfg.screen_s : kDefaultScreenS, now);

  // ПОРЯДОК: радио — до usb.begin(). При сбое запуска MeshCore печатает в Serial
  // «ERROR: radio init failed», а до usb.begin() HWCDC::write ничего не отправляет
  // (нет буфера передачи) — в порт идёт только протокол. См. mesh_transport.h.
  static MeshTransport transport;
  sm::Radio* r = &no_radio;
  if (configured && transport.begin(net, &rng)) {
    radio = &transport;
    r = &transport;
  }
  usb.begin();
  last_sof_idx = USB_SERIAL_JTAG.fram_num.sof_frame_index;
  last_usb_ms = millis();
  if (!configured) return;

  static sm::ObjectCore object(cfg, kp, net.base_pub, *r, rng, *kv_store,
                               radio != nullptr ? radio->fastRetryMs() : sm::ObjectCore::kFastMs);
  crypto_wipe(&kp, sizeof kp);
  core = &object;
  if (radio != nullptr) radio->onFrame(onRadioFrame, nullptr);
  now = millis();
  core->onBattery(io.battMv(), now);
  core->begin(now, !radio_retry);   // самоперезапуск ради радио — не новое событие E305
  started_ms = millis();
}

void loop() {
  serveUsb();
  uint32_t now = millis();
  if (io.sample(now) && core != nullptr)
    for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) core->onSample(i, io.mv(i), now);
  if (io.battery(now) && core != nullptr) core->onBattery(io.battMv(), now);
  handleButton(now);
  if (radio != nullptr) radio->loop();
  if (core != nullptr) {
    core->tick(millis());
    ui.updateLinkTest(core->status(), has_valid_rx, last_valid_rssi, cfg.fast_retries, millis());
  }
  now = millis();
  ui.loop(now, view(now));
  bool usb_on = usbActive(now);
  if (core != nullptr && radio == nullptr && !usb_on && (uint32_t)(now - started_ms) >= kRadioRetryMs) {
    radio_retry_mark = kRadioRetryMark;
    ESP.restart();
  }
  if (core == nullptr) return;

  // Когда открыт экран RF DIAG — держим радио в приёме, чтобы в реальном времени видеть шум,
  // LoRa-пакеты и ошибки CRC. На остальных экранах усыпляем радио (SX1262 + FEM), когда ядро
  // не ждёт ответа из эфира хотя бы kMinLightSleepMs.
  bool live_rf_diag = ui.isOn() && ui.page() == sm::ObjectPage::RfDiag;
  if (radio != nullptr) {
    if (live_rf_diag) {
      if (radio->isAsleep()) radio->setSleep(false);
    } else if (!radio->isAsleep() && core->nextWakeMs(now) >= kMinLightSleepMs) {
      radio->setSleep(true);
    }
  }

  // Лёгкий сон МК: только без подключённого USB-хоста, при погашенном экране и спящем радио.
  if (sleep_retry_wait && (uint32_t)(now - sleep_retry_ms) < BoardInputs::kSampleMs) return;
  sleep_retry_wait = false;
  uint32_t sleep_ms = usb_on ? 0 : computeSleepMs(now);
  if (sleep_ms >= kMinLightSleepMs && (radio == nullptr || radio->isAsleep())) {
    if (!io.prepareLightSleepWakeup(cfg.in)) {
      // Уровень на входе изменился при подготовке сна — читаем входы и не крутимся вхолостую.
      io.sampleNow(now);
      for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) core->onSample(i, io.mv(i), now);
      sleep_retry_wait = true;
      sleep_retry_ms = now;
      return;
    }
    if (esp_sleep_enable_timer_wakeup((uint64_t)sleep_ms * 1000ULL) != ESP_OK) {
      io.clearLightSleepWakeup(cfg.in);
      return;
    }
    uint32_t t0 = millis();
    esp_err_t serr = esp_light_sleep_start();
    esp_sleep_wakeup_cause_t cause = esp_sleep_get_wakeup_cause();
    io.clearLightSleepWakeup(cfg.in);
    uint32_t t1 = millis();
    if (serr == ESP_OK) {
      sleep_count++;
      sleep_total_ms += (uint32_t)(t1 - t0);
    }
    // Если разбудила кнопка (GPIO0), даём окно бодрствования для подключения USB даже при выключенном экране.
    if (cause == ESP_SLEEP_WAKEUP_GPIO && digitalRead(PIN_USER_BTN) == LOW) {
      awake_hold = true;
      awake_until_ms = t1 + kBtnWakeGraceMs;
    }
    // Сначала кнопка и просроченная батарея (до потенциально долгой записи NVS/радио из onSample).
    handleButton(t1);
    if (io.battery(t1)) core->onBattery(io.battMv(), t1);
    io.sampleNow(t1);
    for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) core->onSample(i, io.mv(i), t1);
  }
}
