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
#include <frames.h>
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
constexpr char kKeyTxPwr[] = "txpwr";  // 3 байта: ver(1) | mode(0=manual,1=auto) | manual_dbm (int8)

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
esp_reset_reason_t boot_reset_reason = ESP_RST_UNKNOWN;
sm::TxPowerMode tx_mode = sm::TxPowerMode::Manual;
int8_t manual_tx_dbm = 14;
sm::AutoTxPower auto_tx;
uint32_t last_tracked_attempts = 0;

char line[sm::kCfgMaxLine + 16];
char out[3584];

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

void loadTxPowerPref(int8_t net_tx_dbm) {
  tx_mode = sm::TxPowerMode::Manual;
  manual_tx_dbm = net_tx_dbm;
  uint8_t b[3];
  size_t len = 0;
  if (kv_store->get(kKeyTxPwr, b, sizeof b, &len) && len == sizeof b && b[0] == 1 && b[1] <= 1) {
    tx_mode = b[1] == 1 ? sm::TxPowerMode::Auto : sm::TxPowerMode::Manual;
    int8_t saved = (int8_t)b[2];
    if (saved >= -9 && saved <= 28) manual_tx_dbm = saved;
  }
  auto_tx.begin(net_tx_dbm);
}

void saveTxPowerPref() {
  uint8_t b[3] = {1, (uint8_t)(tx_mode == sm::TxPowerMode::Auto ? 1 : 0), (uint8_t)manual_tx_dbm};
  kv_store->put(kKeyTxPwr, b, sizeof b);
}

void applyTxPower() {
  if (radio == nullptr) return;
  int8_t target = (tx_mode == sm::TxPowerMode::Auto) ? auto_tx.currentDbm() : manual_tx_dbm;
  radio->setTxPowerDbm(target);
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

const char* resetReasonName(esp_reset_reason_t r) {
  switch (r) {
    case ESP_RST_POWERON: return "poweron";
    case ESP_RST_EXT: return "ext";
    case ESP_RST_SW: return "sw";
    case ESP_RST_PANIC: return "panic";
    case ESP_RST_INT_WDT: return "int_wdt";
    case ESP_RST_TASK_WDT: return "task_wdt";
    case ESP_RST_WDT: return "wdt";
    case ESP_RST_DEEPSLEEP: return "deepsleep";
    case ESP_RST_BROWNOUT: return "brownout";
    case ESP_RST_SDIO: return "sdio";
#ifdef ESP_RST_USB
    case ESP_RST_USB: return "usb";
#endif
#ifdef ESP_RST_JTAG
    case ESP_RST_JTAG: return "jtag";
#endif
    default: return "other";
  }
}

const char* routeTypeName(uint8_t rt) {
  switch (rt) {
    case ROUTE_TYPE_TRANSPORT_FLOOD: return "TFLOOD";
    case ROUTE_TYPE_FLOOD: return "FLOOD";
    case ROUTE_TYPE_DIRECT: return "DIRECT";
    case ROUTE_TYPE_TRANSPORT_DIRECT: return "TDIRECT";
    default: return "?";
  }
}

const char* frameTypeName(uint8_t ft) {
  switch (ft) {
    case sm::kHs1: return "HS1";
    case sm::kHs2: return "HS2";
    case sm::kData: return "DATA";
    case sm::kAck: return "ACK";
    case sm::kNoSess: return "NOSESS";
    default: return "UNK";
  }
}

void formatHexBytes(const uint8_t* src, size_t n, char* dst, size_t cap) {
  static constexpr char kHex[] = "0123456789abcdef";
  if (cap == 0) return;
  size_t max_bytes = (cap - 1) / 2;
  if (n > max_bytes) n = max_bytes;
  for (size_t i = 0; i < n; i++) {
    dst[i * 2] = kHex[src[i] >> 4];
    dst[i * 2 + 1] = kHex[src[i] & 0x0Fu];
  }
  dst[n * 2] = '\0';
}

// --- USB-протокол ---

class Handlers final : public sm::CfgHandlers {
 public:
  bool loadObject(sm::ObjectCfg* c, sm::NetCode* n) override { return loadSettings(c, n); }

  bool saveObject(const sm::ObjectCfg& c, const sm::NetCode& n) override {
    uint8_t b[kSetMaxLen];
    size_t len = encodeSettings(c, n, b);
    if (len == 0 || !kv_store->put(kKeySet, b, len)) return false;
    // При явной смене настроек по USB сбрасываем ручной/авто оверрайд мощности,
    // чтобы подхватилась мощность из кода сети SMN1 (режим Manual по умолчанию).
    kv_store->del(kKeyTxPwr);
    return true;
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
    o["uptime_s"] = now / 1000u;
    o["reset_reason"] = resetReasonName(boot_reset_reason);
    sm::RadioDiag rd = radio != nullptr ? radio->diag() : sm::RadioDiag{};
    if (core == nullptr) {
      link["ready"] = false;
      link["last_ack_s"] = nullptr;
      link["queued"] = 0;
      link["radio"] = radio != nullptr;
    } else {
      sm::ObjectStatus st = core->status();
      sm::ObjectDiag od = core->diag(now);
      link["ready"] = st.link_ready;
      if (st.ever_acked) link["last_ack_s"] = (uint32_t)(now - st.last_ack_ms) / 1000;
      else link["last_ack_s"] = nullptr;
      link["queued"] = st.queued;
      link["radio"] = radio != nullptr;
      link["object"] = cfg.object;
      link["base_id"] = cfg.base_id;
      link["sess_ready"] = od.sess_ready;
      link["handshaking"] = od.handshaking;
      link["unanswered"] = od.unanswered;
      link["fast_retries"] = od.fast_retries;
      link["last_retries"] = st.last_retries;
      link["last_ack_evno"] = st.last_ack_evno;
      link["epoch"] = st.epoch;
      link["attempts"] = st.attempts;
      if (od.pending) link["next_try_s"] = od.next_try_s;
      else link["next_try_s"] = nullptr;
      if (has_valid_rx) {
        link["rssi"] = last_valid_rssi;
        link["snr_db10"] = last_valid_snr_db10;
      } else {
        link["rssi"] = nullptr;
        link["snr_db10"] = nullptr;
      }
      char health[32];
      sm::formatObjectHealth(od, rd, health, sizeof health);
      link["health"] = health;

      JsonObject proto = o["proto"].to<JsonObject>();
      proto["tx_ok"] = od.tx_ok;
      proto["tx_fail"] = od.tx_fail;
      proto["hs1"] = od.hs1_sent;
      proto["hs2"] = od.hs2_ok;
      proto["hs2_rx"] = od.hs2_rx;
      proto["hs2_id_miss"] = od.hs2_id_miss;
      proto["hs2_crypt_fail"] = od.hs2_crypt_fail;
      proto["data"] = od.data_sent;
      proto["ack"] = od.ack_ok;
      proto["nosess"] = od.nosess_rx;
      proto["wrong_base"] = od.wrong_base_rx;
      if (od.wrong_base_rx > 0) proto["last_wrong_base_id"] = od.last_wrong_base_id;
      else proto["last_wrong_base_id"] = nullptr;
    }

    JsonObject rf = o["rf"].to<JsonObject>();
    rf["ok"] = rd.radio_ok;
    rf["asleep"] = rd.radio_asleep;
    rf["lna"] = rd.lna_on;
    if (rd.has_noise) rf["noise_dbm"] = rd.noise_dbm;
    else rf["noise_dbm"] = nullptr;
    rf["rx_ok"] = rd.lora_rx_ok;
    rf["crc_err"] = rd.lora_crc_err;
    rf["tx"] = rd.lora_tx;
    rf["ch_rx"] = rd.ch_rx;
    rf["err_flags"] = rd.err_flags;
    if (core != nullptr) {
      rf["freq_khz"] = net.freq_khz;
      rf["bw_hz100"] = net.bw_hz100;
      rf["sf"] = net.sf;
      rf["cr"] = net.cr;
      rf["path_hash_size"] = net.path_hash_size;
      rf["region"] = net.region;
      char net_id[9];
      formatHexBytes(net.base_pub, 4, net_id, sizeof net_id);
      rf["net_id"] = net_id;
    }
    if (radio != nullptr) {
      rf["tx_dbm"] = radio->txDbm();
      rf["chip_tx_dbm"] = radio->chipTxDbm();
      rf["tx_mode"] = tx_mode == sm::TxPowerMode::Auto ? "auto" : "manual";
      rf["manual_tx_dbm"] = manual_tx_dbm;
      rf["fast_retry_ms"] = radio->fastRetryMs();
      uint8_t ch = radio->channelHash();
      char ch_hex[3];
      formatHexBytes(&ch, 1, ch_hex, sizeof ch_hex);
      rf["ch_hash"] = ch_hex;

      sm::RepeaterEntry reps[sm::kMaxRepeaters];
      size_t rcnt = radio->repeatersSnapshot(reps, sm::kMaxRepeaters);
      JsonArray rarr = rf["repeaters"].to<JsonArray>();
      for (size_t i = 0; i < rcnt; i++) {
        JsonObject ro = rarr.add<JsonObject>();
        char id_hex[7];
        formatHexBytes(reps[i].hash, reps[i].hash_len, id_hex, sizeof id_hex);
        ro["id"] = id_hex;
        if (reps[i].name[0] != '\0') ro["name"] = reps[i].name;
        ro["rssi"] = reps[i].rssi;
        ro["snr_db10"] = reps[i].snr_db10;
        ro["age_s"] = (uint32_t)(now - reps[i].last_seen_ms) / 1000u;
        ro["pkts"] = reps[i].packets;
      }

      MeshTransport::RouteDiag rtd = radio->routeDiag();
      JsonObject dir = rf["direct"].to<JsonObject>();
      dir["valid"] = rtd.direct_valid;
      dir["fails"] = rtd.direct_fails;
      if (rtd.direct_valid) {
        uint8_t hsz = (uint8_t)((rtd.direct_path_len >> 6) + 1u);
        uint8_t hops = (uint8_t)(rtd.direct_path_len & 63u);
        size_t blen = (size_t)hops * hsz;
        if (blen > MAX_PATH_SIZE) blen = MAX_PATH_SIZE;
        char path_hex[MAX_PATH_SIZE * 2 + 1];
        formatHexBytes(rtd.direct_path, blen, path_hex, sizeof path_hex);
        dir["hops"] = hops;
        dir["hsz"] = hsz;
        dir["path"] = path_hex;
      } else {
        dir["hops"] = 0;
        dir["hsz"] = 0;
        dir["path"] = "";
      }

      if (rtd.last_rx_valid) {
        JsonObject lrx = rf["last_rx"].to<JsonObject>();
        uint8_t hsz = (uint8_t)((rtd.last_rx_path_len >> 6) + 1u);
        uint8_t hops = (uint8_t)(rtd.last_rx_path_len & 63u);
        size_t blen = (size_t)hops * hsz;
        if (blen > MAX_PATH_SIZE) blen = MAX_PATH_SIZE;
        char path_hex[MAX_PATH_SIZE * 2 + 1];
        formatHexBytes(rtd.last_rx_path, blen, path_hex, sizeof path_hex);
        lrx["age_s"] = (uint32_t)(now - rtd.last_rx_ms) / 1000u;
        lrx["route"] = routeTypeName(rtd.last_rx_route_type);
        lrx["hops"] = hops;
        lrx["hsz"] = hsz;
        lrx["path"] = path_hex;
        lrx["frame"] = frameTypeName(rtd.last_rx_frame_type);
        lrx["len"] = rtd.last_rx_len;
        lrx["rssi"] = rtd.last_rx_rssi;
        lrx["snr_db10"] = rtd.last_rx_snr_db10;
      } else {
        rf["last_rx"] = nullptr;
      }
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
      radio != nullptr) {
    radio->confirmObjDirectRoute();
    if (radio->hasRx()) {
      has_valid_rx = true;
      last_valid_rssi = radio->lastRssi();
      last_valid_snr_db10 = radio->lastSnrDb10();
      if (tx_mode == sm::TxPowerMode::Auto && kind == sm::ObjectCore::RxKind::Ack) {
        if (auto_tx.onSuccess(last_valid_rssi, last_valid_snr_db10, core->status().last_retries)) {
          applyTxPower();
        }
      }
    }
  }
}

void handleButton(uint32_t now) {
  sm::ButtonEvent ev = io.pollButton(now);
  ui.onHoldProgress(io.buttonHolding(now), now);
  bool configured = core != nullptr;
  sm::ObjectUiAction act = ui.handleButton(ev, configured, now);
  if (!configured) return;
  switch (act) {
    case sm::ObjectUiAction::StartLinkTest: {
      uint32_t start_att = core->status().attempts;
      uint32_t evno = (radio != nullptr) ? core->triggerManualTest(now) : 0;
      ui.startLinkTest(evno, core->status().epoch, start_att, radio != nullptr, now);
      break;
    }
    case sm::ObjectUiAction::ToggleTxPowerMode:
      tx_mode = (tx_mode == sm::TxPowerMode::Auto) ? sm::TxPowerMode::Manual : sm::TxPowerMode::Auto;
      if (tx_mode == sm::TxPowerMode::Auto) auto_tx.begin(net.tx_dbm);
      applyTxPower();
      saveTxPowerPref();
      break;
    case sm::ObjectUiAction::StepTxPowerDbm:
      tx_mode = sm::TxPowerMode::Manual;
      manual_tx_dbm = sm::nextManualTxDbm(manual_tx_dbm);
      applyTxPower();
      saveTxPowerPref();
      break;
    case sm::ObjectUiAction::None:
      break;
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
  v.tx_mode = tx_mode;
  v.manual_tx_dbm = manual_tx_dbm;
  v.max_tx_dbm = auto_tx.maxDbm();
  v.odiag = core->diag(now);
  v.now_ms = now;
  if (radio != nullptr) {
    v.rdiag = radio->diag();
    v.repeater_count = radio->repeatersSnapshot(v.repeaters, 4);
  }
  return v;
}

}  // namespace

void setup() {
  esp_log_level_set("*", ESP_LOG_NONE);   // порт несёт только протокол с первого байта
  boot_reset_reason = esp_reset_reason();
  const bool radio_retry = boot_reset_reason == ESP_RST_SW && radio_retry_mark == kRadioRetryMark;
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
    loadTxPowerPref(net.tx_dbm);
    applyTxPower();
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
  last_tracked_attempts = core->status().attempts;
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
    sm::ObjectStatus st = core->status();
    if (st.attempts != last_tracked_attempts) {
      last_tracked_attempts = st.attempts;
      if (tx_mode == sm::TxPowerMode::Auto && st.unanswered >= 2 &&
          auto_tx.onRetry(st.unanswered)) {
        applyTxPower();
      }
    }
    ui.updateLinkTest(st, has_valid_rx, last_valid_rssi, cfg.fast_retries, millis());
  }
  now = millis();
  ui.loop(now, view(now));
  bool usb_on = usbActive(now);
  if (core != nullptr && radio == nullptr && !usb_on && (uint32_t)(now - started_ms) >= kRadioRetryMs) {
    radio_retry_mark = kRadioRetryMark;
    ESP.restart();
  }
  if (core == nullptr) return;

  // Когда открыт экран RF DIAG или REPEATERS — держим радио в приёме, чтобы в реальном времени
  // видеть шум, ретрансляторы, LoRa-пакеты и ошибки CRC. На остальных экранах усыпляем радио
  // (SX1262 + FEM), когда ядро не ждёт ответа из эфира хотя бы kMinLightSleepMs.
  bool live_rf_view = ui.isOn() &&
                      (ui.page() == sm::ObjectPage::RfDiag || ui.page() == sm::ObjectPage::Repeaters);
  if (radio != nullptr) {
    if (live_rf_view) {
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
