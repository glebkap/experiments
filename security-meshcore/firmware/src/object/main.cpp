// Объектовый прибор (Heltec WiFi LoRa 32 V4).
// Без настроек — только USB-протокол настройки и «не настроен» на экране; с настройками —
// ObjectCore (входы, батарея, кнопка, радио MeshCore) и USB-протокол.
// После успешных set и erase прибор перезапускается: новое состояние берётся из flash.
#include <Arduino.h>
#include <cfgproto.h>
#include <monocypher.h>
#include <netcode.h>
#include <noise_ik.h>
#include <object_core.h>
#include <string.h>
#include <target.h>

#include "../common/esp_rng.h"
#include "../common/fs_kv.h"
#include "../common/mesh_transport.h"
#include "../common/usb_lines.h"
#include "board_inputs.h"
#include "ui.h"

namespace {

constexpr char kVer[] = "0.1.0";
constexpr uint16_t kDefaultScreenS = 60;

// Ключи хранилища (evq — у EventQueue).
constexpr char kKeyDev[] = "devkey";   // 32 байта закрытого ключа прибора
constexpr char kKeyNet[] = "net";      // код сети в двоичном виде (43 байта, как SMN1-…)
constexpr char kKeyCfg[] = "cfg";      // ObjectCfg, версия kCfgVersion

constexpr uint8_t kCfgVersion = 1;
constexpr size_t kInputRec = 12;
constexpr size_t kCfgLen = 1 + 9 + kInputRec * sm::INPUT_COUNT;
constexpr size_t kNetLen = 43;

EspRng rng;
FsKv kv;
UsbLines usb;
BoardInputs io;
Ui ui;

// Радио, если модуль не запустился: прибор копит события, связи нет.
struct NoRadio : sm::Radio {
  bool send(const uint8_t*, size_t) override { return false; }
} no_radio;

MeshTransport* radio = nullptr;
sm::ObjectCore* core = nullptr;
sm::ObjectCfg cfg;
bool restart_pending = false;

char line[sm::kCfgMaxLine + 16];
char out[1536];

// --- записи хранилища (LE) ---

void put16(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
}
uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// version u8 | object u16 | test_min u16 | retries u8 | batt_mv u16 | screen_s u16 |
// 7 × (purpose u8, contact u8, zone u16, part u8, debounce_ms u16, restore u8, min_s u16, code u16)
void encodeCfg(const sm::ObjectCfg& c, uint8_t b[kCfgLen]) {
  b[0] = kCfgVersion;
  put16(b + 1, c.object);
  put16(b + 3, c.test_period_min);
  b[5] = c.fast_retries;
  put16(b + 6, c.batt_low_mv);
  put16(b + 8, c.screen_s);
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
}

bool decodeCfg(const uint8_t* b, size_t n, sm::ObjectCfg* c) {
  if (n != kCfgLen || b[0] != kCfgVersion) return false;
  sm::ObjectCfg r;
  memset(&r, 0, sizeof r);
  r.object = get16(b + 1);
  r.test_period_min = get16(b + 3);
  r.fast_retries = b[5];
  r.batt_low_mv = get16(b + 6);
  r.screen_s = get16(b + 8);
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    const uint8_t* p = b + 10 + i * kInputRec;
    if (p[0] > (uint8_t)sm::Purpose::Custom || p[1] > (uint8_t)sm::Contact::EOL2 || p[7] > 1) return false;
    sm::InputCfg& x = r.in[i];
    x.purpose = (sm::Purpose)p[0];
    x.contact = (sm::Contact)p[1];
    x.zone = get16(p + 2);
    x.part = p[4];
    x.debounce_ms = get16(p + 5);
    x.report_restore = p[7] == 1;
    x.min_interval_s = get16(p + 8);
    x.custom_code = get16(p + 10);
  }
  if (!sm::validObjectCfg(r)) return false;
  *c = r;
  return true;
}

// Раскладка кода сети (netcode.cpp): base_pub 32 | freq u32 | bw u16 | sf | cr | tx | crc16.
void encodeNet(const sm::NetCode& n, uint8_t b[kNetLen]) {
  memcpy(b, n.base_pub, 32);
  for (int i = 0; i < 4; i++) b[32 + i] = (uint8_t)(n.freq_khz >> (8 * i));
  put16(b + 36, n.bw_hz100);
  b[38] = n.sf;
  b[39] = n.cr;
  b[40] = (uint8_t)n.tx_dbm;
  put16(b + 41, sm::crc16Ccitt(b, 41));
}

bool decodeNet(const uint8_t* b, size_t len, sm::NetCode* n) {
  if (len != kNetLen || sm::crc16Ccitt(b, 41) != get16(b + 41)) return false;
  sm::NetCode r;
  memcpy(r.base_pub, b, 32);
  r.freq_khz = (uint32_t)b[32] | ((uint32_t)b[33] << 8) | ((uint32_t)b[34] << 16) | ((uint32_t)b[35] << 24);
  r.bw_hz100 = get16(b + 36);
  r.sf = b[38];
  r.cr = b[39];
  r.tx_dbm = (int8_t)b[40];
  char s[sm::kNetCodeStrLen + 1];
  if (sm::formatNetCode(r, s, sizeof s) == 0) return false;   // поля вне границ
  *n = r;
  return true;
}

bool loadSettings(sm::ObjectCfg* c, sm::NetCode* n) {
  uint8_t b[kCfgLen > kNetLen ? kCfgLen : kNetLen];
  size_t len = 0;
  if (!kv.get(kKeyNet, b, sizeof b, &len) || !decodeNet(b, len, n)) return false;
  return kv.get(kKeyCfg, b, sizeof b, &len) && decodeCfg(b, len, c);
}

bool loadDeviceKey(sm::KeyPair* kp) {
  uint8_t priv[32];
  size_t len = 0;
  bool ok = kv.get(kKeyDev, priv, sizeof priv, &len) && len == sizeof priv;
  if (ok) sm::keypairFromPriv(priv, kp);
  crypto_wipe(priv, sizeof priv);
  return ok;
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
    uint8_t nb[kNetLen], cb[kCfgLen], old[kNetLen];
    encodeNet(n, nb);
    encodeCfg(c, cb);
    size_t old_len = 0;
    bool had = kv.get(kKeyNet, old, sizeof old, &old_len);
    if (!kv.put(kKeyNet, nb, sizeof nb)) return false;
    if (!kv.put(kKeyCfg, cb, sizeof cb)) {
      // net и cfg — одна запись настроек: возвращаем прежний net
      if (had) kv.put(kKeyNet, old, old_len);
      else kv.del(kKeyNet);
      return false;
    }
    restart_pending = true;
    return true;
  }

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
    bool have = kv.get(kKeyDev, priv, sizeof priv, &len) && len == sizeof priv;
    if (!have) {
      rng.reseed();   // свежая затравка от шума АЦП; АЦП перенастраивается при чтении
      rng.fill(priv, sizeof priv);
      have = kv.put(kKeyDev, priv, sizeof priv);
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
    JsonObject link = o["link"].to<JsonObject>();
    if (core == nullptr) {
      link["ready"] = false;
      link["last_ack_s"] = nullptr;
      link["queued"] = 0;
      return;
    }
    sm::ObjectStatus st = core->status();
    link["ready"] = st.link_ready;
    if (st.ever_acked) link["last_ack_s"] = (uint32_t)(millis() - st.last_ack_ms) / 1000;
    else link["last_ack_s"] = nullptr;
    link["queued"] = st.queued;
  }

  bool eraseAll() override {
    if (!kv.wipe()) return false;
    restart_pending = true;
    return true;
  }

  bool provisioned() override {
    sm::ObjectCfg c;
    sm::NetCode n;
    return loadSettings(&c, &n);
  }

  bool provisionBase(const uint8_t*, const sm::NetCode&, uint8_t, uint8_t) override { return false; }
} handlers;

void onRadioFrame(const uint8_t* f, size_t n, void*) {
  if (core != nullptr) core->onFrame(f, n, millis());
}

void serveUsb() {
  size_t n = 0;
  if (!usb.poll(line, sizeof line, &n)) return;
  size_t k = sm::handleLine(line, n, false, kVer, handlers, out, sizeof out);
  if (k > 0) usb.reply(out);   // 0 — ответ не уместился: запрос остаётся без ответа
  if (restart_pending) {
    Serial.flush();
    delay(100);   // последний пакет USB уходит к хосту
    ESP.restart();
  }
}

UiView view(uint32_t now) {
  UiView v;
  memset(&v, 0, sizeof v);
  if (core == nullptr) return v;
  v.configured = true;
  v.object = cfg.object;
  for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) {
    v.in[i] = core->inputState(i);
    v.off[i] = cfg.in[i].purpose == sm::Purpose::Off;
  }
  sm::ObjectStatus st = core->status();
  v.ever_acked = st.ever_acked;
  v.ack_age_s = (now - st.last_ack_ms) / 1000;
  v.queued = st.queued;
  return v;
}

}  // namespace

void setup() {
  rng.begin();   // до первого использования АЦП (board.begin() подключает вывод батареи)
  usb.begin();
  board.begin();
  bool fs_ok = kv.begin();

  sm::NetCode net;
  sm::KeyPair kp;
  bool configured = fs_ok && loadSettings(&cfg, &net) && loadDeviceKey(&kp);

  sm::Contact contact[sm::INPUT_COUNT];
  for (size_t i = 0; i < sm::INPUT_COUNT; i++)
    contact[i] = configured ? cfg.in[i].contact : sm::Contact::NC;
  io.begin(contact);
  uint32_t now = millis();
  io.battery(now);
  ui.begin(configured ? cfg.screen_s : kDefaultScreenS, now);
  if (!configured) return;

  static MeshTransport transport;
  sm::Radio* r = &no_radio;
  if (transport.begin(net)) {
    radio = &transport;
    r = &transport;
  }
  static sm::ObjectCore object(cfg, kp, net.base_pub, *r, rng, kv);
  crypto_wipe(&kp, sizeof kp);
  core = &object;
  if (radio != nullptr) radio->onFrame(onRadioFrame, nullptr);
  now = millis();
  core->onBattery(io.battMv(), now);
  core->begin(now);
}

void loop() {
  serveUsb();
  uint32_t now = millis();
  if (io.sample(now) && core != nullptr)
    for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) core->onSample(i, io.mv(i), now);
  if (io.battery(now) && core != nullptr) core->onBattery(io.battMv(), now);
  if (io.buttonShort(now) && ui.press(now) && core != nullptr) core->onButton(now);
  if (radio != nullptr) radio->loop();
  if (core != nullptr) core->tick(millis());
  now = millis();
  ui.loop(now, view(now));
}
