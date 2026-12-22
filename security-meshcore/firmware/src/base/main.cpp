// Базовый приёмник (Heltec WiFi LoRa 32 V4).
// Не настроен — только USB-протокол настройки (info, provision); радио не запускается.
// Настроен — радио MeshCore и BaseCore; USB-порт с первого байта принадлежит SurgardLink:
// никакого JSON и текста, только строки Sur-Gard наружу и 0x06/0x15 внутрь.
// Вернуть прибор в «не настроен» можно только esptool erase_flash и новой прошивкой.
// Экран OLED 128×64 и кнопка PRG (GPIO0) активны (постраничная отрисовка без задержек);
// Wi-Fi и BLE не используются.
#include <Arduino.h>
#include <base_core.h>
#include <button.h>
#include <cfgproto.h>
#include <esp_log.h>
#include <freertos/FreeRTOS.h>
#include <hal/usb_serial_jtag_ll.h>
#include <host_gate.h>
#include <monocypher.h>
#include <netcode.h>
#include <noise_ik.h>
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
#include "ui.h"

namespace {

#ifndef SM_FW_VERSION
#define SM_FW_VERSION "0.1.0"
#endif
constexpr char kVer[] = SM_FW_VERSION;

// Ключи хранилища (d<n>, q<n>, qh — у BaseCore).
constexpr char kKeyBase[] = "basekey";   // 32 байта закрытого ключа сети (пишется последним)
constexpr char kKeyNet[] = "net";        // код сети в двоичном виде (43 или 46..74 байта, как SMN1-…)
constexpr char kKeyCfg[] = "bcfg";       // v1: ver|rr|line (3 Б); v2: ver|rr|line|base_id (4 Б)

constexpr uint8_t kCfgVersionV1 = 1;
constexpr uint8_t kCfgVersion = 2;
constexpr size_t kCfgLenV1 = 3;
constexpr size_t kCfgLen = 4;
constexpr size_t kNetMaxLen = sm::kNetCodeMaxBinLen;

// Радио не запустилось: в порт ничего не пишется, через 30 с перезапуск.
constexpr uint32_t kRadioRetryMs = 30000;
// Serial.write/flush (ответы USB-протокола) ждут не дольше: захват блокировки HWCDC и
// ожидание места в буфере, если хост не читает (по умолчанию в ядре — 100 мс).
// Строки Sur-Gard идут мимо Serial.write (UsjFifo/HostGate) и не ждут вовсе.
constexpr uint32_t kTxTimeoutMs = 10;

#if SM_SELFTEST
constexpr uint32_t kSelftestMs = 10000;
constexpr uint16_t kSelftestObject = 123;
constexpr uint16_t kSelftestMaxZone = 999;
#endif

EspRng rng;
NvsKv raw_kv;
std::optional<sm::SealingKv> sealed_kv;
sm::KvStore* kv_store = &raw_kv;
sm::SecurityStatus sec_status;
UsbLines usb;
BaseUi ui;
sm::Button btn;

constexpr uint32_t kUsbGraceMs = 5000;
uint32_t last_sof_idx = 0;
uint32_t last_usb_ms = 0;
bool usb_seen = false;

char line[sm::kCfgMaxLine + 16];
char out[256];
bool restart_pending = false;

// --- записи хранилища ---

bool loadNet(sm::NetCode* n) {
  uint8_t b[kNetMaxLen];
  size_t len = 0;
  return kv_store->get(kKeyNet, b, sizeof b, &len) && sm::decodeNetBin(b, len, n);
}

bool loadCfg(sm::BaseCfg* c) {
  uint8_t b[kCfgLen];
  size_t len = 0;
  if (!kv_store->get(kKeyCfg, b, sizeof b, &len)) return false;
  if (len == kCfgLen && b[0] == kCfgVersion) {
    if (b[1] > 99 || b[2] > 9) return false;
    c->rr = b[1];
    c->line = b[2];
    c->base_id = b[3];
    return true;
  }
  if (len == kCfgLenV1 && b[0] == kCfgVersionV1) {
    if (b[1] > 99 || b[2] > 9) return false;
    c->rr = b[1];
    c->line = b[2];
    c->base_id = 0;
    return true;
  }
  return false;
}

// Настроен: все три записи читаются и годны, открытый ключ из basekey равен net.base_pub.
bool loadSettings(sm::BaseCfg* c, sm::NetCode* n, sm::KeyPair* kp) {
  if (!loadNet(n) || !loadCfg(c)) return false;
  uint8_t priv[32];
  size_t len = 0;
  bool ok = kv_store->get(kKeyBase, priv, sizeof priv, &len) && len == sizeof priv;
  if (ok) {
    sm::keypairFromPriv(priv, kp);
    ok = memcmp(kp->pub, n->base_pub, sizeof kp->pub) == 0;
    if (!ok) crypto_wipe(kp, sizeof *kp);
  }
  crypto_wipe(priv, sizeof priv);
  return ok;
}

// --- USB-протокол (только без настроек) ---

class Handlers final : public sm::CfgHandlers {
 public:
  bool loadObject(sm::ObjectCfg*, sm::NetCode*) override { return false; }
  bool saveObject(const sm::ObjectCfg&, const sm::NetCode&) override { return false; }
  bool runningObject(sm::ObjectCfg*, sm::NetCode*) override { return false; }
  void requestRestart() override {}
  bool devicePub(uint8_t*) override { return false; }
  bool ensureDeviceKey() override { return false; }
  void fillState(JsonObject) override {}
  bool eraseAll() override { return false; }
  size_t queuedEvents() override { return 0; }
  bool dropQueue() override { return true; }

  bool provisioned() override {
    sm::BaseCfg c;
    sm::NetCode n;
    sm::KeyPair kp;
    bool ok = loadSettings(&c, &n, &kp);
    crypto_wipe(&kp, sizeof kp);
    return ok;
  }

  sm::SecurityStatus security() const override { return sec_status; }

  // Настройка — только на хранилище без очереди: qh читается (очередь прежней настройки) —
  // not_empty, ничего не пишется; выход — erase_flash. Сначала net и bcfg, затем qh (initStore)
  // и последним basekey: сбой до qh не оставляет «осиротевший» qh, а сбой basekey откатывает qh.
  sm::ProvisionResult provisionBase(const uint8_t priv[32], const sm::NetCode& n, uint8_t rr,
                                    uint8_t ln, uint8_t base_id) override {
    uint8_t probe[256];
    size_t probe_len = 0;
    if (kv_store->get("qh", probe, sizeof probe, &probe_len)) return sm::ProvisionResult::NotEmpty;
    uint8_t nb[kNetMaxLen];
    size_t nlen = sm::encodeNetBin(n, nb, sizeof nb);
    if (nlen == 0 || !kv_store->put(kKeyNet, nb, nlen)) return sm::ProvisionResult::Store;
    const uint8_t cb[kCfgLen] = {kCfgVersion, rr, ln, base_id};
    if (!kv_store->put(kKeyCfg, cb, sizeof cb)) return sm::ProvisionResult::Store;
    switch (sm::BaseCore::initStore(*kv_store)) {
      case sm::BaseCore::InitStore::NotEmpty: return sm::ProvisionResult::NotEmpty;
      case sm::BaseCore::InitStore::Failed: return sm::ProvisionResult::Store;
      case sm::BaseCore::InitStore::Ok: break;
    }
    if (!kv_store->put(kKeyBase, priv, 32)) {
      kv_store->del("qh");
      return sm::ProvisionResult::Store;
    }
    restart_pending = true;
    return sm::ProvisionResult::Ok;
  }
} handlers;

void serveUsb() {
  size_t n = 0;
  if (!usb.poll(line, sizeof line, &n)) return;
  size_t k = sm::handleLine(line, n, true, kVer, handlers, out, sizeof out);
  crypto_wipe(line, sizeof line);   // строка provision несёт секрет сети
  if (k > 0) usb.reply(out);        // 0 — ответ не уместился: запрос остаётся без ответа
  if (restart_pending) {
    Serial.setTxTimeoutMs(500);
    Serial.flush();
    delay(100);   // последний пакет USB уходит к хосту
    ESP.restart();
  }
}

// --- порт ЦО ---

// Аппаратная сторона порта ЦО для sm::HostGate (логика ожидания строк — в lib/proto/host_gate):
// приём — Serial (HWCDC), передача — мимо HWCDC, прямо в FIFO конечной точки IN USB-Serial/JTAG
// (64 байта, строка — 21). HWCDC::write в ядре 2.0.17 при connected == false разрешает
// прерывание IN_EMPTY раньше, чем кладёт данные в кольцевой буфер, и строка лежит до следующей
// записи (на плате: пары одинаковых строк с опозданием на 2 с); при закрытом порте он копит
// строки и режет их при переполнении. В Serial в этом режиме ничего не пишется, поэтому
// обработчик HWCDC в FIFO не пишет.
class UsjFifo final : public sm::HostFifo {
 public:
  // Хост забрал прежний пакет: FIFO пуст и принимает данные.
  bool free() override { return usb_serial_jtag_ll_txfifo_writable() != 0; }

  // При free() FIFO пуст, и 21 байт помещается целиком. Если всё же уложилась только часть
  // (FIFO занят чужими байтами), начало строки уже не забрать: оно отправляется как есть,
  // а put возвращает false — строка остаётся ждать и при следующем free() уходит целиком.
  // ЦО увидит одну негодную строку (обрывок, слитый со следующей копией) и не ответит;
  // SurgardLink повторит строку через 2 с. Обрывка, за которым ничего не следует, не бывает.
  bool put(const uint8_t* p, size_t n) override {
    if (!free()) return false;
    portENTER_CRITICAL(&tx_mux_);
    uint32_t w = usb_serial_jtag_ll_write_txfifo(p, (uint32_t)n);
    usb_serial_jtag_ll_txfifo_flush();
    portEXIT_CRITICAL(&tx_mux_);
    return w == n;
  }

  // Маска 0x7F защищает от бита чётности 7E1 (NAK 0x15 с чётным битом приходит как 0x95).
  int rx() override {
    int c = Serial.read();
    return c >= 0 ? (c & 0x7F) : -1;
  }

 private:
  portMUX_TYPE tx_mux_ = portMUX_INITIALIZER_UNLOCKED;
  static_assert(sm::SG_LINE_LEN <= 64, "строка Sur-Gard — один пакет USB");
  static_assert(sm::SG_LINE_LEN <= sm::HostGate::kMaxLine, "строка Sur-Gard помещается в HostGate");
};

UsjFifo usj_fifo;
sm::HostGate host(usj_fifo);
MeshTransport* radio = nullptr;
sm::BaseCore* core = nullptr;
sm::BaseCfg active_cfg{1, 1, 1};
sm::NetCode active_net{};
bool provisioned_mode = false;
bool fatal_fault = false;
uint32_t started_ms = 0;

#if SM_SELFTEST
uint32_t selftest_last_ms = 0;
uint16_t selftest_zone = 0;

// Через 10 с после запуска и далее раз в 10 с: E130, раздел 1, зона 1, 2 … 999, 1 …
void selftest(uint32_t now) {
  if ((uint32_t)(now - selftest_last_ms) < kSelftestMs) return;
  selftest_last_ms = now;
  uint16_t next_zone = selftest_zone >= kSelftestMaxZone ? 1 : (uint16_t)(selftest_zone + 1);
  sm::Event e;
  e.evno = next_zone;
  e.qual = sm::QUAL_EVENT;
  e.code = 130;
  e.part = 1;
  e.zone = next_zone;
  if (core->injectForSelftest(kSelftestObject, e)) selftest_zone = next_zone;
}
#endif

void onRadioFrame(const uint8_t* f, size_t n, void*) {
  if (core == nullptr) return;
  uint32_t now = millis();
  if (radio != nullptr && radio->hasRx())
    core->onFrame(f, n, now, radio->lastRssi(), radio->lastSnrDb10());
  else
    core->onFrame(f, n, now);
}

bool usbActive(uint32_t now) {
  uint32_t sof = USB_SERIAL_JTAG.fram_num.sof_frame_index;
  if (HWCDC::isPlugged() || sof != last_sof_idx) {
    last_sof_idx = sof;
    last_usb_ms = now;
    usb_seen = true;
  }
  return usb_seen && (uint32_t)(now - last_usb_ms) < kUsbGraceMs;
}

void serviceUi(uint32_t now) {
  sm::ButtonEvent ev = btn.poll(digitalRead(PIN_USER_BTN) == LOW, now);
  bool holding = btn.holding(now);
  ui.onHoldProgress(holding, now);
  size_t ev_cnt = core != nullptr ? core->eventLogCount() : 0;
  ui.onButton(ev, ev_cnt, now);

  BaseUiView v{};
  v.provisioned = provisioned_mode;
  v.fatal_fault = fatal_fault;
  v.radio_ok = radio != nullptr;
  v.usb_ok = usbActive(now);
  v.base_id = active_cfg.base_id;
  v.rr = active_cfg.rr;
  v.line = active_cfg.line;
  v.net = active_net;
  v.actual_tx_dbm = radio != nullptr ? radio->txDbm() : active_net.tx_dbm;
  v.hold_active = holding;
  v.hold_pct = btn.holdPercent(now);
  if (core != nullptr) {
    v.stalled = core->stalled();
    v.sc_ok = core->scOk(now);
    v.sc_ever_ack = core->scEverAck();
    v.devices_24h = core->devices24h(now);
    v.sc_queue = core->queued();
    v.stats = core->stats24h(now);
    v.core = core;
  }
  ui.loop(now, v);
}

}  // namespace

void setup() {
  esp_log_level_set("*", ESP_LOG_NONE);   // порт несёт только протокол с первого байта
  rng.begin();   // до первого использования АЦП (board.begin() подключает вывод батареи)
  board.begin();
  pinMode(PIN_USER_BTN, INPUT_PULLUP);
  ui.begin(millis());
  uint8_t kek[32];
  bool sec_ok = hwSecurityInit(&sec_status, kek);
  // На базовом allow_erase=false: сбой NVS/HMAC никогда не стирает очередь и не возвращает
  // прибор в режим USB-настройки — молчим для ЦО и пробуем перезапуск через 30 с.
  bool fs_ok = sec_ok && raw_kv.begin(false);
  if (fs_ok && sec_status.kv_enc) {
    sealed_kv.emplace(raw_kv, rng, kek);
    kv_store = &*sealed_kv;
  }
  crypto_wipe(kek, sizeof kek);
  started_ms = millis();
  if (!fs_ok) {
    fatal_fault = true;
    return;
  }

  sm::BaseCfg cfg;
  sm::NetCode net;
  sm::KeyPair kp;
  provisioned_mode = loadSettings(&cfg, &net, &kp);
  if (provisioned_mode) {
    active_cfg = cfg;
    active_net = net;
  }

  // ПОРЯДОК: радио — до Serial.begin(). При сбое запуска MeshCore печатает в Serial
  // «ERROR: radio init failed», а до Serial.begin() HWCDC::write ничего не отправляет.
  // См. mesh_transport.h.
  static MeshTransport transport;
  if (provisioned_mode && transport.begin(net, &rng)) radio = &transport;
  started_ms = millis();
  if (provisioned_mode && radio == nullptr) {
    // Базовый, который не слышит приборы, не должен выглядеть живым для ЦО: ни строки
    // в порт (без контроля связи ЦО сообщит о потере приёмника), перезапуск через 30 с.
    crypto_wipe(&kp, sizeof kp);
    return;
  }

  usb.begin();
  Serial.setTxTimeoutMs(kTxTimeoutMs);
  last_sof_idx = USB_SERIAL_JTAG.fram_num.sof_frame_index;
  if (!provisioned_mode) return;

  static sm::BaseCore base(cfg, kp, *radio, rng, *kv_store, host);
  crypto_wipe(&kp, sizeof kp);
  core = &base;
  radio->onFrame(onRadioFrame, nullptr);
#if SM_SELFTEST
  selftest_last_ms = millis();
#endif
}

void loop() {
  uint32_t now = millis();
  if (fatal_fault) {
    serviceUi(now);
    if ((uint32_t)(now - started_ms) >= kRadioRetryMs) ESP.restart();
    delay(10);
    return;
  }
  if (!provisioned_mode) {
    serveUsb();
    serviceUi(millis());
    return;
  }
  if (radio == nullptr) {
    serviceUi(now);
    if ((uint32_t)(now - started_ms) >= kRadioRetryMs) ESP.restart();
    delay(10);
    return;
  }
  radio->loop();
  now = millis();
  host.pump(now);   // свежий now_ до core->tick() (исключает устаревшее taken_at_)
  core->tick(now);
#if SM_SELFTEST
  selftest(now);
#endif
  host.pump(millis());
  serviceUi(millis());
}
