#include "cfgproto.h"

#include <monocypher.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "noise_ik.h"

namespace sm {

namespace {

// Распределитель документа, стирающий память при освобождении: документ запроса
// provision держит строку секрета сети. (ArduinoJson 7 копирует все строки, кроме литералов.)
class WipingAllocator : public ArduinoJson::Allocator {
 public:
  void* allocate(size_t size) override {
    if (size > SIZE_MAX - kHdr) return nullptr;
    uint8_t* p = (uint8_t*)malloc(kHdr + size);
    if (p == nullptr) return nullptr;
    memcpy(p, &size, sizeof size);
    return p + kHdr;
  }
  void deallocate(void* ptr) override {
    if (ptr == nullptr) return;
    uint8_t* p = (uint8_t*)ptr - kHdr;
    crypto_wipe(p, kHdr + sizeOf(ptr));
    free(p);
  }
  void* reallocate(void* ptr, size_t new_size) override {
    void* q = allocate(new_size);
    if (q == nullptr || ptr == nullptr) return q;
    size_t old = sizeOf(ptr);
    memcpy(q, ptr, old < new_size ? old : new_size);
    deallocate(ptr);
    return q;
  }

 private:
  static constexpr size_t kHdr = alignof(max_align_t) > sizeof(size_t) ? alignof(max_align_t) : sizeof(size_t);
  static size_t sizeOf(void* ptr) {
    size_t size;
    memcpy(&size, (uint8_t*)ptr - kHdr, sizeof size);
    return size;
  }
};

const char* const kPurpose[] = {"off",   "burglary", "panic",   "fire",    "tamper",
                                "aux24", "leak",     "ac_loss", "arm_key", "custom"};
const char* const kContact[] = {"no", "nc", "eol", "eol2"};
constexpr size_t kPurposeCount = sizeof kPurpose / sizeof kPurpose[0];
constexpr size_t kContactCount = sizeof kContact / sizeof kContact[0];

// Строка JSON без встроенных NUL (\u0000); nullptr, если не строка или содержит '\0'.
const char* getStr(JsonVariantConst v) {
  if (!v.is<JsonString>()) return nullptr;
  JsonString js = v.as<JsonString>();
  if (js.c_str() == nullptr || strlen(js.c_str()) != js.size()) return nullptr;
  return js.c_str();
}

// Индекс строки v в names; -1, если v не строка или её нет в списке.
int lookup(JsonVariantConst v, const char* const* names, size_t count) {
  const char* s = getStr(v);
  if (s == nullptr) return -1;
  for (size_t i = 0; i < count; i++)
    if (strcmp(s, names[i]) == 0) return (int)i;
  return -1;
}

// Целое JSON в [lo, hi]; булево, дробное и строка — нет.
template <typename T>
bool getInt(JsonVariantConst v, long lo, long hi, T* out) {
  if (!v.is<long>()) return false;
  long x = v.as<long>();
  if (x < lo || x > hi) return false;
  *out = (T)x;
  return true;
}

// Строка JSON -> NetCode; false, если поля нет, оно не строка или код неверен.
bool getNet(JsonVariantConst v, NetCode* out) {
  const char* s = getStr(v);
  return s != nullptr && parseNetCode(s, out);
}

// Читатель буфера для deserializeJson: запоминает позицию, чтобы отсечь хвостовой мусор.
class SpanReader {
 public:
  SpanReader(const char* data, size_t len) : data_(data), len_(len), pos_(0) {}
  int read() { return pos_ < len_ ? (unsigned char)data_[pos_++] : -1; }
  size_t readBytes(char* dst, size_t n) {
    size_t k = len_ - pos_;
    if (n < k) k = n;
    if (k > 0) {
      memcpy(dst, data_ + pos_, k);
      pos_ += k;
    }
    return k;
  }
  bool trailingOk() const {
    for (size_t i = pos_; i < len_; i++) {
      char c = data_[i];
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
  }

 private:
  const char* data_;
  size_t len_;
  size_t pos_;
};

void hex32(const uint8_t b[32], char out[65]) {
  static const char d[] = "0123456789abcdef";
  for (size_t i = 0; i < 32; i++) {
    out[2 * i] = d[b[i] >> 4];
    out[2 * i + 1] = d[b[i] & 15];
  }
  out[64] = 0;
}

bool parseInput(JsonVariantConst v, uint8_t idx, InputCfg* c) {
  if (!v.is<JsonObjectConst>()) return false;
  int p = lookup(v["purpose"], kPurpose, kPurposeCount);
  int k = lookup(v["contact"], kContact, kContactCount);
  if (p < 0 || k < 0) return false;
  c->purpose = (Purpose)p;
  c->contact = (Contact)k;
  if (!getInt(v["zone"], 0, 0xFFFF, &c->zone)) return false;
  if (!getInt(v["part"], 0, 0xFF, &c->part)) return false;
  if (!getInt(v["debounce_ms"], 0, 0xFFFF, &c->debounce_ms)) return false;
  if (!v["restore"].is<bool>()) return false;
  c->report_restore = v["restore"].as<bool>();
  if (!getInt(v["min_s"], 0, 0xFFFF, &c->min_interval_s)) return false;
  c->custom_code = 0;   // code обязателен только для custom
  if ((c->purpose == Purpose::Custom || !v["code"].isUnbound()) &&
      !getInt(v["code"], 0, 0xFFFF, &c->custom_code))
    return false;
  return validInputCfg(idx, *c);
}

// Разбор cfg. nullptr — успех, иначе имя поля для bad_cfg:<поле>.
const char* parseCfg(JsonVariantConst v, ObjectCfg* c) {
  if (!v.is<JsonObjectConst>()) return "cfg";
  *c = ObjectCfg{};
  if (!getInt(v["object"], 1, 9999, &c->object)) return "object";
  if (!v["base_id"].isUnbound() && !getInt(v["base_id"], 0, 255, &c->base_id)) return "base_id";
  if (!getInt(v["test_min"], 1, 1440, &c->test_period_min)) return "test_min";
  if (!getInt(v["retries"], 1, 8, &c->fast_retries)) return "retries";
  if (!getInt(v["batt_mv"], 0, 10000, &c->batt_low_mv)) return "batt_mv";
  if (!getInt(v["screen_s"], 0, 0xFFFF, &c->screen_s)) return "screen_s";
  if (!v["inputs"].is<JsonArrayConst>()) return "inputs";
  JsonArrayConst in = v["inputs"];
  size_t n_in = in.size();
  if (n_in != INPUT_COUNT && n_in != LEGACY_INPUT_COUNT && n_in != LEGACY_INPUT_COUNT_V4)
    return "inputs";
  size_t dst_i = 0;
  for (size_t src_i = 0; src_i < n_in; src_i++) {
    // В прежних версиях (14 входов) индексы 2 и 3 занимали GPIO15/GPIO16 (XTAL_32K на Heltec V4.3) —
    // при приёме старого конфига пропускаем их, сохраняя остальные 12 пинов на своих местах.
    if (n_in == LEGACY_INPUT_COUNT_V4 && (src_i == 2 || src_i == 3)) continue;
    if (!parseInput(in[src_i], (uint8_t)dst_i, &c->in[dst_i])) return "inputs";
    dst_i++;
  }
  // При передаче устаревшего списка из 7 входов остальные входы выключены со значениями по умолчанию.
  for (size_t i = dst_i; i < INPUT_COUNT; i++) {
    InputCfg& x = c->in[i];
    x.purpose = Purpose::Off;
    x.contact = Contact::NC;
    x.zone = (uint16_t)(i + 1);
    x.part = 1;
    x.debounce_ms = 300;
    x.report_restore = true;
    x.min_interval_s = 30;
    x.custom_code = 0;
  }
  if (!validObjectCfg(*c)) return "cfg";   // последний рубеж
  return nullptr;
}

// cfg в той же форме, что принимает set; false — в настройках значение вне списка имён.
bool writeCfg(const ObjectCfg& c, JsonObject o) {
  o["object"] = c.object;
  o["base_id"] = c.base_id;
  o["test_min"] = c.test_period_min;
  o["retries"] = c.fast_retries;
  o["batt_mv"] = c.batt_low_mv;
  o["screen_s"] = c.screen_s;
  JsonArray arr = o["inputs"].to<JsonArray>();
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    const InputCfg& x = c.in[i];
    if ((size_t)x.purpose >= kPurposeCount || (size_t)x.contact >= kContactCount) return false;
    JsonObject e = arr.add<JsonObject>();
    e["purpose"] = kPurpose[(size_t)x.purpose];
    e["contact"] = kContact[(size_t)x.contact];
    e["zone"] = x.zone;
    e["part"] = x.part;
    e["debounce_ms"] = x.debounce_ms;
    e["restore"] = x.report_restore;
    e["min_s"] = x.min_interval_s;
    e["code"] = x.custom_code;
  }
  return true;
}

void fail(JsonObject r, const char* err) {
  r.clear();
  r["ok"] = false;
  r["err"] = err;   // строка копируется в документ
}

void doInfo(bool is_base, const char* ver, CfgHandlers& h, JsonObject r) {
  r["fw"] = is_base ? "base" : "object";
  r["ver"] = ver;
  r["provisioned"] = h.provisioned();
  SecurityStatus sec = h.security();
  r["flash_enc"] = sec.flash_enc;
  r["kv_enc"] = sec.kv_enc;
  uint8_t pub[32];
  char hx[65];
  if (!is_base && h.devicePub(pub)) {
    hex32(pub, hx);
    r["dev_pub"] = hx;
  }
}

// Смена владельца очереди: номер объекта или сеть (ключ базового) другие. События очереди
// подняты от имени прежнего владельца и под новым не уходят: при непустой очереди set без
// "queue":"drop" отклоняется. Без прежних настроек очередь ничья и удаляется без вопроса.
// Прежний владелец — настройки работающего ядра (RAM); flash читается, только если ядро не
// работает: ядро ставит события в очередь от своих настроек, а не от записанных.
// Порядок: сначала удаление очереди, потом запись настроек — обрыв питания между ними
// оставляет прежние настройки с пустой очередью, но не новые с прежними событиями.
// После удаления очереди при смене владельца прибор перезапускается и при ошибке записи: какие
// бы настройки ни оказались во flash, они начинают с пустой очередью, а ядро со старыми
// настройками больше не ставит событий.
void doSet(JsonVariantConst req, CfgHandlers& h, JsonObject r) {
  NetCode net;
  ObjectCfg cfg;
  if (!getNet(req["net"], &net)) return fail(r, "bad_net");
  if (const char* field = parseCfg(req["cfg"], &cfg)) {
    char err[24] = "bad_cfg:";
    strncat(err, field, sizeof err - strlen(err) - 1);
    return fail(r, err);
  }
  bool drop = false;
  JsonVariantConst q = req["queue"];
  if (!q.isUnbound()) {
    const char* qs = getStr(q);
    if (qs == nullptr || strcmp(qs, "drop") != 0) return fail(r, "bad_cfg:queue");
    drop = true;
  }
  ObjectCfg old_cfg;
  NetCode old_net;
  bool owner_change = false;
  if (!h.runningObject(&old_cfg, &old_net) && !h.loadObject(&old_cfg, &old_net)) {
    drop = true;   // очередь без известного владельца
    owner_change = true;
  } else if (old_cfg.object != cfg.object ||
             memcmp(old_net.base_pub, net.base_pub, sizeof net.base_pub) != 0) {
    size_t queued = drop ? 0 : h.queuedEvents();
    if (queued > 0) {
      fail(r, "queue_not_empty");
      r["queued"] = (uint32_t)queued;
      return;
    }
    // Пустая очередь всё равно записывается пустой: подтверждённые события, чьё удаление не
    // записалось во flash (ackUpTo не откатывает RAM), не уйдут после перезапуска под новым
    // владельцем.
    drop = true;
    owner_change = true;
  }
  uint8_t pub[32];
  if (!h.ensureDeviceKey() || !h.devicePub(pub)) return fail(r, "store");
  if (drop && !h.dropQueue()) return fail(r, "store");
  if (!h.saveObject(cfg, net)) {
    if (owner_change) h.requestRestart();
    return fail(r, "store");
  }
  h.requestRestart();
  char hx[65];
  hex32(pub, hx);
  r["dev_pub"] = hx;
}

void doGet(CfgHandlers& h, JsonObject r) {
  ObjectCfg cfg;
  NetCode net;
  if (!h.loadObject(&cfg, &net)) return fail(r, "empty");
  char s[kNetCodeMaxStrLen + 1];
  if (formatNetCode(net, s, sizeof s) == 0) return fail(r, "store");
  r["net"] = s;
  if (!writeCfg(cfg, r["cfg"].to<JsonObject>())) return fail(r, "store");
}

void doProvision(JsonVariantConst req, CfgHandlers& h, JsonObject r) {
  if (h.provisioned()) return fail(r, "provisioned");
  uint8_t priv[32];
  const char* sec = getStr(req["secret"]);
  if (sec == nullptr || !parseSecret(sec, priv)) return fail(r, "bad_secret");
  const char* err = nullptr;
  NetCode net;
  uint8_t rr = 0, line = 0, base_id = 1;
  if (!getNet(req["net"], &net)) {
    err = "bad_net";
  } else {
    KeyPair kp;
    keypairFromPriv(priv, &kp);
    bool match = memcmp(kp.pub, net.base_pub, 32) == 0;
    crypto_wipe(&kp, sizeof kp);
    if (!match) err = "bad_net";   // код другой сети
    else if (!getInt(req["rr"], 0, 99, &rr)) err = "bad_cfg:rr";
    else if (!getInt(req["line"], 0, 9, &line)) err = "bad_cfg:line";
    else if (!req["base_id"].isUnbound() && !getInt(req["base_id"], 0, 255, &base_id))
      err = "bad_cfg:base_id";
    else {
      ProvisionResult pr = h.provisionBase(priv, net, rr, line, base_id);
      if (pr == ProvisionResult::NotEmpty) err = "not_empty";
      else if (pr != ProvisionResult::Ok) err = "store";
    }
  }
  crypto_wipe(priv, sizeof priv);
  if (err != nullptr) fail(r, err);
}

void dispatch(JsonVariantConst req, bool is_base, const char* ver, CfgHandlers& h, JsonObject r) {
  const char* cmd = req.is<JsonObjectConst>() ? getStr(req["cmd"]) : nullptr;
  if (cmd == nullptr) return fail(r, "bad_json");
  if (strcmp(cmd, "info") == 0) return doInfo(is_base, ver, h, r);
  if (is_base) {
    if (strcmp(cmd, "provision") == 0) return doProvision(req, h, r);
  } else {
    if (strcmp(cmd, "set") == 0) return doSet(req, h, r);
    if (strcmp(cmd, "get") == 0) return doGet(h, r);
    if (strcmp(cmd, "state") == 0) return h.fillState(r);
    if (strcmp(cmd, "erase") == 0) {
      if (!h.eraseAll()) fail(r, "store");
      return;
    }
  }
  fail(r, "unknown_cmd");
}

}  // namespace

size_t handleLine(const char* line, size_t n, bool is_base, const char* ver, CfgHandlers& h,
                  char* out, size_t cap) {
  if (out == nullptr || cap < 2) return 0;
  WipingAllocator alloc;
  JsonDocument resp(&alloc);
  JsonObject r = resp.to<JsonObject>();
  r["ok"] = true;
  if (n > kCfgMaxLine) {
    fail(r, "too_long");
  } else {
    JsonDocument req(&alloc);
    SpanReader reader(line, line == nullptr ? 0 : n);
    if (line == nullptr || deserializeJson(req, reader) != DeserializationError::Ok ||
        !reader.trailingOk())
      fail(r, "bad_json");
    else
      dispatch(req.as<JsonVariantConst>(), is_base, ver ? ver : "", h, r);
  }
  if (resp.overflowed()) return 0;   // нет памяти: ответ неполон
  size_t len = measureJson(resp);
  if (len + 1 > cap) return 0;
  return serializeJson(resp, out, cap);
}

}  // namespace sm
