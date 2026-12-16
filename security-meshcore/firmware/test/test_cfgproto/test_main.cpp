// USB-протокол настройки (JSON-строки).
#include <unity.h>

#include <string.h>
#include <string>

#include <ArduinoJson.h>

#include "cfgproto.h"
#include "netcode.h"
#include "noise_ik.h"

using namespace sm;

void setUp() {}
void tearDown() {}

// Заглушка прошивки: хранит настройки в памяти и считает вызовы.
struct StubHandlers : CfgHandlers {
  bool have_obj = false;
  ObjectCfg cfg;
  NetCode net;
  bool have_key = false;
  uint8_t pub[32];
  bool is_prov = false;
  uint8_t prov_priv[32];
  NetCode prov_net;
  uint8_t prov_rr = 0, prov_line = 0;
  bool fail_store = false;
  int loads = 0, saves = 0, pubs = 0, ensures = 0, states = 0, erases = 0, provs = 0, prov_checks = 0;

  bool loadObject(ObjectCfg* c, NetCode* n) override {
    loads++;
    if (!have_obj) return false;
    *c = cfg; *n = net;
    return true;
  }
  bool saveObject(const ObjectCfg& c, const NetCode& n) override {
    saves++;
    if (fail_store) return false;
    cfg = c; net = n; have_obj = true;
    return true;
  }
  bool devicePub(uint8_t p[32]) override {
    pubs++;
    if (!have_key) return false;
    memcpy(p, pub, 32);
    return true;
  }
  bool ensureDeviceKey() override {
    ensures++;
    if (fail_store) return false;
    if (!have_key) { for (int i = 0; i < 32; i++) pub[i] = (uint8_t)(0xA0 + i); have_key = true; }
    return true;
  }
  void fillState(JsonObject out) override {
    states++;
    out["batt_mv"] = 3900;
  }
  bool eraseAll() override { erases++; have_obj = false; have_key = false; return !fail_store; }
  bool provisioned() override { prov_checks++; return is_prov; }
  bool provisionBase(const uint8_t priv[32], const NetCode& n, uint8_t rr, uint8_t line) override {
    provs++;
    if (fail_store) return false;
    memcpy(prov_priv, priv, 32); prov_net = n; prov_rr = rr; prov_line = line; is_prov = true;
    return true;
  }
  int calls() const { return loads + saves + pubs + ensures + states + erases + provs + prov_checks; }
};

static char out[4096];

static std::string call(StubHandlers& h, const std::string& req, bool base = false) {
  memset(out, 0x55, sizeof out);
  size_t n = handleLine(req.data(), req.size(), base, "1.2.3", h, out, sizeof out);
  TEST_ASSERT_TRUE(n > 0);
  TEST_ASSERT_EQUAL(n, strlen(out));
  return std::string(out, n);
}

static JsonDocument reply(StubHandlers& h, const std::string& req, bool base = false) {
  std::string s = call(h, req, base);
  JsonDocument d;
  TEST_ASSERT_TRUE(deserializeJson(d, s) == DeserializationError::Ok);
  TEST_ASSERT_TRUE(d["ok"].is<bool>());
  return d;
}

static void assertErr(StubHandlers& h, const std::string& req, const char* err, bool base = false) {
  JsonDocument d = reply(h, req, base);
  TEST_ASSERT_FALSE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL_STRING(err, d["err"].as<const char*>());
}

// Секрет сети и подходящий к нему код сети.
static const uint8_t kPriv[32] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                  17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

static std::string secretStr() {
  char s[96];
  TEST_ASSERT_TRUE(formatSecret(kPriv, s, sizeof s) > 0);
  return s;
}

static NetCode netFor(const uint8_t priv[32]) {
  KeyPair kp;
  keypairFromPriv(priv, &kp);
  NetCode c;
  memcpy(c.base_pub, kp.pub, 32);
  c.freq_khz = 868950; c.bw_hz100 = 1250; c.sf = 9; c.cr = 5; c.tx_dbm = 14;
  return c;
}

static std::string netStr(const NetCode& c) {
  char s[96];
  TEST_ASSERT_TRUE(formatNetCode(c, s, sizeof s) > 0);
  return s;
}

static std::string netStr() { return netStr(netFor(kPriv)); }

// cfg по умолчанию из §6 с подстановками: "<obj>", "<in4>" — 4-й вход.
static std::string cfgJson(const std::string& object = "1234", const std::string& in4 = "") {
  std::string s = "{\"object\":" + object +
                  ",\"test_min\":30,\"retries\":4,\"batt_mv\":3500,\"screen_s\":60,\"inputs\":[";
  for (int i = 0; i < 7; i++) {
    if (i) s += ",";
    if (i == 4 && !in4.empty()) { s += in4; continue; }
    s += "{\"purpose\":\"off\",\"contact\":\"nc\",\"zone\":" + std::to_string(i + 1) +
         ",\"part\":1,\"debounce_ms\":300,\"restore\":true,\"min_s\":30}";
  }
  return s + "]}";
}

static std::string setReq(const std::string& cfg, const std::string& net) {
  return "{\"cmd\":\"set\",\"net\":\"" + net + "\",\"cfg\":" + cfg + "}";
}

void test_info_object_and_base() {
  StubHandlers h;
  JsonDocument d = reply(h, "{\"cmd\":\"info\"}");
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL_STRING("object", d["fw"].as<const char*>());
  TEST_ASSERT_EQUAL_STRING("1.2.3", d["ver"].as<const char*>());
  TEST_ASSERT_FALSE(d["provisioned"].as<bool>());
  TEST_ASSERT_FALSE(d["dev_pub"].is<const char*>());   // ключа ещё нет

  h.ensureDeviceKey();
  d = reply(h, "{\"cmd\":\"info\"}");
  TEST_ASSERT_EQUAL_STRING("a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebf",
                           d["dev_pub"].as<const char*>());

  StubHandlers b;
  b.is_prov = true;
  d = reply(b, "{\"cmd\":\"info\"}", true);
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL_STRING("base", d["fw"].as<const char*>());
  TEST_ASSERT_TRUE(d["provisioned"].as<bool>());
  TEST_ASSERT_FALSE(d["dev_pub"].is<const char*>());
  TEST_ASSERT_EQUAL(0, b.pubs);
}

void test_set_then_get_roundtrip() {
  StubHandlers h;
  std::string in4 =
      "{\"purpose\":\"custom\",\"contact\":\"no\",\"zone\":999,\"part\":99,\"debounce_ms\":5000,"
      "\"restore\":false,\"min_s\":3600,\"code\":777}";
  std::string cfg = cfgJson("9999", in4);
  JsonDocument d = reply(h, setReq(cfg, netStr()));
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL(64, strlen(d["dev_pub"].as<const char*>()));
  TEST_ASSERT_EQUAL(1, h.ensures);
  TEST_ASSERT_EQUAL(1, h.saves);
  TEST_ASSERT_EQUAL_UINT16(9999, h.cfg.object);
  TEST_ASSERT_EQUAL_UINT16(30, h.cfg.test_period_min);
  TEST_ASSERT_EQUAL_UINT8(4, h.cfg.fast_retries);
  TEST_ASSERT_EQUAL_UINT16(3500, h.cfg.batt_low_mv);
  TEST_ASSERT_EQUAL_UINT16(60, h.cfg.screen_s);
  TEST_ASSERT_TRUE(h.cfg.in[0].purpose == Purpose::Off);
  TEST_ASSERT_TRUE(h.cfg.in[0].contact == Contact::NC);
  TEST_ASSERT_EQUAL_UINT16(1, h.cfg.in[0].zone);
  TEST_ASSERT_EQUAL_UINT8(1, h.cfg.in[0].part);
  TEST_ASSERT_EQUAL_UINT16(300, h.cfg.in[0].debounce_ms);
  TEST_ASSERT_TRUE(h.cfg.in[0].report_restore);
  TEST_ASSERT_EQUAL_UINT16(30, h.cfg.in[0].min_interval_s);
  TEST_ASSERT_EQUAL_UINT16(0, h.cfg.in[0].custom_code);
  TEST_ASSERT_TRUE(h.cfg.in[4].purpose == Purpose::Custom);
  TEST_ASSERT_TRUE(h.cfg.in[4].contact == Contact::NO);
  TEST_ASSERT_EQUAL_UINT16(999, h.cfg.in[4].zone);
  TEST_ASSERT_EQUAL_UINT8(99, h.cfg.in[4].part);
  TEST_ASSERT_EQUAL_UINT16(5000, h.cfg.in[4].debounce_ms);
  TEST_ASSERT_FALSE(h.cfg.in[4].report_restore);
  TEST_ASSERT_EQUAL_UINT16(3600, h.cfg.in[4].min_interval_s);
  TEST_ASSERT_EQUAL_UINT16(777, h.cfg.in[4].custom_code);
  NetCode want = netFor(kPriv);
  TEST_ASSERT_EQUAL_MEMORY(want.base_pub, h.net.base_pub, 32);
  TEST_ASSERT_EQUAL_UINT32(868950, h.net.freq_khz);

  // Ответ get подаётся обратно в set без изменений.
  d = reply(h, "{\"cmd\":\"get\"}");
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL_STRING(netStr().c_str(), d["net"].as<const char*>());
  JsonDocument want_cfg;
  deserializeJson(want_cfg, cfgJson("9999", in4));
  for (int i = 0; i < 7; i++)
    if (!want_cfg["inputs"][i]["code"].is<int>()) want_cfg["inputs"][i]["code"] = 0;
  TEST_ASSERT_TRUE(want_cfg == d["cfg"]);

  ObjectCfg saved = h.cfg;
  std::string again;
  serializeJson(d["cfg"], again);
  d = reply(h, setReq(again, d["net"].as<const char*>()));
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL_MEMORY(&saved, &h.cfg, sizeof saved);
}

// Два arm_key в одном разделе: каждый вход сам по себе верен, отказ даёт общая проверка
// (validObjectCfg) — bad_cfg:cfg. В разных разделах настройки принимаются.
void test_set_rejects_two_arm_keys_in_one_part() {
  StubHandlers h;
  auto keys = [](int part2) {
    std::string s = cfgJson();
    const std::string from = "{\"purpose\":\"off\",\"contact\":\"nc\",\"zone\":";
    size_t a = s.find(from);
    s.replace(a, from.size(), "{\"purpose\":\"arm_key\",\"contact\":\"nc\",\"zone\":");
    size_t b = s.find(from);
    s.replace(b, from.size(), "{\"purpose\":\"arm_key\",\"contact\":\"nc\",\"zone\":");
    size_t p = s.find("\"part\":1", b);
    s.replace(p, 8, "\"part\":" + std::to_string(part2));
    return setReq(s, netStr());
  };
  assertErr(h, keys(1), "bad_cfg:cfg");
  TEST_ASSERT_EQUAL(0, h.saves);
  TEST_ASSERT_EQUAL(0, h.ensures);
  JsonDocument d = reply(h, keys(2));
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL(1, h.saves);
}

void test_get_without_config() {
  StubHandlers h;
  assertErr(h, "{\"cmd\":\"get\"}", "empty");
}

void test_set_rejects_object_0_and_10000() {
  StubHandlers h;
  assertErr(h, setReq(cfgJson("0"), netStr()), "bad_cfg:object");
  assertErr(h, setReq(cfgJson("10000"), netStr()), "bad_cfg:object");
  assertErr(h, setReq(cfgJson("\"12\""), netStr()), "bad_cfg:object");
  assertErr(h, setReq(cfgJson("12.5"), netStr()), "bad_cfg:object");
  TEST_ASSERT_EQUAL(0, h.saves);
  TEST_ASSERT_EQUAL(0, h.ensures);
}

void test_set_rejects_bad_fields() {
  StubHandlers h;
  std::string c = cfgJson();
  auto swap = [&](const char* from, const char* to) {
    std::string s = c;
    s.replace(s.find(from), strlen(from), to);
    return setReq(s, netStr());
  };
  assertErr(h, swap("\"test_min\":30", "\"test_min\":0"), "bad_cfg:test_min");
  assertErr(h, swap("\"test_min\":30", "\"test_min\":1441"), "bad_cfg:test_min");
  assertErr(h, swap("\"retries\":4", "\"retries\":9"), "bad_cfg:retries");
  assertErr(h, swap("\"batt_mv\":3500", "\"batt_mv\":10001"), "bad_cfg:batt_mv");
  assertErr(h, swap("\"screen_s\":60", "\"screen_s\":65536"), "bad_cfg:screen_s");
  assertErr(h, swap("\"screen_s\":60,", ""), "bad_cfg:screen_s");
  assertErr(h, swap("\"debounce_ms\":300", "\"debounce_ms\":-1"), "bad_cfg:inputs");
  assertErr(h, swap("\"restore\":true", "\"restore\":1"), "bad_cfg:inputs");
  assertErr(h, swap("\"purpose\":\"off\"", "\"purpose\":\"smoke\""), "bad_cfg:inputs");
  assertErr(h, swap(",{\"purpose\":\"off\",\"contact\":\"nc\",\"zone\":7,\"part\":1,"
                    "\"debounce_ms\":300,\"restore\":true,\"min_s\":30}", ""),
            "bad_cfg:inputs");   // 6 входов
  // custom без code
  assertErr(h, setReq(cfgJson("1", "{\"purpose\":\"custom\",\"contact\":\"nc\",\"zone\":5,\"part\":1,"
                                   "\"debounce_ms\":300,\"restore\":true,\"min_s\":30}"), netStr()),
            "bad_cfg:inputs");
  assertErr(h, "{\"cmd\":\"set\",\"net\":\"" + netStr() + "\"}", "bad_cfg:cfg");
  TEST_ASSERT_EQUAL(0, h.saves);
  TEST_ASSERT_EQUAL(0, h.ensures);
}

void test_set_rejects_bad_netcode() {
  StubHandlers h;
  std::string n = netStr();
  n[20] = (n[20] == 'A') ? 'B' : 'A';
  assertErr(h, setReq(cfgJson(), n), "bad_net");
  assertErr(h, "{\"cmd\":\"set\",\"cfg\":" + cfgJson() + "}", "bad_net");
  TEST_ASSERT_EQUAL(0, h.saves);
}

void test_set_rejects_eol_on_input_5() {
  StubHandlers h;
  std::string in4 = "{\"purpose\":\"burglary\",\"contact\":\"eol\",\"zone\":5,\"part\":1,"
                    "\"debounce_ms\":300,\"restore\":true,\"min_s\":30}";
  assertErr(h, setReq(cfgJson("1234", in4), netStr()), "bad_cfg:inputs");
  TEST_ASSERT_EQUAL(0, h.saves);
}

void test_set_store_failure() {
  StubHandlers h;
  h.fail_store = true;
  assertErr(h, setReq(cfgJson(), netStr()), "store");
  TEST_ASSERT_EQUAL(0, h.saves);
}

void test_bad_json() {
  StubHandlers h;
  assertErr(h, "{\"cmd\":", "bad_json");
  assertErr(h, "[1,2]", "bad_json");
  assertErr(h, "{\"cmd\":5}", "bad_json");
  assertErr(h, "{}", "bad_json");
  assertErr(h, "", "bad_json");
  TEST_ASSERT_EQUAL(0, h.calls());
}

void test_line_too_long() {
  StubHandlers h;
  std::string s = "{\"cmd\":\"info\",\"pad\":\"";
  s += std::string(2049 - s.size() - 2, 'x');
  s += "\"}";
  TEST_ASSERT_EQUAL(2049, s.size());
  assertErr(h, s, "too_long");
  TEST_ASSERT_EQUAL(0, h.calls());
  s.erase(s.size() - 3, 1);   // 2048 байт — обычный запрос
  JsonDocument d = reply(h, s);
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
}

void test_unknown_cmd() {
  StubHandlers h;
  assertErr(h, "{\"cmd\":\"reboot\"}", "unknown_cmd");
  for (const char* c : {"set", "get", "state", "erase"})
    assertErr(h, std::string("{\"cmd\":\"") + c + "\"}", "unknown_cmd", true);
  TEST_ASSERT_EQUAL(0, h.calls());
}

void test_state_and_erase() {
  StubHandlers h;
  JsonDocument d = reply(h, "{\"cmd\":\"state\"}");
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL(3900, d["batt_mv"].as<int>());
  d = reply(h, "{\"cmd\":\"erase\"}");
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL(1, h.erases);
  h.fail_store = true;
  assertErr(h, "{\"cmd\":\"erase\"}", "store");
}

static std::string provReq(const std::string& secret, const std::string& net, const char* rr = "1",
                           const char* line = "1") {
  return "{\"cmd\":\"provision\",\"secret\":\"" + secret + "\",\"net\":\"" + net + "\",\"rr\":" + rr +
         ",\"line\":" + line + "}";
}

void test_provision_only_once() {
  StubHandlers h;
  JsonDocument d = reply(h, provReq(secretStr(), netStr(), "12", "3"), true);
  TEST_ASSERT_TRUE(d["ok"].as<bool>());
  TEST_ASSERT_EQUAL(1, h.provs);
  TEST_ASSERT_EQUAL_MEMORY(kPriv, h.prov_priv, 32);
  TEST_ASSERT_EQUAL_UINT8(12, h.prov_rr);
  TEST_ASSERT_EQUAL_UINT8(3, h.prov_line);
  TEST_ASSERT_EQUAL_UINT32(868950, h.prov_net.freq_khz);
  assertErr(h, provReq(secretStr(), netStr()), "provisioned", true);
  TEST_ASSERT_EQUAL(1, h.provs);
}

void test_provision_checks() {
  StubHandlers h;
  std::string s = secretStr();
  std::string bad = s;
  bad[10] = (bad[10] == 'A') ? 'B' : 'A';
  assertErr(h, provReq(bad, netStr()), "bad_secret", true);
  assertErr(h, provReq(s, "SMN1-AAAA"), "bad_net", true);
  uint8_t other[32];
  memset(other, 7, 32);
  assertErr(h, provReq(s, netStr(netFor(other))), "bad_net", true);   // код другой сети
  assertErr(h, provReq(s, netStr(), "100"), "bad_cfg:rr", true);
  assertErr(h, provReq(s, netStr(), "1", "10"), "bad_cfg:line", true);
  assertErr(h, provReq(s, netStr(), "1", "-1"), "bad_cfg:line", true);
  h.fail_store = true;
  assertErr(h, provReq(s, netStr()), "store", true);
  TEST_ASSERT_FALSE(h.is_prov);
}

void test_provision_rejected_on_object_fw() {
  StubHandlers h;
  assertErr(h, provReq(secretStr(), netStr()), "unknown_cmd");
  TEST_ASSERT_EQUAL(0, h.provs);
}

void test_secret_never_echoed() {
  StubHandlers h;
  std::string s = secretStr();
  std::string body = s.substr(5, 20);   // часть base32 тела секрета
  std::string r = call(h, provReq(s, netStr()), true);
  TEST_ASSERT_TRUE(r.find(body) == std::string::npos);
  r = call(h, "{\"cmd\":\"info\"}", true);
  TEST_ASSERT_TRUE(r.find(body) == std::string::npos);
  r = call(h, provReq(s, netStr()), true);   // уже настроен
  TEST_ASSERT_TRUE(r.find(body) == std::string::npos);
}

void test_small_out_buffer() {
  StubHandlers h;
  char buf[16];
  memset(buf, 0x55, sizeof buf);
  const char* req = "{\"cmd\":\"info\"}";
  TEST_ASSERT_EQUAL(0, handleLine(req, strlen(req), false, "1.2.3", h, buf, 8));
  for (size_t i = 0; i < sizeof buf; i++) TEST_ASSERT_EQUAL_HEX8(0x55, (uint8_t)buf[i]);
  TEST_ASSERT_EQUAL(0, handleLine(req, strlen(req), false, "1.2.3", h, nullptr, 0));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_info_object_and_base);
  RUN_TEST(test_set_then_get_roundtrip);
  RUN_TEST(test_get_without_config);
  RUN_TEST(test_set_rejects_two_arm_keys_in_one_part);
  RUN_TEST(test_set_rejects_object_0_and_10000);
  RUN_TEST(test_set_rejects_bad_fields);
  RUN_TEST(test_set_rejects_bad_netcode);
  RUN_TEST(test_set_rejects_eol_on_input_5);
  RUN_TEST(test_set_store_failure);
  RUN_TEST(test_bad_json);
  RUN_TEST(test_line_too_long);
  RUN_TEST(test_unknown_cmd);
  RUN_TEST(test_state_and_erase);
  RUN_TEST(test_provision_only_once);
  RUN_TEST(test_provision_checks);
  RUN_TEST(test_provision_rejected_on_object_fw);
  RUN_TEST(test_secret_never_echoed);
  RUN_TEST(test_small_out_buffer);
  return UNITY_END();
}
