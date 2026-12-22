// Сквозная модель «прибор — эфир — базовый — ЦО»: доставка при потерях, повторах,
// перестановках, перезапусках и чужих кадрах. Ожидаемое берётся из того, что приборы
// реально поставили в очередь; каждый тест — на трёх затравках.
#include <unity.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <set>
#include <string>
#include <vector>

#include <ArduinoJson.h>

#include "../support/fakes.h"
#include "../support/sim.h"
#include "cfgproto.h"
#include "events.h"
#include "frames.h"
#include "netcode.h"
#include "object_core.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static const uint64_t kSeeds[3] = {11, 2026, 777};
static char g_ctx[512];   // затравка и подробности для сообщений об ошибке

#define CHECK(cond) TEST_ASSERT_TRUE_MESSAGE((cond), g_ctx)
#define CHECK_EQ(exp, act) TEST_ASSERT_EQUAL_MESSAGE((exp), (act), g_ctx)

static constexpr uint32_t kMin = 60000;

// Семь тревожных входов (Panic, NC), зоны 1–7, восстановления не передаются.
static ObjectCfg cfgFor(uint16_t object) {
  ObjectCfg c{};
  c.object = object;
  c.test_period_min = 15;
  c.fast_retries = 4;
  c.batt_low_mv = 0;
  c.screen_s = 0;
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    InputCfg& in = c.in[i];
    in.purpose = Purpose::Panic;
    in.contact = Contact::NC;
    in.zone = (uint16_t)(i + 1);
    in.part = 1;
    in.debounce_ms = 100;
    in.report_restore = false;
    in.min_interval_s = 0;
    in.custom_code = 0;
  }
  return c;
}

// План тревог: момент, прибор, вход. Импульс тревоги длится 1 с.
struct Alarm {
  uint32_t at;
  size_t dev;
  uint8_t idx;
};

struct Stimulus {
  std::vector<Alarm> plan;
  size_t next = 0;
  std::vector<Alarm> releases;
  size_t applied = 0;
  // Зоны поданных тревог по объектам; вход idx — зона idx + 1 (cfgFor), не из cfg прибора.
  std::map<uint16_t, std::multiset<uint16_t>> zones;

  // count тревог в [from, to): по одной в равных интервалах со случайным сдвигом.
  void add(FakeRng& rng, size_t count, size_t ndev, uint32_t from, uint32_t to) {
    uint32_t slot = (to - from) / (uint32_t)count;
    for (size_t k = 0; k < count; k++) {
      uint32_t off = (uint32_t)(rng.next() % (slot - 3000)) / 100 * 100;
      Alarm a;
      a.at = from + slot * (uint32_t)k + off;
      a.dev = (size_t)(rng.next() % ndev);
      a.idx = (uint8_t)(rng.next() % INPUT_COUNT);
      plan.push_back(a);
    }
  }

  void apply(World& w) {
    while (next < plan.size() && (int32_t)(w.now - plan[next].at) >= 0) {
      Alarm a = plan[next++];
      SimDevice& d = *w.devs[a.dev];
      // Входы без восстановлений: тревога зоны, прежняя тревога которой ещё в очереди прибора,
      // по правилу очереди не ставится (повтор недоставленного состояния). Стимул берёт
      // следующий вход, у зоны которого недоставленной тревоги нет; за время дребезга это не
      // меняется — тревогу этой зоны ставит только этот вход.
      for (uint8_t k = 0; k < INPUT_COUNT && d.queuedEvent(120, (uint16_t)(a.idx + 1)); k++)
        a.idx = (uint8_t)((a.idx + 1) % INPUT_COUNT);
      d.mv[a.idx] = World::alarmMv(d.cfg.in[a.idx]);
      zones[d.cfg.object].insert((uint16_t)(a.idx + 1));
      a.at = w.now + 1000;
      releases.push_back(a);
      applied++;
    }
    for (size_t i = 0; i < releases.size();) {
      if ((int32_t)(w.now - releases[i].at) >= 0) {
        SimDevice& d = *w.devs[releases[i].dev];
        d.mv[releases[i].idx] = World::normalMv(d.cfg.in[releases[i].idx]);
        releases.erase(releases.begin() + (long)i);
      } else {
        i++;
      }
    }
  }
};

static std::string lineFor(const World& w, uint16_t object, const Event& e) {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL_MESSAGE(SG_LINE_LEN, formatCid(w.bcfg.rr, w.bcfg.line, object, e, b), g_ctx);
  return std::string((const char*)b, SG_LINE_LEN);
}

static uint16_t lineObject(const std::string& s) { return (uint16_t)atoi(s.substr(7, 4).c_str()); }

static uint16_t lineCode(const std::string& s) { return (uint16_t)atoi(s.substr(12, 3).c_str()); }
static uint16_t lineZone(const std::string& s) { return (uint16_t)atoi(s.substr(17, 3).c_str()); }

static std::string shown(const std::string& s) { return s.substr(0, s.size() - 1); }  // без 0x14

static size_t countCode(const SimDevice& d, uint16_t code) {
  size_t k = 0;
  for (const Event& e : d.emitted)
    if (e.code == code) k++;
  return k;
}

// Ожидаемые строки по объектам: события приборов в порядке появления приборов.
static std::map<uint16_t, std::vector<std::string>> expectedLines(const World& w) {
  std::map<uint16_t, std::vector<std::string>> m;
  for (const auto& d : w.devs)
    for (const Event& e : d->emitted) m[d->cfg.object].push_back(lineFor(w, d->cfg.object, e));
  return m;
}

// Строки ЦО по объектам совпадают с ожидаемыми один в один (ни повторов, ни пропусков,
// порядок по каждому объекту сохранён).
static void checkCentre(const World& w, const std::map<uint16_t, std::vector<std::string>>& exp) {
  std::map<uint16_t, std::vector<std::string>> got;
  for (const std::string& s : w.host.events()) got[lineObject(s)].push_back(s);
  for (const auto& kv : got) CHECK(exp.count(kv.first) == 1);
  size_t base_len = strlen(g_ctx);
  for (const auto& kv : exp) {
    const std::vector<std::string>& e = kv.second;
    const std::vector<std::string>& g = got[kv.first];
    size_t n = e.size() < g.size() ? e.size() : g.size();
    size_t i = 0;
    while (i < n && e[i] == g[i]) i++;
    if (i < n || e.size() != g.size()) {
      snprintf(g_ctx + base_len, sizeof(g_ctx) - base_len,
               " object=%u expected=%u got=%u first diff at %u: exp '%s' got '%s'",
               (unsigned)kv.first, (unsigned)e.size(), (unsigned)g.size(), (unsigned)i,
               i < e.size() ? shown(e[i]).c_str() : "-", i < g.size() ? shown(g[i]).c_str() : "-");
      TEST_FAIL_MESSAGE(g_ctx);
    }
  }
}

// Учёт приборов: журнал полон, E305 — по одному на запуск, E602 — по периоду теста.
static void checkDevices(const World& w) {
  for (const auto& d : w.devs) {
    CHECK_EQ(0, (int)d->gaps);
    CHECK_EQ(d->begins, (int)countCode(*d, 305));
    CHECK_EQ((int)d->expectedTests(w.now), (int)countCode(*d, 602));
  }
}

// Тревоги (E120) у ЦО по объектам совпадают с поданными стимулами как мультимножества зон.
static void checkAlarmZones(const World& w, const std::vector<const Stimulus*>& sts) {
  std::map<uint16_t, std::multiset<uint16_t>> exp, got;
  for (const Stimulus* st : sts)
    for (const auto& kv : st->zones) exp[kv.first].insert(kv.second.begin(), kv.second.end());
  for (const std::string& s : w.host.events())
    if (s[11] == 'E' && lineCode(s) == 120) got[lineObject(s)].insert(lineZone(s));
  if (exp != got) {
    size_t base_len = strlen(g_ctx);
    std::string d;
    for (const auto& kv : exp) {
      d += " exp " + std::to_string(kv.first) + ":";
      for (uint16_t z : kv.second) d += std::to_string(z) + ",";
    }
    for (const auto& kv : got) {
      d += " got " + std::to_string(kv.first) + ":";
      for (uint16_t z : kv.second) d += std::to_string(z) + ",";
    }
    snprintf(g_ctx + base_len, sizeof(g_ctx) - base_len, " alarm zones differ:%s", d.c_str());
    TEST_FAIL_MESSAGE(g_ctx);
  }
}

static size_t alarmsEmitted(const World& w) {
  size_t k = 0;
  for (const auto& d : w.devs) k += countCode(*d, 120);
  return k;
}

static void setCtx(const char* name, uint64_t seed) {
  snprintf(g_ctx, sizeof(g_ctx), "%s seed=%llu", name, (unsigned long long)seed);
}

// Два прибора, 20 тревог за час, затем ожидание тишины; доставка ровно один раз.
static void runHour(World& w, Stimulus& st, uint64_t seed) {
  FakeRng prng(seed * 31 + 5);
  st.add(prng, 20, 2, 1 * kMin, 60 * kMin);
  w.on_step = [&]() { st.apply(w); };
  w.run(60 * kMin);
  CHECK(w.settle(30 * kMin));
  CHECK_EQ(20, (int)st.applied);
  CHECK_EQ(20, (int)alarmsEmitted(w));
}

static void test_exactly_once_with_30pct_loss_both_ways() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.3;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    runHour(w, st, seed);
    CHECK(w.up.n_lost > 0 && w.down.n_lost > 0);
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

static void test_duplicated_and_reordered_frames() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.dup = w.down.dup = 0.3;
    w.up.delay = w.down.delay = 0.3;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    runHour(w, st, seed);
    w.run(30000);   // запоздалые копии (до 20 с) успевают дойти до проверки
    CHECK(w.up.n_dup > 0 && w.down.n_dup > 0);
    CHECK(w.up.n_delayed > 0 && w.down.n_delayed > 0);
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// Базовый перезапускается сразу после того, как onFrame сохранил событие и вернулся;
// ACK этого кадра пропадает, следующего tick старый экземпляр не получает. Очередь в ЦО
// до кадра пуста — окно «строка записана, 0x06 ещё нет» исключено.
static void test_base_restart_between_store_and_ack() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.1;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    bool fired = false;
    w.after_base_frame = [&](size_t qb, size_t mark) {
      if (fired || w.now < 10 * kMin || qb != 0 || w.base->queued() == 0) return;
      fired = true;
      w.down.q.resize(mark);   // ACK (и его повтор, если был) не уходит
      w.restartBase();
    };
    Stimulus st;
    runHour(w, st, seed);
    CHECK(fired);
    CHECK_EQ(1, w.base_restarts);
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// Прибор отправил тревогу, базовый её сохранил, ACK не дошёл — прибор перезапускается.
static void test_object_restart_mid_delivery() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 10, 2, 15 * kMin, 55 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(10 * kMin);
    CHECK(w.quiet());

    SimDevice& d = *w.devs[0];
    w.down.loss = 1.0;
    size_t before = w.base->queued() + w.host.events().size();
    d.mv[0] = World::alarmMv(d.cfg.in[0]);
    st.zones[d.cfg.object].insert(1);
    w.run(1000);
    d.mv[0] = World::normalMv(d.cfg.in[0]);
    w.run(1000);
    CHECK(d.core->status().queued > 0);                              // не подтверждено
    CHECK(w.base->queued() + w.host.events().size() > before);       // но сохранено базовым
    w.restartDevice(0);
    w.down.loss = 0;

    w.run(50 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK_EQ(2, d.begins);
    CHECK_EQ(11, (int)alarmsEmitted(w));
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

static void test_host_offline_two_hours() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.1;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 20, 2, 1 * kMin, 150 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(10 * kMin);
    w.host.setOnline(false);
    uint32_t off_at = w.now;
    size_t lines = w.host.lines.size();
    w.run(120 * kMin);
    CHECK_EQ(lines, w.host.lines.size());   // ЦО молчал и ничего не получил
    CHECK(w.base->queued() > 20);           // базовый копил
    for (const auto& d : w.devs) CHECK(d->core->status().last_ack_ms > off_at);  // и подтверждал
    w.host.setOnline(true);
    w.run(30 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK_EQ(20, (int)alarmsEmitted(w));
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// Запасной базовый (пустое хранилище, тот же ключ) ставится, когда всё доставлено:
// приборы без перенастройки продолжают, E531 нет.
static void test_spare_base_takes_over() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.1;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 10, 2, 1 * kMin, 25 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(25 * kMin);
    CHECK(w.settle(30 * kMin));
    w.replaceBaseWithSpare();
    st.add(prng, 10, 2, w.now + 1 * kMin, w.now + 30 * kMin);
    w.run(31 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK_EQ(20, (int)alarmsEmitted(w));
    for (const std::string& s : w.host.events()) CHECK(lineCode(s) != 531);
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// Прибор заменён другим (новый ключ, тот же номер объекта): перед его событиями — одно E531.
static void test_replacement_device_emits_531() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.1;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 5, 1, 1 * kMin, 20 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(20 * kMin);
    CHECK(w.settle(30 * kMin));
    w.removeDevice(0);
    w.addDevice(cfgFor(1001), seed * 100 + 9);
    // Тревоги — только на новом приборе (индекс 1).
    FakeRng prng2(seed * 31 + 6);
    Stimulus st2;
    st2.add(prng2, 5, 1, w.now + 1 * kMin, w.now + 20 * kMin);
    for (Alarm& a : st2.plan) a.dev = 1;
    w.on_step = [&]() { st2.apply(w); };
    w.run(21 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK_EQ(10, (int)alarmsEmitted(w));

    std::map<uint16_t, std::vector<std::string>> exp;
    std::vector<std::string>& v = exp[1001];
    for (const Event& e : w.devs[0]->emitted) v.push_back(lineFor(w, 1001, e));
    Event e531;
    e531.evno = 0;
    e531.qual = QUAL_EVENT;
    e531.code = 531;
    e531.part = 0;
    e531.zone = 0;
    v.push_back(lineFor(w, 1001, e531));
    for (const Event& e : w.devs[1]->emitted) v.push_back(lineFor(w, 1001, e));
    checkDevices(w);
    checkCentre(w, exp);
    checkAlarmZones(w, {&st, &st2});
  }
}

static void test_wrong_base_key_gets_nothing() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    FakeRng other(seed * 31 + 99);
    KeyPair wrong = keysFromRng(other);
    SimDevice& d = w.addDevice(cfgFor(1001), seed * 100 + 1, wrong.pub);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 5, 1, 1 * kMin, 30 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(31 * kMin);
    CHECK(w.up.n_sent > 0);
    CHECK_EQ(0, (int)w.host.events().size());
    CHECK_EQ(0, (int)w.base->queued());
    ObjectStatus s = d.core->status();
    CHECK(!s.link_ready);
    CHECK(!s.ever_acked);
    CHECK_EQ(5, (int)alarmsEmitted(w));
    // Все поставленные события остались в очереди. Тест E602 поставлен один: следующие повторяют
    // недоставленный и не ставятся (checkDevices с E602 по периоду здесь неприменим).
    size_t tests = 0;
    for (const Event& e : d.emitted) tests += e.code == 602;
    CHECK(w.now - d.begun_at >= 2 * 15 * kMin);   // периодов теста прошло не меньше двух
    CHECK_EQ(1, (int)tests);
    CHECK_EQ((int)d.emitted.size(), (int)s.queued);
    CHECK_EQ(0, (int)d.gaps);
    CHECK_EQ(d.begins, (int)countCode(d, 305));
  }
}

// Все кадры приборов первого часа повторно поданы перезапущенному базовому.
static void test_recorded_traffic_replayed_after_base_restart() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.1;
    w.up.record = true;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    runHour(w, st, seed);
    w.up.record = false;
    CHECK(w.up.offered.size() > 20);
    w.restartBase();
    size_t lines = w.host.events().size();
    size_t nosess = w.down.n_type[kNoSess];
    for (const std::vector<uint8_t>& f : w.up.offered) w.up.inject(f);
    w.step();
    CHECK(w.down.n_type[kNoSess] > nosess);              // старые DATA: сеанса нет
    CHECK_EQ(0, (int)w.base->queued());                  // повтор ничего не сохранил
    CHECK_EQ((int)lines, (int)w.host.events().size());   // и ничего не выдал
    w.run(5 * kMin);
    CHECK(w.settle(30 * kMin));
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// 5 000 случайных кадров (длина 0…165) в обе стороны за час, поверх условий первого теста.
static void test_random_frames_injected() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.up.loss = w.down.loss = 0.3;
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    w.addDevice(cfgFor(1002), seed * 100 + 2);
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 20, 2, 1 * kMin, 60 * kMin);
    FakeRng junk(seed ^ 0x5EED5EEDull);
    const uint32_t steps = 60 * kMin / World::kStepMs;
    const uint32_t total = 5000;
    uint32_t step_no = 0, injected = 0, up_data = 0, up_hs1 = 0;
    static const uint8_t kTypes[5] = {kHs1, kHs2, kData, kAck, kNoSess};
    w.on_step = [&]() {
      st.apply(w);
      step_no++;
      // Равномерно: к шагу k подано total·k/steps кадров.
      while (injected < total && (uint64_t)injected * steps < (uint64_t)total * step_no) {
        // Половина — кадры, проходящие parseFrame: известный тип, точная длина тела,
        // случайное тело. Остальные — произвольной длины 0…165.
        bool shaped = junk.next() & 1;
        uint8_t type = kTypes[junk.next() % 5];
        size_t n = (size_t)(junk.next() % (kMaxFrame + 1));
        if (shaped) {
          size_t body = type == kHs1 ? kHs1Body
                        : type == kHs2 ? kHs2Body
                        : type == kAck ? kAckBody
                        : type == kNoSess ? kNoSessBody
                        : kDataBodyMin + (size_t)(junk.next() % (kDataBodyMax - kDataBodyMin + 1));
          n = kHdrLen + body;
        }
        std::vector<uint8_t> f(n);
        if (n > 0) junk.fill(f.data(), n);
        if (shaped) {
          f[0] = type;
          f[1] = (uint8_t)(n - kHdrLen);
          // Половине DATA-мусора ставим base_id этого базового (чтобы точно проверить NOSESS),
          // остальным — чужой base_id (должны молча игнорироваться без NOSESS).
          if (type == kData) {
            f[2] = (junk.next() & 1) ? w.bcfg.base_id : (uint8_t)(w.bcfg.base_id ^ 0x5Au);
          }
        }
        if (junk.next() & 1) {
          w.up.inject(f);
          if (shaped && type == kData && f[2] == w.bcfg.base_id) up_data++;
          if (shaped && type == kHs1) up_hs1++;
        } else {
          w.down.inject(f);
        }
        injected++;
      }
    };
    w.run(60 * kMin);
    CHECK_EQ((int)total, (int)injected);
    CHECK(up_hs1 > 0);
    CHECK(up_data > 0);
    // Каждый DATA-кадр мусора дошёл до поиска сеанса: базовый ответил NOSESS
    // (настоящие приборы NOSESS здесь не получают — базовый не перезапускался).
    CHECK(w.down.n_type[kNoSess] >= up_data);
    // HS1-мусор не породил HS2: ответов HS2 не больше, чем HS1 от самих приборов.
    CHECK(w.down.n_type[kHs2] <= w.up.n_type[kHs1]);
    w.on_step = [&]() { st.apply(w); };
    CHECK(w.settle(30 * kMin));
    CHECK_EQ(20, (int)alarmsEmitted(w));
    checkDevices(w);
    checkCentre(w, expectedLines(w));
    checkAlarmZones(w, {&st});
  }
}

// Запись evq прибора пропала между двумя запусками (ключ тот же), базовый помнит прежний номер:
// события после этого доходят до ЦО ровно по разу, кадров в эфире — ограниченное число.
static void test_device_queue_lost_numbering_resyncs() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    w.addDevice(cfgFor(1001), seed * 100 + 1);
    SimDevice& d = *w.devs[0];
    Stimulus st;
    FakeRng prng(seed * 31 + 5);
    st.add(prng, 5, 1, 1 * kMin, 10 * kMin);
    w.on_step = [&]() { st.apply(w); };
    w.run(11 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK(d.seen >= 6);                         // базовый помнит номер не меньше 6

    d.kv.del("evq");
    w.restartDevice(0);
    uint32_t restarted = w.now;
    size_t lines = w.host.events().size();
    size_t frames = w.up.n_sent;
    Stimulus st2;
    FakeRng prng2(seed * 31 + 6);
    st2.add(prng2, 5, 1, w.now + 1 * kMin, w.now + 20 * kMin);
    w.on_step = [&]() { st2.apply(w); };
    w.run(21 * kMin);
    CHECK(w.settle(30 * kMin));
    CHECK(w.up.n_sent - frames <= 40);

    // (код, зона) строк ЦО после перезапуска: E305, тревоги st2, тесты — каждое по разу.
    std::multiset<std::pair<uint16_t, uint16_t>> exp, got;
    exp.insert(std::make_pair((uint16_t)305, (uint16_t)0));
    for (uint16_t z : st2.zones[1001]) exp.insert(std::make_pair((uint16_t)120, z));
    for (uint32_t i = 0; i < (w.now - restarted) / (15 * kMin); i++)
      exp.insert(std::make_pair((uint16_t)602, (uint16_t)0));
    const std::vector<std::string> ev = w.host.events();
    for (size_t i = lines; i < ev.size(); i++) {
      CHECK_EQ(1001, (int)lineObject(ev[i]));
      got.insert(std::make_pair(lineCode(ev[i]), lineZone(ev[i])));
    }
    CHECK(exp == got);
  }
}

// Настройка прибора модели по USB-протоколу — тем же путём, что в прошивке: handleLine и
// обработчики, которые берут очередь у работающего ObjectCore. Запрошенный перезапуск прошивки
// здесь — restartDevice. Работающие настройки — те, с которыми ядро запущено (снимок при создании).
struct SimCfg : CfgHandlers {
  SimDevice& d;
  bool restart = false;
  ObjectCfg run_cfg;
  uint8_t run_pub[32];
  explicit SimCfg(SimDevice& dev) : d(dev), run_cfg(dev.cfg) { memcpy(run_pub, dev.base_pub, 32); }

  static NetCode netOf(const uint8_t pub[32]) {
    NetCode n;
    memcpy(n.base_pub, pub, 32);
    n.freq_khz = 868950; n.bw_hz100 = 1250; n.sf = 9; n.cr = 5; n.tx_dbm = 14;
    return n;
  }
  bool loadObject(ObjectCfg* c, NetCode* n) override {
    *c = d.cfg;
    *n = netOf(d.base_pub);
    return true;
  }
  bool saveObject(const ObjectCfg& c, const NetCode& n) override {
    d.cfg = c;
    memcpy(d.base_pub, n.base_pub, 32);
    return true;
  }
  bool runningObject(ObjectCfg* c, NetCode* n) override {
    if (!d.alive || d.core == nullptr) return false;
    *c = run_cfg;
    *n = netOf(run_pub);
    return true;
  }
  void requestRestart() override { restart = true; }
  bool devicePub(uint8_t pub[32]) override {
    memcpy(pub, d.kp.pub, 32);
    return true;
  }
  bool ensureDeviceKey() override { return true; }
  void fillState(JsonObject) override {}
  bool eraseAll() override { return false; }
  bool provisioned() override { return true; }
  ProvisionResult provisionBase(const uint8_t*, const NetCode&, uint8_t, uint8_t, uint8_t) override {
    return ProvisionResult::Store;
  }
  size_t queuedEvents() override { return d.core->status().queued; }
  bool dropQueue() override { return d.core->dropQueue(); }
};

// set с cfg как у cfgFor(object); extra — дополнительные поля запроса.
static JsonDocument setObject(SimCfg& h, const uint8_t base_pub[32], uint16_t object,
                              const std::string& extra = "") {
  char net[96];
  TEST_ASSERT_TRUE(formatNetCode(SimCfg::netOf(base_pub), net, sizeof net) > 0);
  std::string req = std::string("{\"cmd\":\"set\",\"net\":\"") + net + "\",\"cfg\":{\"object\":" +
                    std::to_string(object) +
                    ",\"test_min\":15,\"retries\":4,\"batt_mv\":0,\"screen_s\":0,\"inputs\":[";
  for (int i = 0; i < 7; i++) {
    if (i) req += ",";
    req += "{\"purpose\":\"panic\",\"contact\":\"nc\",\"zone\":" + std::to_string(i + 1) +
           ",\"part\":1,\"debounce_ms\":100,\"restore\":false,\"min_s\":0}";
  }
  req += "]}" + extra + "}";
  char out[1024];
  size_t n = handleLine(req.data(), req.size(), false, "t", h, out, sizeof out);
  TEST_ASSERT_TRUE(n > 0);
  JsonDocument d;
  TEST_ASSERT_TRUE(deserializeJson(d, out, n) == DeserializationError::Ok);
  return d;
}

static void pulse(World& w, SimDevice& d, uint8_t idx) {
  d.mv[idx] = World::alarmMv(d.cfg.in[idx]);
  w.run(1000);
  d.mv[idx] = World::normalMv(d.cfg.in[idx]);
  w.run(1000);
}

// Событие, поднятое объектом 123 и не доставленное, при смене номера на 456: без решения —
// отказ; с "queue":"drop" — событие удалено и не приходит в ЦО ни как 456, ни как 123;
// следующее событие приходит как 456 ровно один раз, с номером больше последнего у базового.
static void test_reconfigure_object_number_with_queued_event() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    SimDevice& d = w.addDevice(cfgFor(123), seed * 100 + 1);
    CHECK(w.settle(10 * kMin));                 // E305 доставлено, базовый помнит номер
    uint32_t base_last = d.seen;
    size_t lines = w.host.events().size();

    w.up.loss = 1.0;                            // прибор вне связи
    pulse(w, d, 0);                             // тревога зоны 1 — только в очереди прибора
    size_t queued = d.core->status().queued;
    CHECK(queued >= 1);
    uint32_t dropped = d.seen;
    CHECK(dropped > base_last);

    SimCfg h(d);
    JsonDocument r = setObject(h, w.base_kp.pub, 456);
    CHECK(!r["ok"].as<bool>());
    CHECK(r["err"] == "queue_not_empty");
    CHECK_EQ((int)queued, r["queued"].as<int>());
    CHECK(!h.restart);
    CHECK_EQ(123, (int)d.cfg.object);
    CHECK_EQ((int)queued, (int)d.core->status().queued);

    r = setObject(h, w.base_kp.pub, 456, ",\"queue\":\"drop\"");
    CHECK(r["ok"].as<bool>());
    CHECK(h.restart);
    CHECK_EQ(456, (int)d.cfg.object);
    w.restartDevice(0);                         // прошивка перезапускается после set
    w.up.loss = 0;
    w.run(1 * kMin);
    pulse(w, d, 2);                             // тревога зоны 3 — уже как 456
    CHECK(w.settle(30 * kMin));

    const std::vector<std::string> ev = w.host.events();
    size_t alarms3 = 0;
    for (size_t i = lines; i < ev.size(); i++) {
      CHECK_EQ(456, (int)lineObject(ev[i]));
      CHECK(!(lineCode(ev[i]) == 120 && lineZone(ev[i]) == 1));   // удалённое событие
      if (lineCode(ev[i]) == 120 && lineZone(ev[i]) == 3) alarms3++;
    }
    CHECK_EQ(1, (int)alarms3);
    for (const std::string& s : ev) CHECK(!(lineCode(s) == 120 && lineZone(s) == 1));
    for (const Event& e : d.emitted)
      if (e.code == 120 && e.zone == 3) CHECK(e.evno > dropped);
  }
}

// Событие, поднятое в сети базового A и не доставленное, при смене сети на базовый B (другой
// ключ, тот же номер объекта): без решения — отказ, очередь цела; с "queue":"drop" событие не
// приходит ни через B, ни через A (A снова в эфире после работы с B).
static void test_reconfigure_network_with_queued_event() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    SimDevice& d = w.addDevice(cfgFor(123), seed * 100 + 1);
    CHECK(w.settle(10 * kMin));
    size_t lines = w.host.events().size();

    w.up.loss = 1.0;
    pulse(w, d, 0);                             // тревога зоны 1 — только в очереди прибора
    size_t queued = d.core->status().queued;
    CHECK(queued >= 1);

    FakeRng other(seed * 31 + 77);
    KeyPair kp_a = w.base_kp;
    KeyPair kp_b = keysFromRng(other);
    SimCfg h(d);
    JsonDocument r = setObject(h, kp_b.pub, 123);
    CHECK(!r["ok"].as<bool>());
    CHECK(r["err"] == "queue_not_empty");
    CHECK_EQ((int)queued, r["queued"].as<int>());
    CHECK(!h.restart);
    CHECK_EQ(0, memcmp(d.base_pub, kp_a.pub, 32));
    CHECK_EQ((int)queued, (int)d.core->status().queued);

    r = setObject(h, kp_b.pub, 123, ",\"queue\":\"drop\"");
    CHECK(r["ok"].as<bool>());
    CHECK(h.restart);
    CHECK_EQ(0, memcmp(d.base_pub, kp_b.pub, 32));

    // В эфире — базовый B со своим хранилищем; A выключен (его хранилище сохраняется).
    std::unique_ptr<MemKv> kv_a(new MemKv);
    kv_a.swap(w.base_kv);
    w.base_kp = kp_b;
    w.initBaseStore();                          // B настроен на чистой плате
    w.bootBase();
    w.restartDevice(0);
    w.up.loss = 0;
    w.run(1 * kMin);
    pulse(w, d, 2);                             // тревога зоны 3 — уже через B
    CHECK(w.settle(30 * kMin));

    // Снова A (прежнее хранилище); прибор ему уже не пишет.
    w.base_kv.swap(kv_a);
    w.base_kp = kp_a;
    w.bootBase();
    w.run(20 * kMin);

    const std::vector<std::string> ev = w.host.events();
    size_t alarms3 = 0;
    for (size_t i = lines; i < ev.size(); i++) {
      CHECK_EQ(123, (int)lineObject(ev[i]));
      if (lineCode(ev[i]) == 120 && lineZone(ev[i]) == 3) alarms3++;
    }
    CHECK_EQ(1, (int)alarms3);
    for (const std::string& s : ev) CHECK(!(lineCode(s) == 120 && lineZone(s) == 1));
  }
}

// Эпоха: базовый помнит номер 3 прибора; прибор теряет запись очереди и до первого обмена
// ставит четыре события (номера 1–4 новой эпохи) — ЦО получает все четыре по одному разу.
static void test_device_queue_lost_four_events_before_first_exchange() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    SimDevice& d = w.addDevice(cfgFor(1001), seed * 100 + 1);
    pulse(w, d, 0);
    pulse(w, d, 1);
    CHECK(w.settle(10 * kMin));
    CHECK_EQ(3, (int)d.seen);                    // E305, две тревоги: базовый помнит 3
    size_t lines = w.host.events().size();

    w.up.loss = 1.0;                             // до первого обмена — ни одного кадра
    d.kv.del("evq");
    w.restartDevice(0);                          // E305 — №1 новой эпохи
    pulse(w, d, 3);
    pulse(w, d, 4);
    pulse(w, d, 5);
    CHECK_EQ(4, (int)d.core->status().queued);
    CHECK_EQ(4, (int)d.seen);
    w.up.loss = 0;
    CHECK(w.settle(30 * kMin));

    const std::vector<std::string> ev = w.host.events();
    CHECK_EQ((int)lines + 4, (int)ev.size());
    CHECK_EQ(305, (int)lineCode(ev[lines]));
    for (int k = 0; k < 3; k++) {
      CHECK_EQ(120, (int)lineCode(ev[lines + 1 + k]));
      CHECK_EQ(4 + k, (int)lineZone(ev[lines + 1 + k]));
    }
    checkDevices(w);
    checkCentre(w, expectedLines(w));
  }
}

// erase и новая настройка прибора, которого базовый знает: erase стирает и ключ прибора, и
// очередь (новый ключ на том же объекте — E531), события после настройки доходят до ЦО.
static void test_erase_and_set_known_device_events_arrive() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    SimDevice& d = w.addDevice(cfgFor(1001), seed * 100 + 1);
    pulse(w, d, 0);
    pulse(w, d, 1);
    CHECK(w.settle(10 * kMin));
    size_t lines = w.host.events().size();

    d.kv.data.clear();                           // erase: ключ, настройки, очередь
    FakeRng key_rng(seed * 100 + 50);
    d.kp = keysFromRng(key_rng);                 // set создаёт новый ключ прибора
    w.restartDevice(0);                          // перезапуск после set (cfg тот же)
    w.run(1 * kMin);
    pulse(w, d, 2);
    CHECK(w.settle(30 * kMin));

    const std::vector<std::string> ev = w.host.events();
    std::multiset<std::pair<uint16_t, uint16_t>> exp, got;
    exp.insert(std::make_pair((uint16_t)531, (uint16_t)0));
    exp.insert(std::make_pair((uint16_t)305, (uint16_t)0));
    exp.insert(std::make_pair((uint16_t)120, (uint16_t)3));
    for (size_t i = lines; i < ev.size(); i++) {
      CHECK_EQ(1001, (int)lineObject(ev[i]));
      got.insert(std::make_pair(lineCode(ev[i]), lineZone(ev[i])));
    }
    CHECK(exp == got);
  }
}

// Хранилище базового, у которого может отказывать чтение ячеек очереди q<n> (qh читается).
struct FlakyQKv : MemKv {
  bool fail_q = false;
  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override {
    if (fail_q && key[0] == 'q' && strcmp(key, "qh") != 0) return false;
    return MemKv::get(key, buf, cap, len);
  }
};

// Голова очереди базового не читается: базовый замолкает (ни строки в ЦО, ни ответа приборам),
// прибор держит события; чтение восстановилось — все события в ЦО по порядку и по разу.
static void test_base_stalls_on_unreadable_head_then_resumes() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    World w(seed);
    FlakyQKv* kv = new FlakyQKv;
    w.base_kv.reset(kv);
    w.initBaseStore();
    w.bootBase();
    SimDevice& d = w.addDevice(cfgFor(1001), seed * 100 + 1);
    CHECK(w.settle(10 * kMin));
    w.run(1 * kMin);
    size_t lines = w.host.lines.size();

    kv->fail_q = true;
    pulse(w, d, 0);                          // базовый ставит событие и не может его прочитать
    w.run(10000);
    CHECK(w.base->stalled());
    size_t stalled_lines = w.host.lines.size();
    CHECK(stalled_lines <= lines + 1);       // не больше одного контроля связи до остановки
    size_t down = w.down.n_sent;
    pulse(w, d, 1);
    pulse(w, d, 2);
    w.run(3 * kMin);
    CHECK_EQ((int)stalled_lines, (int)w.host.lines.size());   // ни события, ни контроля связи
    CHECK(w.host.part.empty());
    CHECK_EQ((int)down, (int)w.down.n_sent);                  // ни HS2, ни ACK
    CHECK(d.core->status().queued >= 2);                     // прибор держит события

    kv->fail_q = false;
    CHECK(w.settle(30 * kMin));
    CHECK(!w.base->stalled());
    w.run(1 * kMin);
    size_t hb = 0;
    for (size_t i = stalled_lines; i < w.host.lines.size(); i++) hb += w.host.lines[i][0] == '1';
    CHECK(hb >= 1);
    checkDevices(w);
    checkCentre(w, expectedLines(w));
  }
}

// 16. Два активных базовых в одной сети с разными base_id (1 и 2): каждый объектовый прибор
//     привязан к конкретной базовой (cfg.base_id). Приборы принимают HS2 и шлют события строго
//     своей базовой даже если чужая отвечает раньше или своя временно недоступна; после возврата
//     своей базовой накопленные события доходят строго на неё.
static void test_two_active_bases_different_ids_coexist_and_failover() {
  uint32_t now = 0;
  FakeRng key_rng(9001);
  KeyPair base_kp = keysFromRng(key_rng);
  FakeRng r1(9002), r2(9003), rd1(9004), rd2(9005);
  MemKv kv1, kv2, kvd1, kvd2;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv1) == BaseCore::InitStore::Ok);
  TEST_ASSERT_TRUE(BaseCore::initStore(kv2) == BaseCore::InitStore::Ok);
  FakeHost host1, host2;

  struct CaptureRadio : Radio {
    std::vector<std::vector<uint8_t>> q;
    size_t nosess_cnt = 0;
    bool send(const uint8_t* f, size_t n) override {
      if (n >= 1 && f[0] == kNoSess) nosess_cnt++;
      q.emplace_back(f, f + n);
      return true;
    }
  };
  CaptureRadio up, down1, down2;

  BaseCfg cfg1{1, 1, 1};
  BaseCfg cfg2{2, 1, 2};
  BaseCore base1(cfg1, base_kp, down1, r1, kv1, host1);
  BaseCore base2(cfg2, base_kp, down2, r2, kv2, host2);

  ObjectCfg ocfg1 = cfgFor(4200);
  ocfg1.base_id = 1;
  ObjectCfg ocfg2 = cfgFor(4201);
  ocfg2.base_id = 2;
  KeyPair dev_kp1 = keysFromRng(rd1), dev_kp2 = keysFromRng(rd2);
  ObjectCore dev1(ocfg1, dev_kp1, base_kp.pub, up, rd1, kvd1);
  ObjectCore dev2(ocfg2, dev_kp2, base_kp.pub, up, rd2, kvd2);
  dev1.begin(now);
  dev2.begin(now);
  uint16_t mv1[INPUT_COUNT], mv2[INPUT_COUNT];
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    mv1[i] = World::normalMv(ocfg1.in[i]);
    mv2[i] = World::normalMv(ocfg2.in[i]);
  }

  bool base1_alive = true;
  auto pump = [&](uint32_t ms) {
    uint32_t end = now + ms;
    while (now < end) {
      now += 100;
      auto uq = std::move(up.q);
      up.q.clear();
      for (const auto& f : uq) {
        if (base1_alive) base1.onFrame(f.data(), f.size(), now);
        base2.onFrame(f.data(), f.size(), now);
      }
      // Намеренно доставляем ответы base2 ПЕРЕД base1, чтобы проверить фильтрацию чужого HS2.
      auto d2 = std::move(down2.q);
      down2.q.clear();
      for (const auto& f : d2) {
        dev1.onFrame(f.data(), f.size(), now);
        dev2.onFrame(f.data(), f.size(), now);
      }
      auto d1 = std::move(down1.q);
      down1.q.clear();
      for (const auto& f : d1) {
        dev1.onFrame(f.data(), f.size(), now);
        dev2.onFrame(f.data(), f.size(), now);
      }

      for (uint8_t i = 0; i < INPUT_COUNT; i++) {
        dev1.onSample(i, mv1[i], now);
        dev2.onSample(i, mv2[i], now);
      }
      dev1.tick(now);
      dev2.tick(now);
      if (base1_alive) base1.tick(now);
      base2.tick(now);
    }
  };

  // Стартовые E305: dev1 -> строго host1, dev2 -> строго host2, без чужих NOSESS.
  pump(15000);
  TEST_ASSERT_EQUAL(0, (int)dev1.status().queued);
  TEST_ASSERT_EQUAL(0, (int)dev2.status().queued);
  TEST_ASSERT_EQUAL(0, (int)down1.nosess_cnt);
  TEST_ASSERT_EQUAL(0, (int)down2.nosess_cnt);
  TEST_ASSERT_EQUAL(1, (int)host1.events().size());
  TEST_ASSERT_EQUAL(1, (int)host2.events().size());

  // Тревоги на обоих приборах уходят строго на свои базовые станции.
  mv1[0] = World::alarmMv(ocfg1.in[0]);
  mv2[0] = World::alarmMv(ocfg2.in[0]);
  pump(500);
  mv1[0] = World::normalMv(ocfg1.in[0]);
  mv2[0] = World::normalMv(ocfg2.in[0]);
  pump(10000);
  TEST_ASSERT_EQUAL(0, (int)dev1.status().queued);
  TEST_ASSERT_EQUAL(0, (int)dev2.status().queued);
  TEST_ASSERT_EQUAL(2, (int)host1.events().size());
  TEST_ASSERT_EQUAL(2, (int)host2.events().size());

  // Выключаем base1: dev1 НЕ должен переходить на base2 (копит событие в очереди),
  // а после возврата base1 доставляет его именно на host1.
  base1_alive = false;
  mv1[1] = World::alarmMv(ocfg1.in[1]);
  pump(500);
  mv1[1] = World::normalMv(ocfg1.in[1]);
  pump(40000);
  TEST_ASSERT_EQUAL(1, (int)dev1.status().queued);
  TEST_ASSERT_EQUAL(2, (int)host2.events().size());   // base2 не получила событие dev1

  base1_alive = true;
  pump(80000);
  TEST_ASSERT_EQUAL(0, (int)dev1.status().queued);
  TEST_ASSERT_EQUAL(3, (int)host1.events().size());
  TEST_ASSERT_EQUAL(2, (int)host2.events().size());
  TEST_ASSERT_EQUAL(0, (int)down1.nosess_cnt);
  TEST_ASSERT_EQUAL(0, (int)down2.nosess_cnt);
}

// 17. Три активных базовых (base_id = 0, 1, 255) и 2 объектовых прибора под 20% потерями,
//     со случайной задержкой HS2 (0..400 мс), перезапуском одной базы, отказом другой и возвратом:
//     чужие базы никогда не шлют NOSESS, ни одно событие ни одного прибора не теряется.
static void test_three_active_bases_loss_restart_failover_and_return() {
  for (uint64_t seed : kSeeds) {
    setCtx(__func__, seed);
    uint32_t now = 0;
    FakeRng key_rng(seed * 313 + 1), air_rng(seed * 313 + 2);
    KeyPair base_kp = keysFromRng(key_rng);

    struct BaseNode {
      BaseCfg cfg;
      FakeRng rng;
      MemKv kv;
      FakeHost host;
      LossyLink down;
      std::unique_ptr<BaseCore> core;
      bool alive = true;
      size_t foreign_nosess = 0;
      BaseNode(uint8_t rr, uint8_t id, uint64_t s, const uint32_t& clock)
          : cfg{rr, 1, id}, rng(s), down(s + 1, clock) {
        TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
        down.loss = 0.20;
        down.delay = 0.25;
        down.latency_ms = 100 + (uint32_t)(id % 4) * 100;
        down.max_delay_ms = 500;
      }
      void boot(const KeyPair& kp) {
        core.reset();
        core.reset(new BaseCore(cfg, kp, down, rng, kv, host));
      }
    };

    BaseNode b0(1, 0, seed * 100 + 10, now);
    BaseNode b1(2, 1, seed * 100 + 20, now);
    BaseNode b2(3, 255, seed * 100 + 30, now);
    BaseNode* bases[3] = {&b0, &b1, &b2};
    for (BaseNode* b : bases) b->boot(base_kp);

    LossyLink up(seed * 313 + 9, now);
    up.loss = 0.20;
    up.delay = 0.20;
    up.latency_ms = 100;
    up.max_delay_ms = 400;

    ObjectCfg c1 = cfgFor(4200);
    c1.base_id = 0;
    ObjectCfg c2 = cfgFor(4201);
    c2.base_id = 255;
    FakeRng rd1(seed * 313 + 41), rd2(seed * 313 + 42);
    MemKv kv1, kv2;
    KeyPair dk1 = keysFromRng(key_rng), dk2 = keysFromRng(key_rng);
    ObjectCore d1(c1, dk1, base_kp.pub, up, rd1, kv1);
    ObjectCore d2(c2, dk2, base_kp.pub, up, rd2, kv2);
    d1.begin(now);
    d2.begin(now);
    uint16_t mv1[INPUT_COUNT], mv2[INPUT_COUNT];
    for (size_t i = 0; i < INPUT_COUNT; i++) {
      mv1[i] = World::normalMv(c1.in[i]);
      mv2[i] = World::normalMv(c2.in[i]);
    }

    auto pump = [&](uint32_t ms) {
      uint32_t end = now + ms;
      while (now < end) {
        now += 100;
        for (const auto& f : up.takeDue()) {
          for (BaseNode* b : bases) {
            if (!b->alive) continue;
            size_t before_ns = b->down.n_type[kNoSess];
            b->core->onFrame(f.data(), f.size(), now);
            if (f.size() >= 6 && f[0] == kData && f[2] != b->cfg.base_id &&
                b->down.n_type[kNoSess] > before_ns) {
              b->foreign_nosess++;
            }
          }
        }
        for (BaseNode* b : bases) {
          for (const auto& f : b->down.takeDue()) {
            d1.onFrame(f.data(), f.size(), now);
            d2.onFrame(f.data(), f.size(), now);
          }
        }
        for (uint8_t i = 0; i < INPUT_COUNT; i++) {
          d1.onSample(i, mv1[i], now);
          d2.onSample(i, mv2[i], now);
        }
        d1.tick(now);
        d2.tick(now);
        for (BaseNode* b : bases)
          if (b->alive) b->core->tick(now);
      }
    };

    auto trigger = [&](uint16_t* mv, const ObjectCfg& cfg, uint8_t idx) {
      mv[idx] = World::alarmMv(cfg.in[idx]);
      pump(400);
      mv[idx] = World::normalMv(cfg.in[idx]);
      pump(400);
    };

    // Фаза 1: все 3 базы живы, оба прибора шлют по тревоге (зона 1).
    pump(20000);
    trigger(mv1, c1, 0);
    trigger(mv2, c2, 0);
    pump(25000);

    // Фаза 2: перезапускаем b0 (base_id=0) и временно выключаем b2 (base_id=255).
    b0.boot(base_kp);
    b2.alive = false;
    trigger(mv1, c1, 1);
    trigger(mv2, c2, 1);
    pump(40000);

    // Фаза 3: возвращаем b2 (перезапущенную с base_id=255) и шлём зону 3.
    // При 20% потерях в обе стороны и редком интервале ~65 с даём достаточно времени на доставку.
    b2.alive = true;
    b2.boot(base_kp);
    trigger(mv1, c1, 2);
    trigger(mv2, c2, 2);
    pump(600000);

    // Оба прибора доставили все события; ни одна база ни разу не послала NOSESS на чужой base_id.
    CHECK_EQ(0, (int)d1.status().queued);
    CHECK_EQ(0, (int)d2.status().queued);
    for (BaseNode* b : bases) CHECK_EQ(0, (int)b->foreign_nosess);
    // База b1 (base_id=1) не должна получить ни одного события (к ней никто не привязан).
    CHECK_EQ(0, (int)b1.host.events().size());

    // Проверяем, что b0 получила все тревоги 4200 (зоны 1..3), а b2 — все тревоги 4201 (зоны 1..3).
    auto hasZoneOn = [&](const BaseNode& b, uint16_t obj, uint16_t zone) {
      char want[20];
      snprintf(want, sizeof want, "18%04uE12001%03u", (unsigned)obj, (unsigned)zone);
      for (const auto& line : b.host.events()) {
        if (line.find(want) != std::string::npos) return true;
      }
      return false;
    };
    for (uint16_t z = 1; z <= 3; z++) {
      CHECK(hasZoneOn(b0, 4200, z));
      CHECK(!hasZoneOn(b2, 4200, z));
      CHECK(hasZoneOn(b2, 4201, z));
      CHECK(!hasZoneOn(b0, 4201, z));
    }
    (void)air_rng;
  }
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_exactly_once_with_30pct_loss_both_ways);
  RUN_TEST(test_duplicated_and_reordered_frames);
  RUN_TEST(test_base_restart_between_store_and_ack);
  RUN_TEST(test_object_restart_mid_delivery);
  RUN_TEST(test_host_offline_two_hours);
  RUN_TEST(test_spare_base_takes_over);
  RUN_TEST(test_replacement_device_emits_531);
  RUN_TEST(test_wrong_base_key_gets_nothing);
  RUN_TEST(test_recorded_traffic_replayed_after_base_restart);
  RUN_TEST(test_random_frames_injected);
  RUN_TEST(test_device_queue_lost_numbering_resyncs);
  RUN_TEST(test_reconfigure_object_number_with_queued_event);
  RUN_TEST(test_reconfigure_network_with_queued_event);
  RUN_TEST(test_base_stalls_on_unreadable_head_then_resumes);
  RUN_TEST(test_device_queue_lost_four_events_before_first_exchange);
  RUN_TEST(test_erase_and_set_known_device_events_arrive);
  RUN_TEST(test_two_active_bases_different_ids_coexist_and_failover);
  RUN_TEST(test_three_active_bases_loss_restart_failover_and_return);
  return UNITY_END();
}
