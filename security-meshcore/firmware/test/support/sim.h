// Сквозная модель на ПК: приборы — эфир с потерями — базовый — ЦО.
// Только для тестов: куча, std::vector/deque/function допустимы.
#pragma once

#include <stdint.h>
#include <string.h>

#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <unity.h>

#include "base_core.h"
#include "events.h"
#include "fakes.h"
#include "frames.h"
#include "noise_ik.h"
#include "object_core.h"
#include "ports.h"
#include "surgard.h"

namespace sm {

// Равномерно в [0, 1).
inline double uniform01(FakeRng& r) { return (double)(r.next() >> 11) * (1.0 / 9007199254740992.0); }

// Эфир в одну сторону. Каждый отданный send() кадр по решению своего FakeRng теряется,
// доставляется через latency_ms, задерживается за последующие кадры или дублируется.
struct LossyLink : Radio {
  struct Pending {
    uint32_t due;
    std::vector<uint8_t> f;
  };

  FakeRng rng;
  const uint32_t& now;
  double loss = 0, dup = 0, delay = 0;  // вероятности
  uint32_t latency_ms = 100;
  uint32_t max_delay_ms = 20000;       // задержка/повтор: ещё 1…20 с
  bool record = false;
  std::vector<std::vector<uint8_t>> offered;  // все кадры send() при record
  std::vector<Pending> q;
  size_t n_sent = 0, n_lost = 0, n_dup = 0, n_delayed = 0;
  size_t n_type[256] = {};  // кадры send() по байту типа (до решения о потере)

  LossyLink(uint64_t seed, const uint32_t& clock) : rng(seed), now(clock) {}

  bool send(const uint8_t* f, size_t n) override {
    std::vector<uint8_t> v(f, f + n);
    if (record) offered.push_back(v);
    n_sent++;
    if (n > 0) n_type[f[0]]++;
    if (uniform01(rng) < loss) {
      n_lost++;
      return true;
    }
    uint32_t due = now + latency_ms;
    if (uniform01(rng) < delay) {
      n_delayed++;
      due += 1000 + (uint32_t)(rng.next() % max_delay_ms);
    }
    q.push_back({due, v});
    if (uniform01(rng) < dup) {
      n_dup++;
      q.push_back({now + latency_ms + (uint32_t)(rng.next() % max_delay_ms), v});
    }
    return true;
  }

  // Чужой кадр: доставляется на ближайшем шаге, без потерь и без записи.
  void inject(const std::vector<uint8_t>& f) { q.push_back({now, f}); }

  // Наступившие кадры в порядке постановки; из очереди удаляются.
  std::vector<std::vector<uint8_t>> takeDue() {
    std::vector<std::vector<uint8_t>> out;
    std::vector<Pending> rest;
    for (Pending& p : q) {
      if ((int32_t)(now - p.due) >= 0)
        out.push_back(std::move(p.f));
      else
        rest.push_back(std::move(p));
    }
    q.swap(rest);
    return out;
  }
};

// ЦО. Пока online — собирает целые строки (до 0x14 включительно) и отвечает на каждую 0x06.
// Пока offline — не отвечает и не записывает; уже отправленные ответы остаются читаемыми.
struct FakeHost : ByteStream {
  bool online = true;
  std::vector<std::string> lines;
  std::string part;
  std::deque<uint8_t> replies;

  void setOnline(bool on) {
    online = on;
    part.clear();
  }

  size_t write(const uint8_t* p, size_t n) override {
    if (!online) return n;
    for (size_t i = 0; i < n; i++) {
      part.push_back((char)p[i]);
      if (p[i] == 0x14) {
        lines.push_back(part);
        part.clear();
        replies.push_back(0x06);
      }
    }
    return n;
  }

  int read() override {
    if (replies.empty()) return -1;
    int c = replies.front();
    replies.pop_front();
    return c;
  }

  // Строки событий (начинаются с '5').
  std::vector<std::string> events() const {
    std::vector<std::string> v;
    for (const std::string& s : lines)
      if (!s.empty() && s[0] == '5') v.push_back(s);
    return v;
  }
};

inline KeyPair keysFromRng(FakeRng& rng) {
  uint8_t priv[32];
  rng.fill(priv, 32);
  KeyPair kp;
  keypairFromPriv(priv, &kp);
  return kp;
}

// Прибор модели: собственные rng и MemKv, текущие напряжения входов и журнал событий,
// которые прибор поставил в очередь (снимается из блоба "evq" после каждого вызова).
struct SimDevice {
  ObjectCfg cfg;
  KeyPair kp;
  uint8_t base_pub[32];
  FakeRng rng;
  MemKv kv;
  std::unique_ptr<ObjectCore> core;
  uint16_t mv[INPUT_COUNT];
  bool alive = true;
  uint32_t seen = 0;           // последний замеченный evno (в эпохе epoch)
  uint32_t epoch = 0;          // эпоха нумерации из evq (0 — ещё не видели)
  size_t gaps = 0;             // события, ушедшие из evq до наблюдения (ошибка модели)
  std::vector<Event> emitted;
  int begins = 0;
  uint32_t begun_at = 0;
  uint32_t tests_closed = 0;   // E602 прежних экземпляров (до перезапусков)

  SimDevice(const ObjectCfg& c, uint64_t seed, const uint8_t bpub[32]) : cfg(c), rng(seed) {
    kp = keysFromRng(rng);
    memcpy(base_pub, bpub, 32);
    for (size_t i = 0; i < INPUT_COUNT; i++) mv[i] = 0;
  }

  // Новые события из evq (блоб: версия u8 | epoch u32 | last u32 | count u8 | count × 10 байт).
  // Новая эпоха (запись очереди потеряна) — счёт номеров с нуля.
  void observe() {
    uint8_t b[10 + 10 * EventQueue::kMaxQueue];
    size_t len = 0;
    if (!kv.get("evq", b, sizeof(b), &len) || len < 10) return;
    uint32_t ep = getU32(b + 1);
    if (ep != epoch) {
      epoch = ep;
      seen = 0;
    }
    uint32_t last = getU32(b + 5);
    if (last == seen) return;
    size_t n = b[9];
    uint32_t next = seen + 1;
    for (size_t i = 0; i < n && 10 + 10 * (i + 1) <= len; i++) {
      const uint8_t* p = b + 10 + 10 * i;
      Event e;
      e.evno = getU32(p);
      if (e.evno <= seen) continue;
      e.qual = p[4];
      e.code = (uint16_t)(p[5] | (p[6] << 8));
      e.part = p[7];
      e.zone = (uint16_t)(p[8] | (p[9] << 8));
      if (e.evno != next) gaps++;
      next = e.evno + 1;
      emitted.push_back(e);
    }
    if (next - 1 != last) gaps++;
    seen = last;
  }

  // В очереди прибора (evq) стоит событие E<code> зоны zone — ещё не доставлено.
  bool queuedEvent(uint16_t code, uint16_t zone) {
    uint8_t b[10 + 10 * EventQueue::kMaxQueue];
    size_t len = 0;
    if (!kv.get("evq", b, sizeof(b), &len) || len < 10) return false;
    size_t n = b[9];
    for (size_t i = 0; i < n && 10 + 10 * (i + 1) <= len; i++) {
      const uint8_t* p = b + 10 + 10 * i;
      if (p[4] == QUAL_EVENT && (uint16_t)(p[5] | (p[6] << 8)) == code &&
          (uint16_t)(p[8] | (p[9] << 8)) == zone)
        return true;
    }
    return false;
  }

  // E602, которые должны были появиться к моменту now.
  uint32_t expectedTests(uint32_t now) const {
    uint32_t period = (uint32_t)cfg.test_period_min * 60000u;
    return tests_closed + (alive ? (now - begun_at) / period : 0);
  }
};

// Мир: часы (шаг 100 мс), эфир в обе стороны, один базовый, приборы, ЦО.
struct World {
  static constexpr uint32_t kStepMs = 100;

  uint32_t now = 1000;
  FakeRng key_rng;
  KeyPair base_kp;
  FakeRng base_rng;
  std::unique_ptr<MemKv> base_kv;
  FakeHost host;
  LossyLink up;    // приборы → базовый
  LossyLink down;  // базовый → все приборы
  BaseCfg bcfg{12, 3};
  std::unique_ptr<BaseCore> base;
  std::vector<std::unique_ptr<SimDevice>> devs;
  int base_restarts = 0;

  std::function<void()> on_step;  // стимулы и подмешивание кадров, в начале шага
  // После каждого BaseCore::onFrame: queued() до вызова и размер down.q до вызова.
  std::function<void(size_t queued_before, size_t down_mark)> after_base_frame;

  explicit World(uint64_t seed)
      : key_rng(seed * 7919 + 1),
        base_kp(keysFromRng(key_rng)),
        base_rng(seed * 7919 + 2),
        base_kv(new MemKv),
        up(seed * 7919 + 3, now),
        down(seed * 7919 + 4, now) {
    initBaseStore();
    bootBase();
  }

  // Хранилище настроенного базового: provisionBase записал пустой qh (BaseCore::initStore).
  void initBaseStore() {
    TEST_ASSERT_TRUE(BaseCore::initStore(*base_kv) == BaseCore::InitStore::Ok);
  }

  void bootBase() {
    base.reset();
    base.reset(new BaseCore(bcfg, base_kp, down, base_rng, *base_kv, host));
  }

  // Перезапуск базового на том же хранилище.
  void restartBase() {
    bootBase();
    base_restarts++;
  }

  // Запасной базовый: пустое хранилище, тот же ключ.
  void replaceBaseWithSpare() {
    base.reset();
    base_kv.reset(new MemKv);
    initBaseStore();
    bootBase();
  }

  // Прибор с ключом из key_seed; base_pub по умолчанию — ключ базового мира. Не больше двух живых.
  SimDevice& addDevice(const ObjectCfg& cfg, uint64_t key_seed, const uint8_t* bpub = nullptr) {
    devs.emplace_back(new SimDevice(cfg, key_seed, bpub ? bpub : base_kp.pub));
    SimDevice& d = *devs.back();
    for (size_t i = 0; i < INPUT_COUNT; i++) d.mv[i] = normalMv(cfg.in[i]);
    bootDevice(d);
    return d;
  }

  // Перезапуск прибора на том же MemKv.
  void restartDevice(size_t i) {
    SimDevice& d = *devs[i];
    d.tests_closed = d.expectedTests(now);
    bootDevice(d);
  }

  void removeDevice(size_t i) {
    SimDevice& d = *devs[i];
    d.tests_closed = d.expectedTests(now);
    d.alive = false;
    d.core.reset();
  }

  void step() {
    now += kStepMs;
    if (on_step) on_step();
    for (const std::vector<uint8_t>& f : up.takeDue()) deliverToBase(f);
    for (const std::vector<uint8_t>& f : down.takeDue())
      for (auto& d : devs)
        if (d->alive) {
          d->core->onFrame(f.data(), f.size(), now);
          d->observe();
        }
    for (auto& d : devs) {
      if (!d->alive) continue;
      for (uint8_t i = 0; i < INPUT_COUNT; i++) d->core->onSample(i, d->mv[i], now);
      d->core->tick(now);
      d->observe();
    }
    base->tick(now);
  }

  void run(uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += kStepMs) step();
  }

  // Все очереди пусты (приборы и базовый).
  bool quiet() const {
    if (base->queued() != 0) return false;
    for (const auto& d : devs)
      if (d->alive && d->core->status().queued != 0) return false;
    return true;
  }

  // Шаги до тишины, не дольше max_ms; true — тишина достигнута.
  bool settle(uint32_t max_ms) {
    for (uint32_t t = 0; t < max_ms; t += kStepMs) {
      if (quiet()) return true;
      step();
    }
    return quiet();
  }

  void deliverToBase(const std::vector<uint8_t>& f) {
    size_t qb = base->queued();
    size_t mark = down.q.size();
    base->onFrame(f.data(), f.size(), now);
    if (after_base_frame) after_base_frame(qb, mark);
  }

  static uint16_t normalMv(const InputCfg& c) {
    switch (c.contact) {
      case Contact::NO: return 3000;
      case Contact::NC: return 1000;
      case Contact::EOL: return 1500;
      case Contact::EOL2: return 1500;
    }
    return 1000;
  }

  static uint16_t alarmMv(const InputCfg& c) {
    switch (c.contact) {
      case Contact::NO: return 500;
      case Contact::NC: return 3000;
      case Contact::EOL: return 3000;
      case Contact::EOL2: return 2300;
    }
    return 3000;
  }

 private:
  void bootDevice(SimDevice& d) {
    d.core.reset();
    d.core.reset(new ObjectCore(d.cfg, d.kp, d.base_pub, up, d.rng, d.kv));
    d.alive = true;
    d.begins++;
    d.begun_at = now;
    d.core->begin(now);
    d.observe();
  }
};

}  // namespace sm
