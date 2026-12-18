// HostGate: строка в FIFO USB целиком и только при свободном FIFO; ответ хоста относится только
// к строке, которую он уже забрал; две разные строки не ждут ответа одновременно. Новая строка
// или повтор — говорит вызывающий (writeNew/write), содержимое не сравнивается.
#include <unity.h>

#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "host_gate.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

namespace {

constexpr int ACK = 0x06;
constexpr int NAK = 0x15;
constexpr uint32_t kWait = HostGate::kAnswerWaitMs;
constexpr int kHeartbeat = 0;   // метка строк контроля связи; события — 1, 2, 3 …

// FIFO конечной точки: после put занят, пока хост не заберёт пакет (take). Логические часы
// clock упорядочивают send (в Harness), забор строки хостом и приход каждого байта.
// Каждая положенная строка помечена тем, для чего её писали (tag_now — метка последней строки,
// переданной шлюзу; шлюз хранит только последнюю, поэтому положить он может только её).
struct FakeFifo : HostFifo {
  struct Put {
    std::string line;
    int tag;
    unsigned seq;
  };
  struct Take {
    std::string line;
    int tag;
    unsigned seq;
  };
  struct Rx {
    int c;
    unsigned seq;   // момент прихода
    int owner;      // индекс в takes забора, на который это ответ; −1 — не указан
  };

  bool is_free = true;
  bool put_ok = true;
  int tag_now = -1;
  std::string line_now;                         // последняя строка, переданная шлюзу (если известна)
  Put cur{};                                    // строка в FIFO, ещё не забранная хостом
  std::vector<Put> puts;
  std::vector<Take> takes;
  std::deque<Rx> in;
  unsigned clock = 0;
  unsigned last_rx_seq = 0;
  int last_rx_owner = -1;

  bool free() override { return is_free; }
  bool put(const uint8_t* p, size_t n) override {
    if (!put_ok || !is_free) return false;
    cur = Put{std::string((const char*)p, n), tag_now, ++clock};
    TEST_ASSERT_TRUE_MESSAGE(line_now.empty() || cur.line == line_now,
                             "gate put a line other than the latest one given to it");
    puts.push_back(cur);
    is_free = false;
    return true;
  }
  int rx() override {
    if (in.empty()) return -1;
    Rx x = in.front();
    in.pop_front();
    last_rx_seq = x.seq;
    last_rx_owner = x.owner;
    return x.c;
  }
  void take() {
    if (!is_free) takes.push_back(Take{cur.line, cur.tag, ++clock});
    is_free = true;
  }
  int lastTake() const { return (int)takes.size() - 1; }
  void answer(int c, int owner = -1) { in.push_back(Rx{c, ++clock, owner}); }
};

const uint8_t* u(const std::string& s) { return (const uint8_t*)s.data(); }

const std::string A = "line A";
const std::string B = "line B";

Event ev(uint16_t zone) {
  Event e;
  e.evno = zone;
  e.qual = QUAL_EVENT;
  e.code = 130;
  e.part = 1;
  e.zone = zone;
  return e;
}

std::string cid(uint16_t zone) {
  uint8_t b[SG_LINE_LEN];
  Event e = ev(zone);
  formatCid(1, 1, 123, e, b);
  return std::string((const char*)b, SG_LINE_LEN);
}

}  // namespace

// --- правила без SurgardLink ---

void test_free_fifo_puts_at_once() {
  FakeFifo f;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.writeNew(u(A), A.size()));
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].line.c_str());
}

// write до первого writeNew — то же, что writeNew.
void test_write_before_any_writeNew_is_new() {
  FakeFifo f;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.take();
  TEST_ASSERT_EQUAL(B.size(), g.writeNew(u(B), B.size()));   // A без ответа — B ждёт
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.answer(ACK);
  g.pump(0);
  TEST_ASSERT_EQUAL(2, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(B.c_str(), f.puts[1].line.c_str());
}

void test_busy_fifo_holds_then_puts_once() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.writeNew(u(A), A.size()));
  g.pump(0);
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].line.c_str());
  f.take();
  g.pump(0);
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
}

void test_bytes_before_held_line_put_are_dropped() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  g.writeNew(u(A), A.size());
  f.answer(ACK);
  TEST_ASSERT_EQUAL(-1, g.read());   // строка ещё не на линии
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL(-1, g.read());
  f.take();                          // хост забрал A
  f.answer(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());  // ответ после забора — выдаётся
}

void test_newer_line_replaces_held() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  g.writeNew(u(A), A.size());
  g.writeNew(u(B), B.size());
  f.take();
  g.pump(0);
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(B.c_str(), f.puts[0].line.c_str());
}

// Повтор (write) последней строки, пока на неё нет ответа: при занятом FIFO отбрасывается,
// при свободном кладётся сразу.
void test_retry_not_put_twice_until_taken() {
  FakeFifo f;
  HostGate g(f);
  g.writeNew(u(A), A.size());                             // в FIFO, хост не забрал
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));   // повтор принят и отброшен
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  g.write(u(A), A.size());                                // хост забрал — повтор кладётся сразу
  TEST_ASSERT_EQUAL(2, f.puts.size());
}

// Новая строка, побайтно равная последней положенной, — всё равно новая: ждёт ответа на прежнюю.
void test_new_line_identical_to_last_put_waits_for_answer() {
  FakeFifo f;
  HostGate g(f);
  g.writeNew(u(A), A.size());
  f.take();
  TEST_ASSERT_EQUAL(A.size(), g.writeNew(u(A), A.size()));
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.answer(ACK);                     // ответ на первую A — шлюзу, не вызывающему
  TEST_ASSERT_EQUAL(-1, g.read());
  g.pump(0);
  TEST_ASSERT_EQUAL(2, f.puts.size());
  f.answer(ACK);                     // до забора второй A — поглощается
  TEST_ASSERT_EQUAL(-1, g.read());
  f.take();
  f.answer(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());
}

// Повтор ждущей строки остаётся ждущим (с переданными байтами) и не снимает ожидание.
void test_retry_of_held_line_stays_held() {
  FakeFifo f;
  HostGate g(f);
  g.writeNew(u(A), A.size());        // в FIFO
  g.writeNew(u(B), B.size());        // ждёт
  g.write(u(B), B.size());           // повтор B — всё ещё ждёт
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());   // A без ответа
  f.answer(ACK);
  g.pump(0);
  TEST_ASSERT_EQUAL(2, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(B.c_str(), f.puts[1].line.c_str());
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(2, f.puts.size());   // B положена один раз
}

// Повтор, когда ответов не ждём: кладётся сразу при свободном FIFO, иначе ждёт.
void test_retry_with_nothing_unanswered() {
  FakeFifo f;
  HostGate g(f);
  g.writeNew(u(A), A.size());
  f.take();
  f.answer(NAK);
  TEST_ASSERT_EQUAL(NAK, g.read());  // ответ получен, ждать нечего
  g.write(u(A), A.size());
  TEST_ASSERT_EQUAL(2, f.puts.size());
  f.take();
  f.answer(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());
  f.is_free = false;                 // FIFO занят чем-то иным
  g.write(u(A), A.size());
  TEST_ASSERT_EQUAL(2, f.puts.size());
  f.answer(ACK);
  TEST_ASSERT_EQUAL(-1, g.read());   // строка ждёт — байты поглощаются
  f.is_free = true;
  g.pump(0);
  TEST_ASSERT_EQUAL(3, f.puts.size());
}

void test_put_failure_keeps_line_held() {
  FakeFifo f;
  f.put_ok = false;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.writeNew(u(A), A.size()));
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.answer(ACK);
  TEST_ASSERT_EQUAL(-1, g.read());
  g.pump(0);
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.put_ok = true;
  g.pump(0);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].line.c_str());
  TEST_ASSERT_EQUAL(-1, g.read());
}

void test_bad_lengths_rejected() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  uint8_t big[HostGate::kMaxLine + 1] = {};
  TEST_ASSERT_EQUAL(0, g.write(u(A), 0));
  TEST_ASSERT_EQUAL(0, g.write(big, sizeof big));
  TEST_ASSERT_EQUAL(0, g.write(nullptr, 5));
  TEST_ASSERT_EQUAL(0, g.writeNew(u(A), 0));
  TEST_ASSERT_EQUAL(0, g.writeNew(big, sizeof big));
  TEST_ASSERT_EQUAL(0, g.writeNew(nullptr, 5));
  f.answer(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());   // ничего не ждёт и ничего не положено
  f.take();
  g.pump(0);
  TEST_ASSERT_EQUAL(0, f.puts.size());
  TEST_ASSERT_EQUAL(HostGate::kMaxLine, g.writeNew(big, HostGate::kMaxLine));
  TEST_ASSERT_EQUAL(1, f.puts.size());
}

// (g) байт, принятый, пока последняя положенная строка не забрана, вызывающему не выдаётся.
void test_byte_before_take_never_passed() {
  FakeFifo f;
  HostGate g(f);
  f.answer(ACK);               // пришёл раньше, чем строка положена
  g.writeNew(u(A), A.size());  // положена сразу, хост не забрал
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL(-1, g.read());
  f.answer(ACK);
  g.pump(0);
  TEST_ASSERT_EQUAL(-1, g.read());
  TEST_ASSERT_TRUE(f.in.empty());   // поглощены шлюзом
  f.take();
  f.answer(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());
}

// R4: новая строка ждёт, пока на прежнюю не пришёл ответ (или kAnswerWaitMs после забора).
void test_different_line_waits_for_answer_or_timeout() {
  FakeFifo f;
  HostGate g(f);
  g.pump(1000);
  g.writeNew(u(A), A.size());
  f.take();
  g.writeNew(u(B), B.size());  // A без ответа — B ждёт
  g.pump(1000);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  g.pump(1000 + kWait - 1);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  g.pump(1000 + kWait);        // ответа на A не будет
  TEST_ASSERT_EQUAL(2, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(B.c_str(), f.puts[1].line.c_str());
}

// Ожидание ответа отсчитывается с забора строки, а не с укладки: порт закрыт — строка ждёт.
void test_answer_wait_starts_at_take() {
  FakeFifo f;
  HostGate g(f);
  g.pump(0);
  g.writeNew(u(A), A.size());  // хост не забирает
  g.writeNew(u(B), B.size());
  for (uint32_t t = 0; t <= 60000; t += 500) g.pump(t);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.take();
  g.pump(60000);
  g.pump(60000 + kWait - 1);
  TEST_ASSERT_EQUAL(1, f.puts.size());
  g.pump(60000 + kWait);
  TEST_ASSERT_EQUAL(2, f.puts.size());
}

// --- SurgardLink поверх HostGate ---
// Каждая строка помечена событием, для которого её писали (или «контроль связи»), каждый ответ
// — забором, на который он отвечает. Свойство (проверяется на каждом «подтверждено»): событие
// подтверждено только ответом на забор строки этого же события, пришедшим после этого забора.
namespace {

struct Tap : ByteStream {
  HostGate& g;
  FakeFifo& f;
  int event = -1;            // текущее событие (метка строки события)
  bool acked = false;        // в текущем tick SurgardLink получил 0x06
  unsigned ack_seq = 0;      // момент прихода первого такого 0x06
  int ack_owner = -1;        // и забор, на который он ответ (если хост его указал)
  size_t passed = 0;         // всего байтов выдано SurgardLink

  Tap(HostGate& gate, FakeFifo& fifo) : g(gate), f(fifo) {}
  // Вид строки — по формату (контроль связи начинается с '1'), чья она — по текущему событию.
  void label(const uint8_t* p, size_t n) {
    f.tag_now = (n > 0 && p[0] == '1') ? kHeartbeat : event;
    f.line_now.assign((const char*)p, n);
  }
  size_t write(const uint8_t* p, size_t n) override {
    label(p, n);
    return g.write(p, n);
  }
  size_t writeNew(const uint8_t* p, size_t n) override {
    label(p, n);
    return g.writeNew(p, n);
  }
  int read() override {
    int c = g.read();
    if (c >= 0) passed++;
    if (c == ACK && !acked) {
      acked = true;
      ack_seq = f.last_rx_seq;
      ack_owner = f.last_rx_owner;
    }
    return c;
  }
};

struct Harness {
  FakeFifo f;
  HostGate g{f};
  Tap tap{g, f};
  SurgardLink link{tap, 1, 1};
  int events = 0;
  int confirmed = 0;

  // Новое событие (своя метка), строка — по зоне; разные события могут иметь равные строки.
  void send(uint16_t zone) {
    tap.event = ++events;
    link.send(123, ev(zone));
  }
  bool takenBefore(int tag, unsigned upto) const {
    for (const FakeFifo::Take& t : f.takes)
      if (t.tag == tag && t.seq < upto) return true;
    return false;
  }
  bool tick(uint32_t t) {
    g.pump(t);
    tap.acked = false;
    bool c = link.tick(t);
    g.pump(t);
    if (c) {
      TEST_ASSERT_TRUE_MESSAGE(tap.acked && takenBefore(tap.event, tap.ack_seq),
                               "confirmed by a byte not received after a line of the event was taken");
      if (tap.ack_owner >= 0) {
        const FakeFifo::Take& tk = f.takes[(size_t)tap.ack_owner];
        TEST_ASSERT_EQUAL_INT_MESSAGE(tap.event, tk.tag, "confirmed by an answer owed to another line");
        TEST_ASSERT_TRUE(tk.seq < tap.ack_seq);
      }
      confirmed++;
    }
    return c;
  }
  size_t count(const std::string& s) const {
    size_t n = 0;
    for (const FakeFifo::Put& p : f.puts) n += p.line == s;
    return n;
  }
  size_t putsOf(int tag) const {
    size_t n = 0;
    for (const FakeFifo::Put& p : f.puts) n += p.tag == tag;
    return n;
  }
  // Контроль связи положен, забран и подтверждён; линия свободна.
  void settle(uint32_t t) {
    tick(t);
    f.take();
    f.answer(ACK, f.lastTake());
    tick(t);
    TEST_ASSERT_TRUE(link.idle());
  }
};

}  // namespace

// (a) Порядок рецензента: контроль связи в FIFO не забран, событие ждёт; хост забирает контроль
// связи; событие кладётся только после ответа на него, и этот ответ SurgardLink не получает.
void test_link_held_event_waits_for_heartbeat_answer() {
  Harness h;
  h.tick(0);                                   // контроль связи в FIFO; порт ЦО закрыт
  TEST_ASSERT_EQUAL(1, h.f.puts.size());
  h.tick(2000);                                // окно ответа на контроль связи прошло
  TEST_ASSERT_TRUE(h.link.idle());
  h.send(1);
  for (uint32_t t = 2000; t <= 40000; t += 500) TEST_ASSERT_FALSE(h.tick(t));
  TEST_ASSERT_EQUAL(0, h.count(cid(1)));
  h.f.take();                                  // ЦО открыл порт и забрал контроль связи
  TEST_ASSERT_FALSE(h.tick(40100));
  TEST_ASSERT_EQUAL(0, h.count(cid(1)));       // событие ждёт ответа на контроль связи
  size_t passed = h.tap.passed;
  h.f.answer(ACK, h.f.lastTake());             // ответ на контроль связи
  TEST_ASSERT_FALSE(h.tick(40200));
  TEST_ASSERT_EQUAL(passed, h.tap.passed);     // SurgardLink его не получил
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));       // и событие положено
  h.f.answer(ACK);                             // лишний байт до забора строки события
  TEST_ASSERT_FALSE(h.tick(40300));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());             // ответ на событие
  TEST_ASSERT_TRUE(h.tick(40400));
  TEST_ASSERT_EQUAL(1, h.confirmed);
}

// (b) То же, ответа на контроль связи нет: событие кладётся через kAnswerWaitMs после забора,
// подтверждается своим ответом, дальше строки идут без ожиданий.
void test_link_unanswered_heartbeat_releases_after_wait() {
  Harness h;
  h.tick(0);
  h.tick(2000);
  h.send(1);
  for (uint32_t t = 2000; t <= 40000; t += 500) h.tick(t);
  h.f.take();                                  // забран при t = 40100, ответа не будет
  uint32_t t = 40100;
  for (; t < 40100 + kWait; t += 100) {
    TEST_ASSERT_FALSE(h.tick(t));
    TEST_ASSERT_EQUAL(0, h.count(cid(1)));
  }
  h.tick(t);
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(t));
  TEST_ASSERT_EQUAL(3, h.f.puts.size());       // в том же tick ушёл очередной контроль связи
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  h.tick(t);
  TEST_ASSERT_TRUE(h.link.idle());
  for (uint16_t z = 2; z <= 6; z++) {          // часы стоят: ни одного ожидания
    h.send(z);
    TEST_ASSERT_EQUAL(1, h.count(cid(z)));
    h.f.take();
    h.f.answer(ACK, h.f.lastTake());
    TEST_ASSERT_TRUE(h.tick(t));
  }
  TEST_ASSERT_EQUAL(6, h.confirmed);
}

// (c) Две копии строки события забраны, на каждую ответ: первый подтверждает событие, второй
// не подтверждает следующее; строка следующего кладётся после второго ответа.
void test_link_second_answer_to_copy_not_taken_for_next() {
  Harness h;
  h.settle(0);
  h.send(1);
  h.tick(10);                                  // таймер ответа стартует
  h.f.take();
  int copy1 = h.f.lastTake();
  TEST_ASSERT_FALSE(h.tick(2010));             // нет ответа 2 с — повтор, вторая копия
  TEST_ASSERT_EQUAL(2, h.count(cid(1)));
  h.f.take();
  int copy2 = h.f.lastTake();
  h.f.answer(ACK, copy1);                      // ответ на первую копию
  TEST_ASSERT_TRUE(h.tick(2020));
  h.send(2);
  TEST_ASSERT_EQUAL(0, h.count(cid(2)));       // ждёт ответа на вторую копию
  TEST_ASSERT_FALSE(h.tick(2030));
  TEST_ASSERT_EQUAL(0, h.count(cid(2)));
  h.f.answer(ACK, copy2);                      // ответ на вторую копию
  TEST_ASSERT_FALSE(h.tick(2040));             // не подтверждает событие 2
  TEST_ASSERT_EQUAL(1, h.count(cid(2)));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(2050));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (c') То же, второй ответ потерян: строка следующего кладётся через kAnswerWaitMs.
void test_link_lost_answer_to_copy_releases_after_wait() {
  Harness h;
  h.settle(0);
  h.send(1);
  h.tick(10);
  h.f.take();
  int copy1 = h.f.lastTake();
  h.tick(2010);                                // вторая копия
  h.f.take();                                  // забрана при t = 2020
  h.f.answer(ACK, copy1);
  TEST_ASSERT_TRUE(h.tick(2020));
  h.send(2);
  TEST_ASSERT_FALSE(h.tick(2020 + kWait - 1));
  TEST_ASSERT_EQUAL(0, h.count(cid(2)));
  TEST_ASSERT_FALSE(h.tick(2020 + kWait));
  TEST_ASSERT_EQUAL(1, h.count(cid(2)));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(2020 + kWait + 10));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (d) Два разных события с побайтно одинаковыми строками, без повторов: на первое ответ уже
// получен — строка второго кладётся сразу и подтверждается своим ответом.
void test_link_identical_lines_no_retry() {
  const std::string L = cid(5);
  Harness h;
  h.settle(0);
  h.send(5);
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(10));
  h.send(5);
  TEST_ASSERT_EQUAL(2, h.count(L));
  TEST_ASSERT_EQUAL(1, h.putsOf(2));
  TEST_ASSERT_FALSE(h.tick(20));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(30));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (d') Регрессия рецензента: строки E1 и E2 побайтно равны; у E1 две копии забраны, ответ на
// первую подтвердил E1. Строка E2 не кладётся, пока ответ на вторую копию E1 не поглощён; ЦО на
// E2 не отвечает — E2 не подтверждено, сколько бы ни шло время, и повторяется; ответ на забранную
// копию E2 подтверждает его.
void test_link_identical_lines_retried_first_event_unanswered_second() {
  Harness h;
  h.settle(0);
  h.send(5);                                   // E1
  h.tick(10);
  h.f.take();
  int copy1 = h.f.lastTake();
  TEST_ASSERT_FALSE(h.tick(2010));             // повтор E1
  TEST_ASSERT_EQUAL(2, h.putsOf(1));
  h.f.take();
  int copy2 = h.f.lastTake();
  h.f.answer(ACK, copy1);
  TEST_ASSERT_TRUE(h.tick(2020));              // E1 подтверждено ответом на свою копию
  h.send(5);                                   // E2, та же строка
  TEST_ASSERT_EQUAL(0, h.putsOf(2));           // не на линии: ждёт ответа на вторую копию E1
  h.f.take();                                  // хосту забирать нечего
  TEST_ASSERT_FALSE(h.tick(2100));
  TEST_ASSERT_EQUAL(0, h.putsOf(2));
  h.f.answer(ACK, copy2);                      // ответ на вторую копию E1
  unsigned answered_at = h.f.clock;
  TEST_ASSERT_FALSE(h.tick(2200));             // E2 не подтверждено им
  TEST_ASSERT_EQUAL(1, h.putsOf(2));           // и только теперь положено
  for (const FakeFifo::Put& p : h.f.puts)
    if (p.tag == 2) TEST_ASSERT_TRUE(p.seq > answered_at);
  for (uint32_t t = 2300; t <= 120000; t += 100) {   // ЦО забирает копии E2 и не отвечает
    h.f.take();
    TEST_ASSERT_FALSE(h.tick(t));
  }
  TEST_ASSERT_EQUAL(1, h.confirmed);
  TEST_ASSERT_TRUE(h.putsOf(2) > 2);           // SurgardLink повторяет E2
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());             // ответ на забранную копию E2
  TEST_ASSERT_TRUE(h.tick(120100));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (d'') То же, ответ на вторую копию E1 потерян: строка E2 кладётся через kAnswerWaitMs после
// забора второй копии и подтверждается только своим ответом.
void test_link_identical_lines_lost_answer_to_copy() {
  Harness h;
  h.settle(0);
  h.send(5);
  h.tick(10);
  h.f.take();
  int copy1 = h.f.lastTake();
  h.tick(2010);
  h.f.take();                                  // вторая копия E1 забрана при t = 2020
  h.f.answer(ACK, copy1);
  TEST_ASSERT_TRUE(h.tick(2020));
  h.send(5);
  for (uint32_t t = 2020; t < 2020 + kWait; t += 100) {
    h.f.take();
    TEST_ASSERT_FALSE(h.tick(t));
    TEST_ASSERT_EQUAL(0, h.putsOf(2));
  }
  TEST_ASSERT_FALSE(h.tick(2020 + kWait));
  TEST_ASSERT_EQUAL(1, h.putsOf(2));
  h.f.answer(ACK);                             // байт до забора E2 — не ответ на неё
  TEST_ASSERT_FALSE(h.tick(2020 + kWait + 10));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(2020 + kWait + 20));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (e) 0x15 — тоже ответ: строка сразу повторяется, следующий 0x06 подтверждает её.
void test_link_nak_resends_at_once() {
  Harness h;
  h.settle(0);
  h.send(1);
  h.f.take();
  h.f.answer(NAK, h.f.lastTake());
  TEST_ASSERT_FALSE(h.tick(10));
  TEST_ASSERT_EQUAL(2, h.count(cid(1)));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(10));
  h.send(2);
  TEST_ASSERT_EQUAL(1, h.count(cid(2)));       // ответ на 0x15 не оставил долга
}

// (f) Установившийся режим: 200 строк, каждая забрана и подтверждена; часы стоят — каждая
// следующая строка кладётся в том же проходе, где прочитан ответ на прежнюю.
void test_link_steady_state_no_waits() {
  Harness h;
  h.settle(0);
  for (uint16_t z = 1; z <= 200; z++) {
    size_t before = h.f.puts.size();
    h.send(z);
    TEST_ASSERT_EQUAL(before + 1, h.f.puts.size());
    TEST_ASSERT_TRUE(h.f.puts.back().line == cid(z));
    h.f.take();
    h.f.answer(ACK, h.f.lastTake());
    TEST_ASSERT_TRUE(h.tick(0));
  }
  TEST_ASSERT_EQUAL(200, h.confirmed);
  TEST_ASSERT_EQUAL(201, h.f.puts.size());     // 200 событий и один контроль связи
}

// Повтор строки, пока FIFO занят её копией, не копится (порт закрыт, ответы приходят парами).
void test_link_duplicate_acks_after_reopen() {
  Harness h;
  h.settle(0);
  h.send(1);
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));
  for (uint32_t t = 10; t <= 10000; t += 500) TEST_ASSERT_FALSE(h.tick(t));
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  h.f.answer(ACK, h.f.lastTake());             // лишний 0x06 на ту же строку
  TEST_ASSERT_TRUE(h.tick(10100));
  h.send(2);
  h.f.take();
  h.f.answer(ACK, h.f.lastTake());
  TEST_ASSERT_TRUE(h.tick(10200));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

// (h) Свойство на случайных расписаниях (фиксированные семена): забор строк хостом, ответы
// (0x06/0x15) не позже 2,9 с после забора, потерянные ответы, повторные копии, закрытие порта
// до 70 с. Хост помечает каждый ответ забором, на который он отвечает, каждый забор — событием,
// для которого строку писали; лишних и поздних ответов нет. Не меньше трети событий имеют ту же
// строку, что предыдущее. Свойство — в Harness::tick. Затем спокойная фаза: хост забирает и
// отвечает — все события должны дойти.
namespace {

struct Lcg {
  uint32_t s;
  uint32_t below(uint32_t n) {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) % n;
  }
};

struct Due {
  uint32_t at;
  int c;
  int owner;
};

void runSchedule(uint32_t seed) {
  constexpr int kEvents = 60;
  Harness h;
  Lcg r{seed};
  std::deque<Due> due;
  bool open = true;
  uint32_t reopen_at = 0;
  uint32_t t = 0;
  int sent = 0;
  int same = 0;
  uint16_t zone = 0;

  auto host = [&](bool calm) {
    if (!open && (calm || (int32_t)(t - reopen_at) >= 0)) open = true;
    if (!calm && open && r.below(1000) < 4) {
      open = false;
      reopen_at = t + r.below(70000);
      due.clear();                             // ответы закрытого порта не придут
    }
    if (!open) return;
    if (!h.f.is_free && (calm || r.below(100) < 70)) {
      h.f.take();
      uint32_t k = calm ? 99 : r.below(100);
      if (k >= 12) {                           // иначе ответ потерян
        // Короткий ответ или поздний, около срока повтора SurgardLink (2 с): тогда копий две.
        uint32_t delay = r.below(2) ? r.below(300) : 1500 + r.below(900);
        uint32_t at = calm ? t : t + delay;
        if (!due.empty() && (int32_t)(due.back().at - at) > 0) at = due.back().at;   // ЦО отвечает по порядку
        due.push_back(Due{at, k < 22 ? NAK : ACK, h.f.lastTake()});
      }
    }
    while (!due.empty() && (int32_t)(t - due.front().at) >= 0) {
      h.f.answer(due.front().c, due.front().owner);
      due.pop_front();
    }
  };

  auto step = [&](bool calm, uint32_t dt) {
    t += dt;
    host(calm);
    h.tick(t);
    host(calm);
    if (h.link.idle() && sent < kEvents) {
      // Каждое третье событие (и ещё часть случайно) — с той же строкой, что предыдущее.
      bool repeat = zone != 0 && (sent % 3 == 2 || r.below(100) < 20);
      if (repeat) same++;
      else zone = (uint16_t)(zone % 999 + 1);
      h.send(zone);
      sent++;
    }
  };

  for (int i = 0; i < 3000 && h.confirmed < kEvents; i++) step(false, 50 + r.below(450));
  TEST_ASSERT_TRUE_MESSAGE(h.confirmed > 0, "no progress in the random phase");
  for (int i = 0; i < 20000 && h.confirmed < kEvents; i++) step(true, 100);
  TEST_ASSERT_EQUAL_MESSAGE(kEvents, h.confirmed, "an event waits while the host takes and answers");
  TEST_ASSERT_TRUE(same * 3 >= kEvents);
}

}  // namespace

void test_link_property_random_schedules() {
  for (uint32_t seed = 1; seed <= 100; seed++) runSchedule(seed);
}

// H1/M1/H2/M2: байт до забора и мусор не обнуляют unanswered_; stale now_ не старит taken_at_;
// пара [NAK, ACK] за один tick подтверждает событие без потери ACK.
void test_untaken_floor_junk_and_stale_now_and_nak_ack_coalesce() {
  // H1: байт, пришедший пока HB ещё не забран в FIFO, не обнуляет unanswered_.
  {
    Harness h;
    h.tick(0);                                   // HB в FIFO (!taken_, unanswered=1)
    h.f.answer(ACK);                             // посторонний/поздний байт до забора HB
    TEST_ASSERT_FALSE(h.tick(2000));             // HB_WAIT истёк, байт поглощён, unanswered остаётся 1
    h.send(1);
    h.f.take();                                  // ЦО забрал HB
    TEST_ASSERT_FALSE(h.tick(2100));
    TEST_ASSERT_EQUAL(0, h.count(cid(1)));       // E1 всё ещё ждёт ответа на HB!
    h.f.answer(ACK, h.f.lastTake());             // ответ на HB
    TEST_ASSERT_FALSE(h.tick(2200));
    TEST_ASSERT_EQUAL(1, h.count(cid(1)));       // теперь E1 положено
  }
  // M1: не-ACK/NAK мусор не уменьшает unanswered_.
  {
    FakeFifo f;
    HostGate g(f);
    g.pump(1000);
    g.writeNew(u(A), A.size());
    f.take();
    g.pump(1000);
    f.answer('X');                               // мусорный байт
    TEST_ASSERT_EQUAL('X', g.read());
    g.writeNew(u(B), B.size());
    g.pump(1000 + kWait - 1);
    TEST_ASSERT_EQUAL(1, f.puts.size());         // B всё ещё ждёт ответа на A
    g.pump(1000 + kWait);
    TEST_ASSERT_EQUAL(2, f.puts.size());
  }
  // H2: observeTake() из read() до pump(t_new) не использует устаревшее now_ для taken_at_.
  {
    FakeFifo f;
    HostGate g(f);
    g.pump(10000);
    g.writeNew(u(A), A.size());                  // HB в FIFO
    f.take();                                    // хост забрал перед тем как loop проснулся при t=13100
    TEST_ASSERT_EQUAL(-1, g.read());             // observeTake(false) заметил забор, но taken_at_ ждёт pump
    g.writeNew(u(B), B.size());
    g.pump(13100);                               // ставит taken_at_ = 13100 (а не 10000!)
    TEST_ASSERT_EQUAL(1, f.puts.size());         // B не положена преждевременно!
    g.pump(13100 + kWait - 1);
    TEST_ASSERT_EQUAL(1, f.puts.size());
    g.pump(13100 + kWait);
    TEST_ASSERT_EQUAL(2, f.puts.size());
  }
  // M2: [NAK, ACK] за один tick — ACK не пропадает (событие подтверждено, лишней копии нет).
  {
    Harness h;
    h.settle(0);
    h.send(1);
    h.tick(10);
    h.f.take();
    int c1 = h.f.lastTake();
    h.tick(2010);                                // копия 2
    h.f.take();
    int c2 = h.f.lastTake();
    h.f.answer(NAK, c1);
    h.f.answer(ACK, c2);
    TEST_ASSERT_TRUE(h.tick(2020));
    TEST_ASSERT_EQUAL(2, h.count(cid(1)));       // 3-я копия не отправлялась
    TEST_ASSERT_EQUAL(1, h.confirmed);
  }
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_free_fifo_puts_at_once);
  RUN_TEST(test_write_before_any_writeNew_is_new);
  RUN_TEST(test_busy_fifo_holds_then_puts_once);
  RUN_TEST(test_bytes_before_held_line_put_are_dropped);
  RUN_TEST(test_newer_line_replaces_held);
  RUN_TEST(test_retry_not_put_twice_until_taken);
  RUN_TEST(test_new_line_identical_to_last_put_waits_for_answer);
  RUN_TEST(test_retry_of_held_line_stays_held);
  RUN_TEST(test_retry_with_nothing_unanswered);
  RUN_TEST(test_put_failure_keeps_line_held);
  RUN_TEST(test_bad_lengths_rejected);
  RUN_TEST(test_byte_before_take_never_passed);
  RUN_TEST(test_different_line_waits_for_answer_or_timeout);
  RUN_TEST(test_answer_wait_starts_at_take);
  RUN_TEST(test_link_held_event_waits_for_heartbeat_answer);
  RUN_TEST(test_link_unanswered_heartbeat_releases_after_wait);
  RUN_TEST(test_link_second_answer_to_copy_not_taken_for_next);
  RUN_TEST(test_link_lost_answer_to_copy_releases_after_wait);
  RUN_TEST(test_link_identical_lines_no_retry);
  RUN_TEST(test_link_identical_lines_retried_first_event_unanswered_second);
  RUN_TEST(test_link_identical_lines_lost_answer_to_copy);
  RUN_TEST(test_link_nak_resends_at_once);
  RUN_TEST(test_link_steady_state_no_waits);
  RUN_TEST(test_link_duplicate_acks_after_reopen);
  RUN_TEST(test_link_property_random_schedules);
  RUN_TEST(test_untaken_floor_junk_and_stale_now_and_nak_ack_coalesce);
  return UNITY_END();
}
