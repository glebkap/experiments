// HostGate: строка в FIFO USB целиком и только при свободном FIFO; байты, принятые до того,
// как ждавшая строка попала на линию, не выдаются.
#include <unity.h>

#include <deque>
#include <string>
#include <vector>

#include "host_gate.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

namespace {

constexpr int ACK = 0x06;

// FIFO конечной точки: после put занят, пока хост не заберёт пакет (take).
struct FakeFifo : HostFifo {
  bool is_free = true;
  bool put_ok = true;
  std::vector<std::string> puts;
  std::deque<int> in;

  bool free() override { return is_free; }
  bool put(const uint8_t* p, size_t n) override {
    if (!put_ok || !is_free) return false;
    puts.push_back(std::string((const char*)p, n));
    is_free = false;
    return true;
  }
  int rx() override {
    if (in.empty()) return -1;
    int c = in.front();
    in.pop_front();
    return c;
  }
  void take() { is_free = true; }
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

// (a)
void test_free_fifo_puts_at_once() {
  FakeFifo f;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].c_str());
}

// (b)
void test_busy_fifo_holds_then_puts_once() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));
  g.pump();
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].c_str());
  f.take();
  g.pump();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
}

// (c)
void test_bytes_before_held_line_put_are_dropped() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  g.write(u(A), A.size());
  f.in.push_back(ACK);
  TEST_ASSERT_EQUAL(-1, g.read());   // строка ещё не на линии
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL(-1, g.read());   // 0x06 отброшен при укладке строки
  f.in.push_back(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());  // после укладки — выдаётся
}

void test_direct_put_discards_nothing() {
  FakeFifo f;
  HostGate g(f);
  f.in.push_back(ACK);
  g.write(u(A), A.size());
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL(ACK, g.read());
}

// (d)
void test_newer_line_replaces_held() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  g.write(u(A), A.size());
  g.write(u(B), B.size());
  f.take();
  g.pump();
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(B.c_str(), f.puts[0].c_str());
}

// (e)
void test_identical_retry_not_put_twice_until_taken() {
  FakeFifo f;
  HostGate g(f);
  g.write(u(A), A.size());                                // в FIFO, хост не забрал
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));   // повтор принят и отброшен
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  g.write(u(A), A.size());                                // хост забрал — повтор кладётся
  TEST_ASSERT_EQUAL(2, f.puts.size());
}

void test_identical_to_last_put_clears_held() {
  FakeFifo f;
  HostGate g(f);
  g.write(u(A), A.size());   // в FIFO
  g.write(u(B), B.size());   // ждёт
  g.write(u(A), A.size());   // снова A, копия A ещё в FIFO: B снимается, A не дублируется
  f.in.push_back(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());   // ничего не ждёт: ответ относится к A, которая на линии
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].c_str());
}

// (f)
void test_put_failure_keeps_line_held() {
  FakeFifo f;
  f.put_ok = false;
  HostGate g(f);
  TEST_ASSERT_EQUAL(A.size(), g.write(u(A), A.size()));
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.in.push_back(ACK);
  TEST_ASSERT_EQUAL(-1, g.read());
  g.pump();
  TEST_ASSERT_EQUAL(0, f.puts.size());
  f.put_ok = true;
  g.pump();
  TEST_ASSERT_EQUAL(1, f.puts.size());
  TEST_ASSERT_EQUAL_STRING(A.c_str(), f.puts[0].c_str());
  TEST_ASSERT_EQUAL(-1, g.read());
}

// (g)
void test_bad_lengths_rejected() {
  FakeFifo f;
  f.is_free = false;
  HostGate g(f);
  uint8_t big[HostGate::kMaxLine + 1] = {};
  TEST_ASSERT_EQUAL(0, g.write(u(A), 0));
  TEST_ASSERT_EQUAL(0, g.write(big, sizeof big));
  TEST_ASSERT_EQUAL(0, g.write(nullptr, 5));
  f.in.push_back(ACK);
  TEST_ASSERT_EQUAL(ACK, g.read());   // ничего не ждёт
  f.take();
  g.pump();
  TEST_ASSERT_EQUAL(0, f.puts.size());
  TEST_ASSERT_EQUAL(HostGate::kMaxLine, g.write(big, HostGate::kMaxLine));
  TEST_ASSERT_EQUAL(1, f.puts.size());
}

// (h) SurgardLink поверх HostGate. Свойство: tick сообщает «подтверждено», только если строка
// ожидающего события была положена в FIFO хотя бы раз после send.
namespace {

struct Harness {
  FakeFifo f;
  HostGate g{f};
  SurgardLink link{g, 1, 1};
  std::string pending;      // строка ожидающего события
  size_t mark = 0;          // f.puts.size() в момент send
  int confirmed = 0;

  void send(uint16_t zone) {
    mark = f.puts.size();   // до send: строка может уйти прямо внутри send
    pending = cid(zone);
    link.send(123, ev(zone));
  }
  bool putSinceSend() const {
    for (size_t i = mark; i < f.puts.size(); i++)
      if (f.puts[i] == pending) return true;
    return false;
  }
  bool tick(uint32_t t) {
    g.pump();
    bool c = link.tick(t);
    g.pump();
    if (c) {
      TEST_ASSERT_TRUE_MESSAGE(putSinceSend(), "confirmed an event whose line was never put after send");
      confirmed++;
    }
    return c;
  }
  size_t count(const std::string& s) const {
    size_t n = 0;
    for (const std::string& p : f.puts) n += p == s;
    return n;
  }
};

}  // namespace

// Поздний 0x06 на контроль связи, пока строка события только ждёт.
void test_link_stale_ack_while_held_not_taken() {
  Harness h;
  h.tick(0);                     // контроль связи в FIFO; хост порт закрыл
  TEST_ASSERT_EQUAL(1, h.f.puts.size());
  h.tick(2000);                  // окно ответа на контроль связи прошло
  TEST_ASSERT_TRUE(h.link.idle());
  h.send(1);                     // FIFO занят — строка ждёт
  TEST_ASSERT_FALSE(h.tick(2000));
  TEST_ASSERT_FALSE(h.tick(4000));   // повтор той же строки — ждёт
  h.f.in.push_back(ACK);         // устаревший ответ на контроль связи
  TEST_ASSERT_FALSE(h.tick(4500));
  h.f.take();                    // хост открыл порт и забрал контроль связи
  h.f.in.push_back(ACK);         // и ответил на него
  TEST_ASSERT_FALSE(h.tick(4600));   // строка события уложена, старые 0x06 отброшены
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));
  h.f.take();
  h.f.in.push_back(ACK);         // ответ на событие 1
  TEST_ASSERT_TRUE(h.tick(4700));
  h.send(2);                     // следующее событие уходит сразу
  TEST_ASSERT_EQUAL(1, h.count(cid(2)));
  TEST_ASSERT_EQUAL(1, h.confirmed);
}

// Порт закрыт с ожидающим событием, повторы; после открытия два 0x06 на одну строку.
void test_link_duplicate_acks_after_reopen() {
  Harness h;
  h.tick(0);
  h.f.take();
  h.f.in.push_back(ACK);
  h.tick(10);                    // контроль связи подтверждён
  TEST_ASSERT_TRUE(h.link.idle());
  h.send(1);                     // сразу в FIFO; хост порт закрыл
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));
  for (uint32_t t = 10; t <= 10000; t += 500) TEST_ASSERT_FALSE(h.tick(t));
  TEST_ASSERT_EQUAL(1, h.count(cid(1)));   // повторы не копятся
  h.f.take();                    // хост открыл порт, забрал строку
  h.f.in.push_back(ACK);
  h.f.in.push_back(ACK);         // лишний 0x06 на ту же строку
  TEST_ASSERT_TRUE(h.tick(10100));
  h.send(2);
  h.f.in.push_back(ACK);         // ещё один лишний
  h.tick(10150);
  h.f.take();
  h.f.in.push_back(ACK);
  h.tick(10200);
  h.send(3);
  h.tick(10250);
  // Каждое подтверждённое событие ушло на линию (проверено в tick); строки 2 и 3 положены.
  TEST_ASSERT_TRUE(h.count(cid(2)) >= 1);
  TEST_ASSERT_TRUE(h.count(cid(3)) >= 1);
}

// Лишний 0x06 приходит, когда строка следующего события ещё ждёт (FIFO занят).
void test_link_extra_ack_while_next_line_held() {
  Harness h;
  h.tick(0);
  h.f.take();
  h.f.in.push_back(ACK);
  h.tick(10);
  h.send(1);                     // в FIFO
  h.f.in.push_back(ACK);         // ответ на событие 1 (хост ещё не освободил FIFO)
  TEST_ASSERT_TRUE(h.tick(20));
  h.send(2);                     // FIFO занят — ждёт
  h.f.in.push_back(ACK);         // второй 0x06 на событие 1
  TEST_ASSERT_FALSE(h.tick(30));
  TEST_ASSERT_FALSE(h.tick(40));
  h.f.take();
  TEST_ASSERT_FALSE(h.tick(50));   // строка 2 уложена, лишний 0x06 отброшен
  TEST_ASSERT_EQUAL(1, h.count(cid(2)));
  h.f.take();
  h.f.in.push_back(ACK);
  TEST_ASSERT_TRUE(h.tick(60));
  TEST_ASSERT_EQUAL(2, h.confirmed);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_free_fifo_puts_at_once);
  RUN_TEST(test_busy_fifo_holds_then_puts_once);
  RUN_TEST(test_bytes_before_held_line_put_are_dropped);
  RUN_TEST(test_direct_put_discards_nothing);
  RUN_TEST(test_newer_line_replaces_held);
  RUN_TEST(test_identical_retry_not_put_twice_until_taken);
  RUN_TEST(test_identical_to_last_put_clears_held);
  RUN_TEST(test_put_failure_keeps_line_held);
  RUN_TEST(test_bad_lengths_rejected);
  RUN_TEST(test_link_stale_ack_while_held_not_taken);
  RUN_TEST(test_link_duplicate_acks_after_reopen);
  RUN_TEST(test_link_extra_ack_while_next_line_held);
  return UNITY_END();
}
