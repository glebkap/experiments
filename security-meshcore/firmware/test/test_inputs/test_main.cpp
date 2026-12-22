// Входы: классификация, антидребезг, события, взятие/снятие.
#include <unity.h>

#include "events.h"
#include "inputs.h"

using namespace sm;

void setUp() {}
void tearDown() {}

struct Rec : EventSink {
  struct E { uint8_t qual; uint16_t code; uint8_t part; uint16_t zone; };
  E ev[32];
  size_t n = 0;
  void emit(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) override {
    if (n < 32) ev[n] = E{qual, code, part, zone};
    n++;
  }
  void expect(size_t i, uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) const {
    TEST_ASSERT_TRUE(i < n);
    TEST_ASSERT_EQUAL(qual, ev[i].qual);
    TEST_ASSERT_EQUAL(code, ev[i].code);
    TEST_ASSERT_EQUAL(part, ev[i].part);
    TEST_ASSERT_EQUAL(zone, ev[i].zone);
  }
};

static InputCfg mk(Purpose p, Contact c, uint16_t zone, uint8_t part, bool restore = true,
                   uint16_t min_s = 0) {
  InputCfg x;
  x.purpose = p; x.contact = c; x.zone = zone; x.part = part;
  x.debounce_ms = 300; x.report_restore = restore; x.min_interval_s = min_s; x.custom_code = 0;
  return x;
}

struct Fix {
  InputCfg cfg[INPUT_COUNT];
  Rec rec;
  Fix() {
    for (auto& c : cfg) c = mk(Purpose::Off, Contact::NO, 1, 0);
  }
};

// Напряжения: NO/NC (NO: 3300 — норма, 0 — тревога), EOL2.
static const uint16_t NO_NORM = 3300, NO_ALM = 0;

// Значение держится 300 мс (отсчёты в t и t+300).
static void settle(Inputs& in, uint8_t idx, uint16_t mv, uint32_t t) {
  in.sample(idx, mv, t);
  in.sample(idx, mv, t + 300);
}

// Значение держится на отрезке [from, to) с отсчётами каждые 100 мс (через ноль — тоже).
static void hold(Inputs& in, uint8_t idx, uint16_t mv, uint32_t from, uint32_t to) {
  for (uint32_t t = from; t != to; t += 100) in.sample(idx, mv, t);
}

void test_classify_table() {
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::NO, 1650));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::NO, 1649));
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::NC, 1649));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::NC, 1650));
  TEST_ASSERT_EQUAL(Loop::Short, classify(Contact::EOL, 799));
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::EOL, 800));
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::EOL, 2499));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::EOL, 2500));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::EOL, 3300));
  TEST_ASSERT_EQUAL(Loop::Short, classify(Contact::EOL2, 799));
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::EOL2, 800));
  TEST_ASSERT_EQUAL(Loop::Normal, classify(Contact::EOL2, 1924));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::EOL2, 1925));
  TEST_ASSERT_EQUAL(Loop::Alarm, classify(Contact::EOL2, 2749));
  TEST_ASSERT_EQUAL(Loop::Open, classify(Contact::EOL2, 2750));
  TEST_ASSERT_EQUAL(Loop::Open, classify(Contact::EOL2, 3300));
}

void test_debounce() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 5, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  in.sample(0, NO_ALM, 1000);
  in.sample(0, NO_ALM, 1299);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  TEST_ASSERT_EQUAL(Loop::Normal, in.state(0));
  in.sample(0, NO_ALM, 1300);
  TEST_ASSERT_EQUAL(1, f.rec.n);
  TEST_ASSERT_EQUAL(Loop::Alarm, in.state(0));
}

void test_debounce_glitch_cancels() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 5, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  in.sample(0, NO_ALM, 1000);
  in.sample(0, NO_NORM, 1200);  // помеха кончилась
  in.sample(0, NO_ALM, 1250);   // отсчёт начат заново
  in.sample(0, NO_ALM, 1500);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  in.sample(0, NO_ALM, 1550);
  TEST_ASSERT_EQUAL(1, f.rec.n);
}

void test_alarm_and_restore_codes() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 120, 2, 7);
  settle(in, 0, NO_NORM, 2000);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(1, QUAL_RESTORE, 120, 2, 7);
}

void test_restore_suppressed_when_disabled() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2, false);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);
  settle(in, 0, NO_NORM, 2000);
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 120, 2, 7);
}

// Подавленная тревога, после которой шлейф вернулся в норму до конца интервала, не выдаётся
// и по его истечении (и восстановления нет).
void test_min_interval() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2, true, 30);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);     // E в 1300
  settle(in, 0, NO_NORM, 2000);    // R
  TEST_ASSERT_EQUAL(2, f.rec.n);
  settle(in, 0, NO_ALM, 10000);    // ~9 с после предыдущей: не выдаётся
  settle(in, 0, NO_NORM, 11000);   // и восстановления нет
  hold(in, 0, NO_NORM, 11300, 32000);   // интервал истёк, шлейф в норме — ничего
  TEST_ASSERT_EQUAL(2, f.rec.n);
  settle(in, 0, NO_ALM, 32000);    // 31 с после предыдущей
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(2, QUAL_EVENT, 120, 2, 7);
  settle(in, 0, NO_NORM, 33000);
  TEST_ASSERT_EQUAL(4, f.rec.n);
  f.rec.expect(3, QUAL_RESTORE, 120, 2, 7);
}

// Тревога — восстановление — тревога внутри интервала, шлейф остаётся в тревоге: ровно одно
// событие по истечении интервала, последнее слово ЦО — «тревога».
void test_min_interval_deferred_alarm_emitted_at_expiry() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2, true, 30);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);     // E в 1300
  settle(in, 0, NO_NORM, 2000);    // R в 2300
  hold(in, 0, NO_ALM, 10000, 31200);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  in.sample(0, NO_ALM, 31300);     // 30 с после E
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(2, QUAL_EVENT, 120, 2, 7);
  hold(in, 0, NO_ALM, 31400, 100000);
  TEST_ASSERT_EQUAL(3, f.rec.n);
  settle(in, 0, NO_NORM, 100000);
  TEST_ASSERT_EQUAL(4, f.rec.n);
  f.rec.expect(3, QUAL_RESTORE, 120, 2, 7);
}

// Шлейф вернулся в норму до истечения интервала — ничего.
void test_min_interval_deferred_dropped_when_normal() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2, true, 30);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);
  settle(in, 0, NO_NORM, 2000);
  hold(in, 0, NO_ALM, 10000, 20000);
  hold(in, 0, NO_NORM, 20000, 60000);
  TEST_ASSERT_EQUAL(2, f.rec.n);
}

// Раздел снят до истечения интервала — ничего (и после истечения, пока снят).
void test_min_interval_deferred_dropped_when_disarmed() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1, true, 30);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);       // первое значение: снят, E409
  settle(in, 0, NO_NORM, 0);
  settle(in, 1, NO_ALM, 500);      // взят: R409
  settle(in, 0, NO_ALM, 1000);     // E130 в 1300
  settle(in, 0, NO_NORM, 2000);    // R130
  hold(in, 0, NO_ALM, 10000, 15000);   // подавлена
  settle(in, 1, NO_NORM, 15000);   // снят: E409
  TEST_ASSERT_EQUAL(5, f.rec.n);
  hold(in, 0, NO_ALM, 15000, 60000);
  TEST_ASSERT_EQUAL(5, f.rec.n);
  f.rec.expect(4, QUAL_EVENT, 409, 1, 9);
}

// Путь взятия: нарушенный охранный шлейф при взятии внутри интервала — тревога откладывается
// и выдаётся по истечении.
void test_min_interval_deferred_on_arming() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1, true, 30);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);       // первое значение: снят, E409
  settle(in, 0, NO_NORM, 0);
  settle(in, 1, NO_ALM, 500);      // взят: R409
  settle(in, 0, NO_ALM, 1000);     // E130 в 1300
  settle(in, 0, NO_NORM, 2000);    // R130
  settle(in, 1, NO_NORM, 3000);    // снят: E409
  settle(in, 0, NO_ALM, 4000);     // снят — тревоги нет
  settle(in, 1, NO_ALM, 5000);     // взят при нарушенном шлейфе: R409, тревога подавлена
  TEST_ASSERT_EQUAL(6, f.rec.n);
  for (uint32_t t = 5300; t < 31300; t += 100) {
    in.sample(1, NO_ALM, t);
    in.sample(0, NO_ALM, t);
  }
  TEST_ASSERT_EQUAL(6, f.rec.n);
  in.sample(0, NO_ALM, 31300);
  TEST_ASSERT_EQUAL(7, f.rec.n);
  f.rec.expect(6, QUAL_EVENT, 130, 1, 2);
}

// Интервал через переход счётчика миллисекунд через ноль.
void test_min_interval_deferred_across_wrap() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 7, 2, true, 30);
  Inputs in(f.cfg, f.rec);
  const uint32_t b = 0xFFFFFFFFu - 20000u;
  settle(in, 0, NO_NORM, b);
  settle(in, 0, NO_ALM, b + 1000);     // E в b+1300
  settle(in, 0, NO_NORM, b + 2000);
  hold(in, 0, NO_ALM, b + 10000, b + 31200);   // переход через ноль внутри
  TEST_ASSERT_EQUAL(2, f.rec.n);
  in.sample(0, NO_ALM, b + 31300);
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(2, QUAL_EVENT, 120, 2, 7);
}

void test_eol2_open_and_short_troubles() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::EOL2, 3, 4, false);  // report_restore не влияет на 371/372
  Inputs in(f.cfg, f.rec);
  settle(in, 0, 1000, 0);
  settle(in, 0, 3000, 1000);
  TEST_ASSERT_EQUAL(Loop::Open, in.state(0));
  settle(in, 0, 1000, 2000);
  settle(in, 0, 100, 3000);
  TEST_ASSERT_EQUAL(Loop::Short, in.state(0));
  settle(in, 0, 1000, 4000);
  TEST_ASSERT_EQUAL(4, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 371, 4, 3);
  f.rec.expect(1, QUAL_RESTORE, 371, 4, 3);
  f.rec.expect(2, QUAL_EVENT, 372, 4, 3);
  f.rec.expect(3, QUAL_RESTORE, 372, 4, 3);
}

void test_alarm_not_repeated_via_trouble() {
  Fix f;
  f.cfg[0] = mk(Purpose::Fire, Contact::EOL2, 3, 4);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, 1000, 0);
  settle(in, 0, 2000, 1000);  // E110
  settle(in, 0, 3000, 2000);  // E371
  settle(in, 0, 2000, 3000);  // тревога уже поднята
  TEST_ASSERT_EQUAL(2, f.rec.n);
  settle(in, 0, 1000, 4000);
  TEST_ASSERT_EQUAL(4, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 110, 4, 3);
  f.rec.expect(1, QUAL_EVENT, 371, 4, 3);
  f.rec.expect(2, QUAL_RESTORE, 371, 4, 3);
  f.rec.expect(3, QUAL_RESTORE, 110, 4, 3);
}

void test_burglary_only_when_armed() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);   // первое значение: снят, E409
  settle(in, 0, NO_NORM, 0);
  TEST_ASSERT_FALSE(in.armed(1));
  settle(in, 0, NO_ALM, 1000);
  settle(in, 0, NO_NORM, 2000);
  TEST_ASSERT_EQUAL(1, f.rec.n);  // только E409
  settle(in, 1, NO_ALM, 3000);  // взятие
  TEST_ASSERT_TRUE(in.armed(1));
  TEST_ASSERT_EQUAL(2, f.rec.n);  // и R409
  settle(in, 0, NO_ALM, 4000);
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(2, QUAL_EVENT, 130, 1, 2);
  settle(in, 0, NO_NORM, 5000);
  f.rec.expect(3, QUAL_RESTORE, 130, 1, 2);
}

void test_arm_key_events_and_qualifiers() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);  // первое значение: снят, E409
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 409, 3, 9);
  TEST_ASSERT_FALSE(in.armed(3));
  settle(in, 1, NO_ALM, 1000);
  TEST_ASSERT_TRUE(in.armed(3));
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(1, QUAL_RESTORE, 409, 3, 9);
  settle(in, 1, NO_NORM, 2000);
  TEST_ASSERT_FALSE(in.armed(3));
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(2, QUAL_EVENT, 409, 3, 9);
}

void test_arm_key_first_value_reported() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 3);
  Inputs in(f.cfg, f.rec);
  TEST_ASSERT_FALSE(in.armed(3));            // ключ ещё не дал значения
  settle(in, 1, NO_ALM, 0);
  TEST_ASSERT_TRUE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 3, 9);  // после перезапуска: взят
}

void test_arm_key_first_value_disarmed_reported() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);
  TEST_ASSERT_FALSE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 409, 3, 9);    // после перезапуска: снят
  settle(in, 1, NO_NORM, 5000);              // то же значение — без повтора
  TEST_ASSERT_EQUAL(1, f.rec.n);
}

void test_arm_key_nc_high_level_is_armed() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NC, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, 3300, 0);                    // высокий уровень
  TEST_ASSERT_TRUE(in.armed(3));
  f.rec.expect(0, QUAL_RESTORE, 409, 3, 9);
  settle(in, 1, 0, 1000);                    // низкий уровень
  TEST_ASSERT_FALSE(in.armed(3));
  f.rec.expect(1, QUAL_EVENT, 409, 3, 9);
}

// Перезапуск «на охране» с нарушенным охранным шлейфом: оба порядка первого значения.
void test_start_armed_with_violated_zone_key_first() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_ALM, 0);
  settle(in, 0, NO_ALM, 0);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 1, 9);
  f.rec.expect(1, QUAL_EVENT, 130, 1, 2);
}

void test_start_armed_with_violated_zone_zone_first() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_ALM, 0);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  settle(in, 1, NO_ALM, 0);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 1, 9);
  f.rec.expect(1, QUAL_EVENT, 130, 1, 2);
}

// Ключ на EOL2 в обрыве при старте: 371, события 409 нет, раздел не на охране.
void test_arm_key_open_at_start_no_arm_event() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::EOL2, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, 3300, 0);
  TEST_ASSERT_FALSE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 371, 3, 9);
}

void test_violated_zone_alarms_at_arming() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);  // первое значение: снят, E409
  settle(in, 0, NO_ALM, 0);  // нарушена до взятия
  TEST_ASSERT_EQUAL(1, f.rec.n);
  settle(in, 1, NO_ALM, 1000);
  TEST_ASSERT_EQUAL(3, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 409, 1, 9);
  f.rec.expect(1, QUAL_RESTORE, 409, 1, 9);
  f.rec.expect(2, QUAL_EVENT, 130, 1, 2);
  settle(in, 0, NO_NORM, 2000);
  f.rec.expect(3, QUAL_RESTORE, 130, 1, 2);
}

void test_partition_without_key_always_armed() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 5);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  TEST_ASSERT_TRUE(in.armed(5));
  TEST_ASSERT_FALSE(in.armed(1));
  settle(in, 0, NO_NORM, 0);
  settle(in, 0, NO_ALM, 1000);
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 130, 5, 2);
}

void test_off_input_silent() {
  Fix f;
  Inputs in(f.cfg, f.rec);
  for (uint32_t t = 0; t < 3000; t += 100) in.sample(0, (t / 100) % 2 ? 0 : 3300, t);
  settle(in, 0, 0, 5000);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  TEST_ASSERT_EQUAL(Loop::Normal, in.state(0));
  in.sample(INPUT_COUNT, 0, 0);  // вне диапазона — без последствий
  TEST_ASSERT_EQUAL(Loop::Normal, in.state(INPUT_COUNT));
  TEST_ASSERT_EQUAL(0, codeFor(f.cfg[0]));
}

void test_time_wraparound() {
  Fix f;
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 5, 1);
  Inputs in(f.cfg, f.rec);
  uint32_t t = 0xFFFFFF00u;
  settle(in, 0, NO_NORM, t);
  uint32_t a = 0xFFFFFFF0u;
  in.sample(0, NO_ALM, a);
  in.sample(0, NO_ALM, a + 299);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  in.sample(0, NO_ALM, a + 300);  // через ноль
  TEST_ASSERT_EQUAL(1, f.rec.n);
}

void test_code_for() {
  InputCfg c = mk(Purpose::Custom, Contact::NO, 1, 0);
  c.custom_code = 777;
  TEST_ASSERT_EQUAL(777, codeFor(c));
  const Purpose p[] = {Purpose::Burglary, Purpose::Panic, Purpose::Fire, Purpose::Tamper,
                       Purpose::Aux24, Purpose::Leak, Purpose::AcLoss, Purpose::ArmKey};
  const uint16_t code[] = {130, 120, 110, 137, 150, 154, 301, 409};
  for (int i = 0; i < 8; i++) {
    c.purpose = p[i];
    TEST_ASSERT_EQUAL(code[i], codeFor(c));
  }
}

void test_valid_input_cfg() {
  InputCfg c = mk(Purpose::Burglary, Contact::EOL, 10, 1);
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  TEST_ASSERT_TRUE(validInputCfg(1, c));
  TEST_ASSERT_FALSE(validInputCfg(2, c));
  TEST_ASSERT_FALSE(validInputCfg(4, c));
  c.contact = Contact::EOL2;
  TEST_ASSERT_FALSE(validInputCfg(6, c));
  c.contact = Contact::NO;
  TEST_ASSERT_TRUE(validInputCfg(6, c));
  c.zone = 0;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.zone = 1000;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.zone = 999;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c.part = 100;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.part = 99;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c.debounce_ms = 49;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.debounce_ms = 5001;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.debounce_ms = 5000;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c.min_interval_s = 3601;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.min_interval_s = 3600;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c.purpose = Purpose::Custom;
  c.custom_code = 99;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.custom_code = 1000;
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.custom_code = 100;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c.purpose = static_cast<Purpose>(10);
  TEST_ASSERT_FALSE(validInputCfg(0, c));
  c.purpose = Purpose::Off;
  c.zone = 0; c.debounce_ms = 0;
  TEST_ASSERT_TRUE(validInputCfg(0, c));
  c = mk(Purpose::Panic, Contact::NO, 1, 0);
  c.contact = static_cast<Contact>(4);
  TEST_ASSERT_FALSE(validInputCfg(0, c));
}

void test_sleep_deadline_and_fast_poll() {
  Fix f;
  // Все входы выключены — сроков нет.
  {
    Inputs off_in(f.cfg, f.rec);
    TEST_ASSERT_FALSE(off_in.needsFastPoll());
    TEST_ASSERT_EQUAL(UINT32_MAX, off_in.nextDeadlineMs(1000));
  }
  f.cfg[0] = mk(Purpose::Panic, Contact::NO, 1, 1, true, 10);
  Inputs in(f.cfg, f.rec);
  // До первого устойчивого значения — нужен частый опрос.
  TEST_ASSERT_TRUE(in.needsFastPoll());
  TEST_ASSERT_EQUAL(0, in.nextDeadlineMs(0));

  settle(in, 0, NO_NORM, 100);
  TEST_ASSERT_FALSE(in.needsFastPoll());
  TEST_ASSERT_EQUAL(UINT32_MAX, in.nextDeadlineMs(500));

  // Начался антидребезг тревоги — спать нельзя.
  in.sample(0, NO_ALM, 1000);
  TEST_ASSERT_TRUE(in.needsFastPoll());
  TEST_ASSERT_EQUAL(0, in.nextDeadlineMs(1100));

  // После фиксации тревоги: min_interval идёт, но отложенной тревоги нет -> UINT32_MAX.
  in.sample(0, NO_ALM, 1300);
  TEST_ASSERT_FALSE(in.needsFastPoll());
  TEST_ASSERT_EQUAL(UINT32_MAX, in.nextDeadlineMs(1400));

  // Восстановление и повторная тревога внутри min_interval=10 с -> отложенная тревога
  // ограничивает сон моментом 1300 + 10000 = 11300.
  settle(in, 0, NO_NORM, 2000);
  settle(in, 0, NO_ALM, 3000);
  TEST_ASSERT_FALSE(in.needsFastPoll());
  TEST_ASSERT_EQUAL(8000, in.nextDeadlineMs(3300));
  TEST_ASSERT_EQUAL(0, in.nextDeadlineMs(11300));
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_classify_table);
  RUN_TEST(test_debounce);
  RUN_TEST(test_debounce_glitch_cancels);
  RUN_TEST(test_alarm_and_restore_codes);
  RUN_TEST(test_restore_suppressed_when_disabled);
  RUN_TEST(test_min_interval);
  RUN_TEST(test_min_interval_deferred_alarm_emitted_at_expiry);
  RUN_TEST(test_min_interval_deferred_dropped_when_normal);
  RUN_TEST(test_min_interval_deferred_dropped_when_disarmed);
  RUN_TEST(test_min_interval_deferred_on_arming);
  RUN_TEST(test_min_interval_deferred_across_wrap);
  RUN_TEST(test_eol2_open_and_short_troubles);
  RUN_TEST(test_alarm_not_repeated_via_trouble);
  RUN_TEST(test_burglary_only_when_armed);
  RUN_TEST(test_arm_key_events_and_qualifiers);
  RUN_TEST(test_arm_key_first_value_reported);
  RUN_TEST(test_arm_key_first_value_disarmed_reported);
  RUN_TEST(test_arm_key_nc_high_level_is_armed);
  RUN_TEST(test_start_armed_with_violated_zone_key_first);
  RUN_TEST(test_start_armed_with_violated_zone_zone_first);
  RUN_TEST(test_arm_key_open_at_start_no_arm_event);
  RUN_TEST(test_violated_zone_alarms_at_arming);
  RUN_TEST(test_partition_without_key_always_armed);
  RUN_TEST(test_off_input_silent);
  RUN_TEST(test_time_wraparound);
  RUN_TEST(test_code_for);
  RUN_TEST(test_valid_input_cfg);
  RUN_TEST(test_sleep_deadline_and_fast_poll);
  return UNITY_END();
}
