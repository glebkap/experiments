// Тесты модели OLED-экранов (ObjectUiController, BaseUiController, форматирование)
// и новой телеметрии ObjectCore / BaseCore / SurgardLink.
#include <unity.h>

#include <string.h>

#include "../support/fakes.h"
#include "../support/sim.h"
#include "base_core.h"
#include "object_core.h"
#include "ui_model.h"

using namespace sm;

void setUp() {}
void tearDown() {}

void test_battery_percent_curve() {
  TEST_ASSERT_EQUAL_UINT8(0, batteryPercent(2800));
  TEST_ASSERT_EQUAL_UINT8(0, batteryPercent(3000));
  TEST_ASSERT_EQUAL_UINT8(5, batteryPercent(3300));
  TEST_ASSERT_EQUAL_UINT8(50, batteryPercent(3750));
  uint8_t p392 = batteryPercent(3920);
  TEST_ASSERT_TRUE(p392 >= 74 && p392 <= 78);
  TEST_ASSERT_EQUAL_UINT8(100, batteryPercent(4200));
  TEST_ASSERT_EQUAL_UINT8(100, batteryPercent(4350));
}

void test_signal_bars_and_formatting() {
  TEST_ASSERT_EQUAL_UINT8(0, signalBars(false, -60));
  TEST_ASSERT_EQUAL_UINT8(5, signalBars(true, -80));
  TEST_ASSERT_EQUAL_UINT8(4, signalBars(true, -94));
  TEST_ASSERT_EQUAL_UINT8(3, signalBars(true, -100));
  TEST_ASSERT_EQUAL_UINT8(2, signalBars(true, -112));
  TEST_ASSERT_EQUAL_UINT8(1, signalBars(true, -121));

  char buf[16];
  formatAge(12, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("12s", buf);
  formatAge(125, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("2m", buf);
  formatAge(7200, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("2h", buf);
  formatAge(90000, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING(">24h", buf);

  formatSnr(75, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("+7.5", buf);
  formatSnr(-30, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("-3.0", buf);
  formatSnr(-5, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("-0.5", buf);
  formatSnr(0, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("+0.0", buf);

  TEST_ASSERT_EQUAL_STRING("Burglary", cidLabel(QUAL_EVENT, 130));
  TEST_ASSERT_EQUAL_STRING("Armed", cidLabel(QUAL_RESTORE, 409));
  TEST_ASSERT_EQUAL_STRING("Disarmed", cidLabel(QUAL_EVENT, 409));
  TEST_ASSERT_EQUAL_STRING("Manual test", cidLabel(QUAL_EVENT, 601));
  TEST_ASSERT_EQUAL_STRING("Loop open", cidLabel(QUAL_EVENT, 371));
  TEST_ASSERT_EQUAL_STRING("Loop short", cidLabel(QUAL_EVENT, 372));

  char fbuf[24];
  formatFreqMhz(868856, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("868.856MHz", fbuf);
  formatFreqMhz(869005, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("869.005MHz", fbuf);

  formatBwKhz(625, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("BW62.5k", fbuf);
  formatBwKhz(1250, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("BW125k", fbuf);
  formatBwKhz(5000, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("BW500k", fbuf);

  formatTxPower(14, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("14dBm (25mW)", fbuf);
  formatTxPower(28, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("28dBm (631mW)", fbuf);
  formatTxPower(-9, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("-9dBm (0.13mW)", fbuf);
  formatTxPower(0, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("0dBm (1mW)", fbuf);
  formatTxPower(30, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("30dBm", fbuf);

  uint8_t pub[32] = {0x07, 0xa3, 0x7c, 0xbc};
  formatNetId(pub, fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("Net:07a37cbc", fbuf);

  formatRegionShort("", fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("global (flood)", fbuf);
  formatRegionShort("#msk", fbuf, sizeof fbuf);
  TEST_ASSERT_EQUAL_STRING("#msk", fbuf);
  char short_reg[10];
  formatRegionShort("#very_long_region", short_reg, sizeof short_reg);
  TEST_ASSERT_EQUAL_STRING("#very_lo~", short_reg);
}

void test_object_ui_navigation_and_timeout() {
  ObjectUiController ui;
  ui.begin(60, 1000);
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_EQUAL(ObjectPage::Status, ui.page());

  // Short переключает Status -> Radio -> RfDiag -> Repeaters -> TxPower -> NetInfo -> Status
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 2000));
  TEST_ASSERT_EQUAL(ObjectPage::Radio, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 2250));
  TEST_ASSERT_EQUAL(ObjectPage::RfDiag, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 2500));
  TEST_ASSERT_EQUAL(ObjectPage::Repeaters, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 2600));
  TEST_ASSERT_EQUAL(ObjectPage::TxPower, ui.page());
  // На странице TxPower: Double переключает Manual/Auto, LongHold шагает dBm (не уходя со страницы)
  TEST_ASSERT_EQUAL(ObjectUiAction::ToggleTxPowerMode,
                    ui.handleButton(ButtonEvent::Double, true, 2650));
  TEST_ASSERT_EQUAL(ObjectPage::TxPower, ui.page());
  TEST_ASSERT_EQUAL(ObjectUiAction::StepTxPowerDbm,
                    ui.handleButton(ButtonEvent::LongHold, true, 2700));
  TEST_ASSERT_EQUAL(ObjectPage::TxPower, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 2800));
  TEST_ASSERT_EQUAL(ObjectPage::NetInfo, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 3000));
  TEST_ASSERT_EQUAL(ObjectPage::Status, ui.page());

  // Double открывает Diag1; Short листает Diag1 <-> Diag2; Double возвращает на Status
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Double, true, 4000));
  TEST_ASSERT_EQUAL(ObjectPage::Diag1, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 5000));
  TEST_ASSERT_EQUAL(ObjectPage::Diag2, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 6000));
  TEST_ASSERT_EQUAL(ObjectPage::Diag1, ui.page());
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Double, true, 7000));
  TEST_ASSERT_EQUAL(ObjectPage::Status, ui.page());

  // Автовыключение через 60 с и пробуждение на Status
  ui.onButton(ButtonEvent::Short, true, 8000);  // Radio
  TEST_ASSERT_EQUAL(ObjectPage::Radio, ui.page());
  ui.tick(true, 67999);
  TEST_ASSERT_TRUE(ui.isOn());
  ui.tick(true, 68000);
  TEST_ASSERT_FALSE(ui.isOn());
  TEST_ASSERT_EQUAL(ObjectPage::Status, ui.page());

  // Первое короткое при выключенном экране только включает его на Status
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::Short, true, 70000));
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_EQUAL(ObjectPage::Status, ui.page());

  // Удержание 3 с запрашивает запуск теста связи
  TEST_ASSERT_TRUE(ui.onButton(ButtonEvent::LongHold, true, 71000));
  TEST_ASSERT_EQUAL(ObjectPage::LinkTest, ui.page());
  // На ненастроенном приборе LongHold не запускает тест
  TEST_ASSERT_FALSE(ui.onButton(ButtonEvent::LongHold, false, 72000));
}

void test_object_link_test_flow_with_real_cores() {
  World w(1);
  ObjectCfg cfg{};
  cfg.object = 123;
  cfg.test_period_min = 30;
  cfg.fast_retries = 4;
  cfg.batt_low_mv = 3500;
  cfg.screen_s = 60;
  SimDevice& dev = w.addDevice(cfg, 42);
  TEST_ASSERT_TRUE(w.settle(15000));
  TEST_ASSERT_EQUAL(0u, dev.core->status().queued);
  TEST_ASSERT_TRUE(dev.core->status().ever_acked);

  ObjectUiController ui;
  ui.begin(60, w.now);
  TEST_ASSERT_TRUE(ui.onButton(ButtonEvent::LongHold, true, w.now));
  uint32_t start_att = dev.core->status().attempts;
  uint32_t evno = dev.core->triggerManualTest(w.now);
  TEST_ASSERT_TRUE(evno > 0);
  ui.startLinkTest(evno, dev.core->status().epoch, start_att, true, w.now);
  TEST_ASSERT_EQUAL(LinkTestState::Pending, ui.linkTest().state);

  // Доставляем E601 к базовому и получаем ACK
  w.run(2000);
  ui.updateLinkTest(dev.core->status(), true, -94, 4, 45000, w.now);
  TEST_ASSERT_EQUAL(LinkTestState::Success, ui.linkTest().state);
  TEST_ASSERT_EQUAL_INT16(-94, ui.linkTest().rssi);
  TEST_ASSERT_EQUAL_UINT8(1, ui.linkTest().attempt);
  TEST_ASSERT_EQUAL_UINT8(0, dev.core->status().last_retries);
}

void test_object_link_test_timeout_and_late_ack() {
  ObjectUiController ui;
  ui.begin(60, 1000);
  ui.onButton(ButtonEvent::LongHold, true, 1000);
  ui.startLinkTest(5, 77, 10, true, 1000);

  ObjectStatus st{};
  st.epoch = 77;
  st.attempts = 14;
  st.unanswered = 4;
  ui.updateLinkTest(st, false, 0, 4, 45000, 35000);
  TEST_ASSERT_EQUAL(LinkTestState::Timeout, ui.linkTest().state);
  TEST_ASSERT_EQUAL_UINT8(4, ui.linkTest().attempt);

  // Если позже всё-таки пришёл ACK, пока экран открыт — переходит в Success
  st.ever_acked = true;
  st.last_ack_evno = 5;
  st.last_ack_ms = 40000;
  ui.updateLinkTest(st, true, -108, 4, 45000, 40000);
  TEST_ASSERT_EQUAL(LinkTestState::Success, ui.linkTest().state);
  TEST_ASSERT_EQUAL_UINT32(39000, ui.linkTest().elapsed_ms);
  TEST_ASSERT_EQUAL_INT16(-108, ui.linkTest().rssi);
}

void test_base_ui_navigation_and_timeouts() {
  BaseUiController ui;
  ui.begin(1000);
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_EQUAL(BasePage::Status, ui.page());

  // Short: Status -> Stats -> NetInfo -> Status
  ui.onButton(ButtonEvent::Short, 3, 2000);
  TEST_ASSERT_EQUAL(BasePage::Stats, ui.page());
  ui.onButton(ButtonEvent::Short, 3, 2500);
  TEST_ASSERT_EQUAL(BasePage::NetInfo, ui.page());
  ui.onButton(ButtonEvent::Short, 3, 3000);
  TEST_ASSERT_EQUAL(BasePage::Status, ui.page());

  // Double: вход в Events, Short листает 0 -> 1 -> 2 -> 0, Double выходит
  ui.onButton(ButtonEvent::Double, 3, 4000);
  TEST_ASSERT_EQUAL(BasePage::Events, ui.page());
  TEST_ASSERT_EQUAL(0u, ui.eventIndex());
  ui.onButton(ButtonEvent::Short, 3, 5000);
  TEST_ASSERT_EQUAL(1u, ui.eventIndex());
  ui.onButton(ButtonEvent::Short, 3, 6000);
  TEST_ASSERT_EQUAL(2u, ui.eventIndex());
  ui.onButton(ButtonEvent::Short, 3, 7000);
  TEST_ASSERT_EQUAL(0u, ui.eventIndex());
  ui.onButton(ButtonEvent::Double, 3, 8000);
  TEST_ASSERT_EQUAL(BasePage::Status, ui.page());

  // LongHold: RF Monitor, таймаут 300 с -> экран остаётся включён, но приглушён на Status
  ui.onButton(ButtonEvent::LongHold, 3, 9000);
  TEST_ASSERT_EQUAL(BasePage::RfMonitor, ui.page());
  ui.tick(3, 9000 + 60000);
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_FALSE(ui.isDimmed());
  ui.tick(3, 9000 + 300000);
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_TRUE(ui.isDimmed());
  TEST_ASSERT_EQUAL(BasePage::Status, ui.page());

  // Сдвиг против выгорания в приглушённом режиме меняется раз в 5 мин
  uint32_t dim_t = 9000 + 300000;
  TEST_ASSERT_EQUAL_UINT8(0, ui.burnInShiftY(dim_t));
  TEST_ASSERT_EQUAL_UINT8(1, ui.burnInShiftY(dim_t + BaseUiController::kBurnInShiftMs));
  TEST_ASSERT_EQUAL_UINT8(2, ui.burnInShiftY(dim_t + 2 * BaseUiController::kBurnInShiftMs));
  TEST_ASSERT_EQUAL_UINT8(1, ui.burnInShiftY(dim_t + 3 * BaseUiController::kBurnInShiftMs));

  // Короткое нажатие из приглушения возвращает полную яркость на Status
  ui.onButton(ButtonEvent::Short, 3, dim_t + 400000);
  TEST_ASSERT_FALSE(ui.isDimmed());
  TEST_ASSERT_EQUAL(BasePage::Status, ui.page());
  TEST_ASSERT_EQUAL_UINT8(0, ui.burnInShiftY(dim_t + 400000));

  // Приглушение через 60 с на Status и пробуждение по удержанию
  ui.tick(3, dim_t + 460000);
  TEST_ASSERT_TRUE(ui.isDimmed());
  ui.onHoldProgress(true, dim_t + 465000);
  TEST_ASSERT_TRUE(ui.isOn());
  TEST_ASSERT_FALSE(ui.isDimmed());
}

void test_base_stats_24h_event_log_and_rf_monitor() {
  FakeRng key_rng{10}, base_rng{20}, dev_rng{30};
  uint8_t bpriv[32], dpriv[32];
  key_rng.fill(bpriv, 32);
  dev_rng.fill(dpriv, 32);
  KeyPair base_kp, dev_kp;
  keypairFromPriv(bpriv, &base_kp);
  keypairFromPriv(dpriv, &dev_kp);

  FakeRadio radio;
  MemKv kv;
  MemStream host;
  TEST_ASSERT_EQUAL(BaseCore::InitStore::Ok, BaseCore::initStore(kv));
  BaseCfg bcfg{1, 1};
  BaseCore base(bcfg, base_kp, radio, base_rng, kv, host);
  ObjectSession sess(dev_kp, base_kp.pub, dev_rng);

  uint32_t t = 1000;
  // Handshake с RSSI/SNR
  uint8_t f[kMaxFrame];
  size_t n = sess.startHandshake(f);
  base.onFrame(f, n, t, -94, 75);
  TEST_ASSERT_EQUAL(1u, base.rfLogCount());
  RfPacketEntry rfe{};
  TEST_ASSERT_TRUE(base.rfLogAt(0, &rfe));
  TEST_ASSERT_TRUE(rfe.is_hs1);
  TEST_ASSERT_EQUAL_UINT16(0, rfe.object);  // новый прибор
  TEST_ASSERT_EQUAL_INT16(-94, rfe.rssi);
  TEST_ASSERT_EQUAL_INT16(75, rfe.snr_db10);

  uint32_t dummy = 0;
  TEST_ASSERT_EQUAL(ObjectSession::Rx::HandshakeDone,
                    sess.onFrame(radio.sent.back().data(), radio.sent.back().size(), &dummy));

  // Отчёт из 2 событий
  Event evs[2] = {
      {1, QUAL_EVENT, 130, 1, 3},
      {2, QUAL_EVENT, 601, 0, 0},
  };
  uint8_t pt[REPORT_MAX_BYTES];
  size_t ptl = encodeReport(123, 3920, 42, evs, 2, pt);
  size_t fn = sess.sealData(pt, ptl, f);
  base.onFrame(f, fn, t + 100, -88, 90);

  TEST_ASSERT_EQUAL(1u, base.devices24h(t + 100));
  TEST_ASSERT_EQUAL(2u, base.eventLogCount());
  BaseEventView ev0{}, ev1{};
  TEST_ASSERT_TRUE(base.eventLogAt(0, &ev0));  // самое свежее — E601
  TEST_ASSERT_TRUE(base.eventLogAt(1, &ev1));  // предыдущее — E130 zone 3
  TEST_ASSERT_EQUAL_UINT16(123, ev1.object);
  TEST_ASSERT_EQUAL_UINT16(130, ev1.code);
  TEST_ASSERT_EQUAL_UINT16(3, ev1.zone);
  TEST_ASSERT_EQUAL_INT16(-88, ev1.rssi);
  TEST_ASSERT_FALSE(ev1.sc_acked);

  // Повтор того же отчёта -> 2 дубликата
  fn = sess.sealData(pt, ptl, f);
  base.onFrame(f, fn, t + 200, -90, 80);
  BaseStatsSnapshot st = base.stats24h(t + 200);
  TEST_ASSERT_EQUAL_UINT32(2, st.received);
  TEST_ASSERT_EQUAL_UINT32(2, st.duplicates);
  TEST_ASSERT_EQUAL_UINT32(0, st.sent_to_sc);

  // Выдача первого события в ЦО: сначала NAK (sc_error), затем ACK (sent_to_sc)
  base.tick(t + 300);  // heartbeat отправлен
  host.in.push_back(0x06);  // ACK на heartbeat -> SC OK
  base.tick(t + 400);  // отправлено событие 1 (E130)
  TEST_ASSERT_TRUE(base.scOk(t + 400));

  host.in.push_back(0x15);  // NAK -> sc_errors++
  base.tick(t + 500);
  st = base.stats24h(t + 500);
  TEST_ASSERT_EQUAL_UINT32(1, st.sc_errors);

  host.in.push_back(0x06);  // ACK на событие 1
  base.tick(t + 600);
  st = base.stats24h(t + 600);
  TEST_ASSERT_EQUAL_UINT32(1, st.sent_to_sc);
  TEST_ASSERT_TRUE(base.eventLogAt(1, &ev1));
  TEST_ASSERT_TRUE(ev1.sc_acked);
  TEST_ASSERT_TRUE(base.eventLogAt(0, &ev0));
  TEST_ASSERT_FALSE(ev0.sc_acked);  // второе ещё не подтверждено

  // Отказ радио
  base.noteRadioError(t + 700);
  TEST_ASSERT_EQUAL_UINT32(1, base.stats24h(t + 700).radio_errors);

  // Через 24 часа статистика и счётчик приборов за 24 ч обнуляются
  uint32_t after_24h = t + BaseCore::kDayMs + 1000;
  TEST_ASSERT_EQUAL(0u, base.devices24h(after_24h));
  st = base.stats24h(after_24h);
  TEST_ASSERT_EQUAL_UINT32(0, st.received);
  TEST_ASSERT_EQUAL_UINT32(0, st.duplicates);
  TEST_ASSERT_EQUAL_UINT32(0, st.sent_to_sc);
  TEST_ASSERT_EQUAL_UINT32(0, st.sc_errors);
  TEST_ASSERT_EQUAL_UINT32(0, st.radio_errors);
}

void test_object_health_diagnostics() {
  char buf[32];
  ObjectDiag od{};
  RadioDiag rd{};

  // 1. Отказ радио
  rd.radio_ok = false;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("ERR: RADIO FAULT", buf);

  // 2. Рабочий сеанс, пустая очередь
  rd.radio_ok = true;
  od.sess_ready = true;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("OK: Link active", buf);

  // 3. Ответила чужая базовая (другой base_id)
  od = ObjectDiag{};
  od.queued = 1;
  od.wrong_base_rx = 2;
  od.last_wrong_base_id = 11;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("WRONG BASE (saw B11)", buf);

  // 4. Высокий шум / глушение
  od = ObjectDiag{};
  od.queued = 1;
  rd.has_noise = true;
  rd.noise_dbm = -67;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("RF JAM / HIGH NOISE", buf);

  // 5. Пакеты бьются по CRC
  rd.noise_dbm = -105;
  rd.lora_crc_err = 5;
  rd.lora_rx_ok = 1;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("RF CRC ERR (noise)", buf);

  // 6. Глухо (эфир пустой)
  rd.lora_crc_err = 0;
  rd.lora_rx_ok = 0;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("NO RX (deaf/far)", buf);

  // 7. Эфир есть (чужие LoRa-пакеты видны), но нашего канала нет
  rd.lora_rx_ok = 4;
  rd.ch_rx = 0;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("NO BASE (net/key?)", buf);

  // 8. Пакеты канала приходят, но HS2 не принят
  rd.ch_rx = 3;
  formatObjectHealth(od, rd, buf, sizeof buf);
  TEST_ASSERT_EQUAL_STRING("NO HS2 (base/id?)", buf);

  // 9. Проверка счётчиков ObjectCore::diag на реальной связке с чужим base_id
  World w(1);
  ObjectCfg cfg{};
  cfg.object = 4203;
  cfg.base_id = 2;  // база в World имеет base_id=1, а объект ждёт 2
  cfg.test_period_min = 30;
  cfg.fast_retries = 4;
  cfg.batt_low_mv = 3500;
  cfg.screen_s = 60;
  SimDevice& dev = w.addDevice(cfg, 99);
  w.run(2000);
  ObjectDiag d = dev.core->diag(w.now);
  TEST_ASSERT_FALSE(d.sess_ready);
  TEST_ASSERT_TRUE(d.hs1_sent >= 1);
  TEST_ASSERT_EQUAL_UINT32(0, d.hs2_ok);
  TEST_ASSERT_TRUE(d.wrong_base_rx >= 1);
  TEST_ASSERT_EQUAL_UINT8(1, d.last_wrong_base_id);
}

void test_repeater_table_and_auto_tx_power() {
  RepeaterTable rt;
  TEST_ASSERT_EQUAL_UINT32(0, (uint32_t)rt.count());

  const uint8_t h1[2] = {0x2B, 0xB3};
  const uint8_t h2[2] = {0x2D, 0x28};
  const uint8_t h3[2] = {0x9A, 0x97};
  rt.note(h2, 2, -87, 13, 1000, nullptr);
  rt.note(h1, 2, -60, 120, 2000, nullptr);
  rt.note(h3, 2, -75, 50, 3000, "SPB-North");
  // Обновление существующего ретранслятора именем из ADVERT не создаёт дубликат
  rt.note(h1, 2, -58, 125, 4000, "SPB-West");
  TEST_ASSERT_EQUAL_UINT32(3, (uint32_t)rt.count());

  RepeaterEntry snap[4];
  size_t n = rt.snapshot(snap, 4);
  TEST_ASSERT_EQUAL_UINT32(3, (uint32_t)n);
  // Отсортировано по RSSI: -58, -75, -87
  TEST_ASSERT_EQUAL_INT16(-58, snap[0].rssi);
  TEST_ASSERT_EQUAL_STRING("SPB-West", snap[0].name);
  TEST_ASSERT_EQUAL_UINT32(2, snap[0].packets);
  TEST_ASSERT_EQUAL_INT16(-75, snap[1].rssi);
  TEST_ASSERT_EQUAL_INT16(-87, snap[2].rssi);

  // AutoTxPower: старт на min(max, 14), рост при повторах до cap, снижение при серии чистых ACK
  AutoTxPower ap;
  ap.begin(26);
  TEST_ASSERT_EQUAL_INT8(14, ap.currentDbm());
  TEST_ASSERT_TRUE(ap.onRetry(2));
  TEST_ASSERT_EQUAL_INT8(18, ap.currentDbm());
  TEST_ASSERT_TRUE(ap.onRetry(3));
  TEST_ASSERT_EQUAL_INT8(22, ap.currentDbm());
  TEST_ASSERT_TRUE(ap.onRetry(4));
  TEST_ASSERT_EQUAL_INT8(26, ap.currentDbm());
  TEST_ASSERT_FALSE(ap.onRetry(5));  // упёрлись в cap=26

  // 3 чистых ACK с хорошим запасом -> снижение на 2 дБ
  TEST_ASSERT_FALSE(ap.onSuccess(-65, 100, 0));
  TEST_ASSERT_FALSE(ap.onSuccess(-65, 100, 0));
  TEST_ASSERT_TRUE(ap.onSuccess(-65, 100, 0));
  TEST_ASSERT_EQUAL_INT8(24, ap.currentDbm());

  // Слабый сигнал -> шаг вверх
  TEST_ASSERT_TRUE(ap.onSuccess(-110, -40, 0));
  TEST_ASSERT_EQUAL_INT8(26, ap.currentDbm());

  // Ручные шаги по кругу
  TEST_ASSERT_EQUAL_INT8(18, nextManualTxDbm(14));
  TEST_ASSERT_EQUAL_INT8(28, nextManualTxDbm(26));
  TEST_ASSERT_EQUAL_INT8(2, nextManualTxDbm(28));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_battery_percent_curve);
  RUN_TEST(test_signal_bars_and_formatting);
  RUN_TEST(test_object_ui_navigation_and_timeout);
  RUN_TEST(test_object_link_test_flow_with_real_cores);
  RUN_TEST(test_object_link_test_timeout_and_late_ack);
  RUN_TEST(test_object_health_diagnostics);
  RUN_TEST(test_repeater_table_and_auto_tx_power);
  RUN_TEST(test_base_ui_navigation_and_timeouts);
  RUN_TEST(test_base_stats_24h_event_log_and_rf_monitor);
  return UNITY_END();
}
