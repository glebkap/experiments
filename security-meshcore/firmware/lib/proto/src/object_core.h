// Логика объектового прибора: входы, очередь событий, сеанс и расписание передач.
//
// Расписание. Попытка — плановая передача, ждущая ответа (HS1 или DATA); unanswered —
// число попыток после последнего ACK. Быстрый интервал 8 с + 0…2 с, редкий 60 с + 0…10 с.
// - Очередь пуста — передач нет, попытка не запланирована.
// - Попытка: HS1, если сеанса нет, он exhausted() или unanswered >= fast_retries,
//   иначе DATA с 8 самыми старыми событиями; затем ++unanswered. Следующая — через
//   быстрый интервал при unanswered <= fast_retries, иначе через редкий.
// - HS2: при непустой очереди сразу DATA (не попытка); следующая попытка — от «сейчас».
// - ACK: события до evno удаляются, unanswered = 0; если что-то осталось — сразу DATA
//   и следующая попытка через быстрый интервал. ACK, который из непустой очереди ничего не
//   удалил (повтор старого), меняет только время последней связи: ни передачи, ни нового
//   таймера. ACK с номером больше последнего выданного значит, что нумерация прибора отстала
//   от базового (запись очереди потеряна): очередь перенумеровывается с evno + 1
//   (EventQueue::resyncAfter) и уходит, как после обычного ACK.
// - Новое событие при пустой очереди отправляется в том же вызове. В редком режиме
//   оно приближает попытку к «сейчас, но не раньше 8 с после прошлой передачи».
// - NOSESS: сразу HS1, но не чаще раза в 60 с; unanswered не меняется.
// - Событие, которое отчёт не может нести, не ставится в очередь; такое же событие
//   во главе восстановленной очереди удаляется. DATA несёт самый длинный годный префикс.
// - begin(): восстановленная из flash очередь передаётся, даже если запись E305 не удалась
//   или E305 не ставится (queue_restart == false).
// Время — только беззнаковые разности uint32_t (переполнение millis() безопасно).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "events.h"
#include "inputs.h"
#include "ports.h"
#include "session.h"

namespace sm {

struct ObjectCfg {
  uint16_t object;
  uint8_t base_id = 1;   // ID целевой базовой станции в сети (0..255)
  uint16_t test_period_min;
  uint8_t fast_retries;
  uint16_t batt_low_mv;  // 0 — проверка батареи выключена
  uint16_t screen_s;     // 0 — всегда включён, 0xFFFF — выключен, иначе гаснет через N секунд
  InputCfg in[INPUT_COUNT];
};

// object 1–9999, test_period_min 1–1440, fast_retries 1–8, входы по validInputCfg.
bool validObjectCfg(const ObjectCfg& c);

struct ObjectStatus {
  bool link_ready;       // рабочий сеанс есть и unanswered < fast_retries
  uint32_t last_ack_ms;
  bool ever_acked;
  size_t queued;
  uint8_t unanswered;    // попыток без ответа с последнего ACK
  uint8_t last_retries;  // повторов (попыток - 1) до последнего ACK
  uint32_t last_ack_evno;
  uint32_t epoch;
  uint32_t attempts;     // монотонный счётчик попыток передачи (attempt)
};

// Снимок диагностических счётчиков объектового прибора (для экрана RF / DIAG и USB state).
struct ObjectDiag {
  bool sess_ready = false;
  bool handshaking = false;
  bool pending = false;
  uint32_t next_try_s = 0;        // секунд до следующей попытки (0 — нет или прямо сейчас)
  uint32_t tx_ok = 0;
  uint32_t tx_fail = 0;
  uint32_t hs1_sent = 0;
  uint32_t data_sent = 0;
  uint32_t hs2_ok = 0;
  uint32_t hs2_rx = 0;
  uint32_t hs2_id_miss = 0;
  uint32_t hs2_crypt_fail = 0;
  uint32_t ack_ok = 0;
  uint32_t nosess_rx = 0;
  uint32_t wrong_base_rx = 0;     // валидных HS2 от чужого base_id
  uint8_t last_wrong_base_id = 0;
  uint8_t unanswered = 0;
  uint8_t fast_retries = 0;
  size_t queued = 0;
};

class ObjectCore : private EventSink {
 public:
  enum class RxKind : uint8_t { Ignored, HandshakeDone, Ack, NoSession };

  static constexpr uint32_t kFastMs = 8000;
  static constexpr uint32_t kSlowMs = 60000;

  // Копирует cfg и ключи (cfg уже проверен); хранит ссылки на radio, rng, kv.
  // fast_ms — нижняя граница быстрого интервала повтора (для медленных профилей LoRa
  // больше kFastMs); приводится к [kFastMs, kSlowMs].
  ObjectCore(const ObjectCfg& cfg, const KeyPair& dev, const uint8_t base_pub[32], Radio& radio,
             Rng& rng, KvStore& kv, uint32_t fast_ms = kFastMs);
  ObjectCore(const ObjectCore&) = delete;
  ObjectCore& operator=(const ObjectCore&) = delete;

  // Запуск: событие E305 (раздел 0, зона 0), если queue_restart; false — запуск после
  // самоперезапуска ради повторной попытки радио (не новое событие для ЦО).
  void begin(uint32_t now_ms, bool queue_restart = true);
  void onSample(uint8_t idx, uint16_t mv, uint32_t now_ms);
  void onBattery(uint16_t mv, uint32_t now_ms);      // E302 при падении ниже порога, R302 при возврате выше порог+200 мВ
  void onButton(uint32_t now_ms);                    // E601
  // Ставит E601 (или возвращает evno уже стоящего E601) и возвращает его evno (0 — не влез/ошибка).
  uint32_t triggerManualTest(uint32_t now_ms);
  void onFrame(const uint8_t* f, size_t n, uint32_t now_ms);
  RxKind onFrameResult(const uint8_t* f, size_t n, uint32_t now_ms);
  void tick(uint32_t now_ms);
  ObjectStatus status() const;
  ObjectDiag diag(uint32_t now_ms) const;
  // Удаляет все события очереди (перед сменой номера объекта или сети), нумерация
  // сохраняется. false — запись не удалась, очередь прежняя.
  bool dropQueue();
  Loop inputState(uint8_t idx) const;
  // Раздел на охране (раздел без входа-ключа — всегда; ключ без первого значения — нет).
  bool armed(uint8_t part) const;
  // Через сколько мс ядру потребуется следующий вызов tick()/onSample(): 0 — спать нельзя
  // (идёт антидребезг, ожидается ответ HS2/ACK или срок уже наступил); > 0 — безопасно
  // усыпить радио и МК на это время (с пробуждением по изменению входов и кнопке).
  uint32_t nextWakeMs(uint32_t now_ms) const;
#ifdef UNIT_TEST
  void debugSetSessionCtr(uint32_t v) { sess_.debugSetCtr(v); }  // только для тестов
#endif

 private:
  void emit(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) override;
  bool emitChecked(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone);
  void service(uint32_t now);      // тест-таймер и наступившая попытка
  void attempt(uint32_t now);
  void sendHs1(uint32_t now);
  void sendData(uint32_t now);
  void dropBadHead();
  void transmit(const uint8_t* f, size_t n, uint32_t now);
  void arm(uint32_t now, uint32_t wait);
  void armNext(uint32_t now);      // по правилу быстрого/редкого интервала
  uint32_t jitter(uint32_t span);  // равномерно 0…span

  ObjectCfg cfg_;
  Radio& radio_;
  Rng& rng_;
  uint32_t fast_ms_;
  ObjectSession sess_;
  EventQueue q_;
  Inputs in_;

  uint32_t now_ = 0;          // время текущего вызова (для emit)
  bool begun_ = false;
  uint32_t test_from_ = 0;    // начало текущего периода теста

  bool pending_ = false;      // попытка запланирована
  uint32_t arm_ms_ = 0;       // попытка наступает при now - arm_ms_ >= wait_ms_
  uint32_t wait_ms_ = 0;
  uint8_t unanswered_ = 0;

  bool have_tx_ = false;
  uint32_t last_tx_ms_ = 0;
  bool have_nosess_ = false;
  uint32_t last_nosess_ms_ = 0;
  bool ever_acked_ = false;
  uint32_t last_ack_ms_ = 0;
  uint32_t last_ack_evno_ = 0;
  uint8_t last_retries_ = 0;
  uint32_t attempts_ = 0;
  uint32_t tx_ok_ = 0;
  uint32_t tx_fail_ = 0;
  uint32_t hs1_sent_ = 0;
  uint32_t data_sent_ = 0;

  uint16_t batt_mv_ = 0;
  bool batt_low_ = false;
};

}  // namespace sm
