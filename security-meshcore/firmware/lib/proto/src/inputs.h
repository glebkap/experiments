// Входы шлейфов: классификация напряжения, антидребезг, события, взятие/снятие.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace sm {

enum class Purpose : uint8_t { Off, Burglary, Panic, Fire, Tamper, Aux24, Leak, AcLoss, ArmKey, Custom };
enum class Contact : uint8_t { NO, NC, EOL, EOL2 };
enum class Loop : uint8_t { Normal, Alarm, Open, Short };

struct InputCfg {
  Purpose purpose;
  Contact contact;
  uint16_t zone;
  uint8_t part;
  uint16_t debounce_ms;
  bool report_restore;
  uint16_t min_interval_s;
  uint16_t custom_code;
};

constexpr size_t LEGACY_INPUT_COUNT = 7;
constexpr size_t LEGACY_INPUT_COUNT_V4 = 14;
constexpr size_t INPUT_COUNT = 12;

// Состояние шлейфа по напряжению в мВ (пороги — docs/stand.md).
Loop classify(Contact c, uint16_t mv);

// Код Contact ID назначения: 130,120,110,137,150,154,301,409 или custom_code; 0 для Off.
uint16_t codeFor(const InputCfg& c);

struct EventSink {
  virtual void emit(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) = 0;
};

class Inputs {
 public:
  // Копирует конфигурации; проверку (validInputCfg) делает вызывающий.
  Inputs(const InputCfg cfg[INPUT_COUNT], EventSink& sink);

  // Очередной отсчёт напряжения входа idx; idx >= INPUT_COUNT игнорируется.
  void sample(uint8_t idx, uint16_t mv, uint32_t now_ms);

  // Обслуживание таймеров min_interval_s (истечение prev_ms и выдача отложенной тревоги).
  void tick(uint32_t now_ms);

  // Состояние после антидребезга (Normal до первого устойчивого значения и для Off).
  Loop state(uint8_t idx) const;

  // Раздел на охране. Раздел без входа ArmKey — всегда; с ArmKey — по его последнему изменению.
  bool armed(uint8_t part) const;

  // true, если активный вход ещё не получил первое устойчивое значение или идёт антидребезг
  // (нужен частый опрос, засыпать нельзя).
  bool needsFastPoll() const;

  // Через сколько мс входам потребуется следующий вызов sample(): 0 — сейчас (идёт антидребезг
  // или отложенная тревога созрела), UINT32_MAX — сроков нет (сон ограничен только внешними событиями).
  uint32_t nextDeadlineMs(uint32_t now_ms) const;

 private:
  struct St {
    bool have_stable;     // было ли первое устойчивое значение
    Loop deb;             // состояние после антидребезга
    bool cand_active;     // идёт отсчёт кандидата
    Loop cand;
    uint32_t cand_since;
    bool r_alarm, r_open, r_short;  // поднятые состояния
    bool have_prev;       // есть время предыдущей поднятой тревоги
    uint32_t prev_ms;
    bool deferred;        // тревога подавлена min_interval и ждёт его истечения
    bool key_known;       // ArmKey получил первое значение взят/снят (оно тоже выдаётся событием 409)
  };

  void commit(uint8_t idx, Loop v, uint32_t now);
  void raiseAlarm(uint8_t idx, uint32_t now);
  void arm(uint8_t part, uint32_t now);
  void out(uint8_t qual, uint16_t code, uint8_t idx);

  InputCfg cfg_[INPUT_COUNT];
  St st_[INPUT_COUNT];
  bool has_key_[256];
  bool part_armed_[256];
  EventSink& sink_;
};

// EOL/EOL2 только idx 0–1 (GPIO4, GPIO6); zone 1–999; part 0–99; debounce 50–5000; min_interval ≤ 3600;
// custom_code 100–999 для Custom. Вход Off допустим с любыми полями.
bool validInputCfg(uint8_t idx, const InputCfg& c);

}  // namespace sm
