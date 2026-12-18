#include "inputs.h"

#include <string.h>

#include "events.h"

namespace sm {

Loop classify(Contact c, uint16_t mv) {
  switch (c) {
    case Contact::NO:
      return mv >= 1650 ? Loop::Normal : Loop::Alarm;
    case Contact::NC:
      return mv < 1650 ? Loop::Normal : Loop::Alarm;
    case Contact::EOL:
      if (mv < 800) return Loop::Short;
      return mv < 2500 ? Loop::Normal : Loop::Alarm;
    case Contact::EOL2:
      if (mv < 800) return Loop::Short;
      if (mv < 1925) return Loop::Normal;
      return mv < 2750 ? Loop::Alarm : Loop::Open;
  }
  return Loop::Normal;
}

uint16_t codeFor(const InputCfg& c) {
  switch (c.purpose) {
    case Purpose::Off: return 0;
    case Purpose::Burglary: return 130;
    case Purpose::Panic: return 120;
    case Purpose::Fire: return 110;
    case Purpose::Tamper: return 137;
    case Purpose::Aux24: return 150;
    case Purpose::Leak: return 154;
    case Purpose::AcLoss: return 301;
    case Purpose::ArmKey: return 409;
    case Purpose::Custom: return c.custom_code;
  }
  return 0;
}

Inputs::Inputs(const InputCfg cfg[INPUT_COUNT], EventSink& sink) : sink_(sink) {
  memset(st_, 0, sizeof(st_));
  memset(has_key_, 0, sizeof(has_key_));
  memset(part_armed_, 0, sizeof(part_armed_));
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    cfg_[i] = cfg[i];
    st_[i].deb = Loop::Normal;
    st_[i].cand = Loop::Normal;
    if (cfg_[i].purpose == Purpose::ArmKey) has_key_[cfg_[i].part] = true;
  }
}

Loop Inputs::state(uint8_t idx) const {
  if (idx >= INPUT_COUNT || cfg_[idx].purpose == Purpose::Off) return Loop::Normal;
  return st_[idx].deb;
}

bool Inputs::armed(uint8_t part) const { return !has_key_[part] || part_armed_[part]; }

bool Inputs::needsFastPoll() const {
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    if (cfg_[i].purpose == Purpose::Off) continue;
    if (!st_[i].have_stable || st_[i].cand_active) return true;
  }
  return false;
}

uint32_t Inputs::nextDeadlineMs(uint32_t now_ms) const {
  if (needsFastPoll()) return 0;
  uint32_t best = UINT32_MAX;
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    if (cfg_[i].purpose == Purpose::Off) continue;
    const St& s = st_[i];
    if (!s.have_prev || !s.deferred) continue;
    uint32_t wait = static_cast<uint32_t>(cfg_[i].min_interval_s) * 1000u;
    uint32_t el = now_ms - s.prev_ms;
    uint32_t rem = el >= wait ? 0 : wait - el;
    if (rem < best) best = rem;
  }
  return best;
}

void Inputs::out(uint8_t qual, uint16_t code, uint8_t idx) {
  sink_.emit(qual, code, cfg_[idx].part, cfg_[idx].zone);
}

void Inputs::tick(uint32_t now_ms) {
  for (uint8_t i = 0; i < INPUT_COUNT; i++) {
    const InputCfg& c = cfg_[i];
    if (c.purpose == Purpose::Off) continue;
    St& s = st_[i];
    if (s.have_prev && now_ms - s.prev_ms >= static_cast<uint32_t>(c.min_interval_s) * 1000u) {
      s.have_prev = false;
      if (s.deferred) {
        s.deferred = false;
        if (s.deb == Loop::Alarm && !s.r_alarm && (c.purpose != Purpose::Burglary || armed(c.part)))
          raiseAlarm(i, now_ms);
      }
    }
  }
}

void Inputs::sample(uint8_t idx, uint16_t mv, uint32_t now_ms) {
  if (idx >= INPUT_COUNT) return;
  const InputCfg& c = cfg_[idx];
  if (c.purpose == Purpose::Off) return;
  St& s = st_[idx];

  // Забываем время прошлой тревоги по истечении интервала (устойчиво к переходу через 49 суток).
  // Подавленная за это время тревога выдаётся сейчас, если шлейф всё ещё в тревоге, тревога не
  // поднята и (для охранного) раздел на охране; иначе она пропадает (и восстановления не будет).
  if (s.have_prev && now_ms - s.prev_ms >= static_cast<uint32_t>(c.min_interval_s) * 1000u) {
    s.have_prev = false;
    if (s.deferred) {
      s.deferred = false;
      if (s.deb == Loop::Alarm && !s.r_alarm && (c.purpose != Purpose::Burglary || armed(c.part)))
        raiseAlarm(idx, now_ms);
    }
  }

  Loop v = classify(c.contact, mv);
  if (s.have_stable && v == s.deb) {
    s.cand_active = false;
    return;
  }
  if (!s.cand_active || s.cand != v) {
    s.cand = v;
    s.cand_since = now_ms;
    s.cand_active = true;
  }
  if (now_ms - s.cand_since >= c.debounce_ms) {
    s.cand_active = false;
    commit(idx, v, now_ms);
  }
}

void Inputs::commit(uint8_t idx, Loop v, uint32_t now) {
  const InputCfg& c = cfg_[idx];
  St& s = st_[idx];
  const bool key = c.purpose == Purpose::ArmKey;
  s.deb = v;
  s.have_stable = true;
  if (v != Loop::Alarm) s.deferred = false;

  switch (v) {
    case Loop::Normal:
      if (s.r_open) out(QUAL_RESTORE, 371, idx);
      if (s.r_short) out(QUAL_RESTORE, 372, idx);
      if (s.r_alarm && c.report_restore) out(QUAL_RESTORE, codeFor(c), idx);
      s.r_open = s.r_short = s.r_alarm = false;
      break;
    case Loop::Open:
      if (!s.r_open) {
        s.r_open = true;
        out(QUAL_EVENT, 371, idx);
      }
      break;
    case Loop::Short:
      if (!s.r_short) {
        s.r_short = true;
        out(QUAL_EVENT, 372, idx);
      }
      break;
    case Loop::Alarm:
      break;
  }

  if (key) {
    if (v != Loop::Alarm && v != Loop::Normal) return;
    const bool now_armed = v == Loop::Alarm;
    const bool was = part_armed_[c.part];
    const bool known = s.key_known;
    s.key_known = true;
    part_armed_[c.part] = now_armed;
    // Первое значение после старта — тоже событие: ЦО узнаёт состояние после перезапуска.
    if (!known || was != now_armed) out(now_armed ? QUAL_RESTORE : QUAL_EVENT, 409, idx);
    if (now_armed && !was) {
      arm(c.part, now);
    } else if (!now_armed && was) {
      for (uint8_t i = 0; i < INPUT_COUNT; i++)
        if (cfg_[i].purpose == Purpose::Burglary && cfg_[i].part == c.part) st_[i].deferred = false;
    }
    return;
  }

  if (v == Loop::Alarm) {
    if (c.purpose == Purpose::Burglary && !armed(c.part)) return;
    raiseAlarm(idx, now);
  }
}

void Inputs::raiseAlarm(uint8_t idx, uint32_t now) {
  const InputCfg& c = cfg_[idx];
  St& s = st_[idx];
  if (s.r_alarm) return;
  if (c.min_interval_s != 0) {
    if (s.have_prev && now - s.prev_ms < static_cast<uint32_t>(c.min_interval_s) * 1000u) {
      s.deferred = true;   // не теряется: выдаётся по истечении интервала (sample)
      return;
    }
    s.have_prev = true;
    s.prev_ms = now;
  }
  s.r_alarm = true;
  out(QUAL_EVENT, codeFor(c), idx);
}

// Раздел взят: нарушенные охранные шлейфы выдают тревогу сразу.
void Inputs::arm(uint8_t part, uint32_t now) {
  for (uint8_t i = 0; i < INPUT_COUNT; i++) {
    if (cfg_[i].purpose == Purpose::Burglary && cfg_[i].part == part && st_[i].have_stable &&
        st_[i].deb == Loop::Alarm)
      raiseAlarm(i, now);
  }
}

bool validInputCfg(uint8_t idx, const InputCfg& c) {
  if (idx >= INPUT_COUNT) return false;
  if (c.purpose > Purpose::Custom) return false;
  if (c.purpose == Purpose::Off) return true;
  if (c.contact > Contact::EOL2) return false;
  if ((c.contact == Contact::EOL || c.contact == Contact::EOL2) && idx > 3) return false;
  if (c.zone < 1 || c.zone > 999) return false;
  if (c.part > 99) return false;
  if (c.debounce_ms < 50 || c.debounce_ms > 5000) return false;
  if (c.min_interval_s > 3600) return false;
  if (c.purpose == Purpose::Custom && (c.custom_code < 100 || c.custom_code > 999)) return false;
  return true;
}

}  // namespace sm
