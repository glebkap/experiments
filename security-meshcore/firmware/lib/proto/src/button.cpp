#include "button.h"

namespace sm {

ButtonEvent Button::poll(bool raw_pressed, uint32_t now_ms) {
  if (raw_pressed != raw_) {
    raw_ = raw_pressed;
    change_ms_ = now_ms;
  } else if (raw_ != stable_ && (uint32_t)(now_ms - change_ms_) >= kDebounceMs) {
    stable_ = raw_;
    if (stable_) {
      down_ms_ = now_ms;
      hold_fired_ = false;
    } else {
      if (hold_fired_) {
        hold_fired_ = false;
        pending_click_ = false;
        return ButtonEvent::None;
      }
      uint32_t dur = (uint32_t)(now_ms - down_ms_);
      if (dur < kShortMaxMs) {
        if (pending_click_) {
          pending_click_ = false;
          return ButtonEvent::Double;
        }
        pending_click_ = true;
        click_up_ms_ = now_ms;
        return ButtonEvent::None;
      }
      // Отпускание после начала удержания, но раньше 3 с — отмена без клика.
      pending_click_ = false;
      return ButtonEvent::None;
    }
  }

  if (stable_ && !hold_fired_) {
    if ((uint32_t)(now_ms - down_ms_) >= kHoldFireMs) {
      hold_fired_ = true;
      pending_click_ = false;
      return ButtonEvent::LongHold;
    }
    return ButtonEvent::None;
  }

  if (!stable_ && pending_click_ && (uint32_t)(now_ms - click_up_ms_) >= kDoubleGapMs) {
    pending_click_ = false;
    return ButtonEvent::Short;
  }

  return ButtonEvent::None;
}

bool Button::holding(uint32_t now_ms) const {
  return stable_ && !hold_fired_ && (uint32_t)(now_ms - down_ms_) >= kHoldShowMs;
}

uint8_t Button::holdPercent(uint32_t now_ms) const {
  if (!holding(now_ms)) return 0;
  uint32_t el = (uint32_t)(now_ms - down_ms_);
  if (el >= kHoldFireMs) return 100;
  uint32_t span = kHoldFireMs - kHoldShowMs;
  return (uint8_t)(((el - kHoldShowMs) * 100u) / span);
}

}  // namespace sm
