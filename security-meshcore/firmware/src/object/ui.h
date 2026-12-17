// Экран OLED 128×64 (SSD1306, I2C 0x3C, питание Vext).
// Настроенный прибор: номер объекта, семь значков входов, «связь: N с назад» или «связь: нет»
// («радио: отказ», если модуль радио не запустился), число событий в очереди. В верхней строке справа:
// ключей взятия нет — ничего; один — «взят» или «снят»; несколько — «взят K/N» (K из N разделов-ключей на охране).
// Ненастроенный: «не настроен».
// Кадр рисуется в буфер; за вызов loop() передаётся не больше одной изменившейся страницы
// (128 байт, ~3 мс), чтобы не задерживать цикл.
#pragma once

#include <inputs.h>
#include <stddef.h>
#include <stdint.h>

struct UiView {
  bool configured;
  uint16_t object;
  sm::Loop in[sm::INPUT_COUNT];
  bool off[sm::INPUT_COUNT];   // назначение off: только номер входа
  bool ever_acked;
  uint32_t ack_age_s;
  size_t queued;
  bool radio_ok;               // модуль радио запустился
  uint8_t keys;                // входов arm_key
  uint8_t keys_armed;          // сколько из их разделов на охране
};

class Ui {
 public:
  // false — экран не ответил (прибор работает и без него).
  bool begin(uint16_t screen_s, uint32_t now_ms);
  // Нажатие кнопки: включает экран. true — экран уже был включён (нажатие — для прибора).
  bool press(uint32_t now_ms);
  bool isOn() const { return ok_ && on_; }
  void loop(uint32_t now_ms, const UiView& v);

 private:
  void compose(const UiView& v);
  void power(bool on);
  void sendPage(uint8_t page);

  bool ok_ = false;
  bool on_ = false;
  uint16_t screen_s_ = 0;
  uint32_t wake_ms_ = 0;
  bool drawn_ = false;
  uint32_t draw_ms_ = 0;
  uint8_t shadow_[128 * 64 / 8] = {};   // что уже на экране
  uint8_t dirty_ = 0;                   // страницы, отличающиеся от shadow_
};
