#include "ui.h"

#include <Adafruit_SSD1306.h>
#include <Arduino.h>
#include <Wire.h>
#include <stdio.h>
#include <string.h>

namespace {

constexpr uint8_t kAddr = 0x3C;
constexpr int kW = 128;
constexpr int kH = 64;
constexpr uint32_t kRedrawMs = 200;
constexpr uint16_t kAlwaysOff = 0xFFFF;
constexpr uint16_t kUnconfiguredScreenS = 60;

// Шина 400 кГц и после команд библиотеки: страницы передаём сами.
Adafruit_SSD1306 oled(kW, kH, &Wire, PIN_OLED_RESET, 400000UL, 400000UL);

// Строчные буквы кириллицы 5×8 по столбцам (бит 0 — верхняя строка), как шрифт Adafruit GFX.
// Буквы, совпадающие с латинскими (а, е, о, р, с), берутся из него.
struct Glyph {
  uint16_t cp;
  uint8_t col[5];
};
const Glyph kCyr[] = {
    {0x0431, {0x3E, 0x45, 0x45, 0x45, 0x39}},   // б
    {0x0432, {0x7C, 0x54, 0x54, 0x54, 0x28}},   // в
    {0x0434, {0xC0, 0x7C, 0x44, 0x7C, 0xC0}},   // д
    {0x0437, {0x28, 0x44, 0x54, 0x54, 0x28}},   // з
    {0x0438, {0x7C, 0x20, 0x10, 0x08, 0x7C}},   // и
    {0x043A, {0x7C, 0x10, 0x28, 0x44, 0x00}},   // к
    {0x043D, {0x7C, 0x10, 0x10, 0x10, 0x7C}},   // н
    {0x0442, {0x04, 0x04, 0x7C, 0x04, 0x04}},   // т
    {0x0447, {0x0C, 0x10, 0x10, 0x10, 0x7C}},   // ч
    {0x044A, {0x04, 0x7C, 0x50, 0x50, 0x20}},   // ъ
    {0x044C, {0x7C, 0x50, 0x50, 0x50, 0x20}},   // ь
    {0x044F, {0x48, 0x34, 0x14, 0x14, 0x7C}},   // я
};
const struct {
  uint16_t cp;
  char latin;
} kSame[] = {{0x0430, 'a'}, {0x0435, 'e'}, {0x043E, 'o'}, {0x0440, 'p'}, {0x0441, 'c'}};

// Строка UTF-8 (ASCII и строчная кириллица из таблиц) с позиции x; шаг 6 точек.
void text(int x, int y, const char* s) {
  while (*s) {
    uint8_t b = (uint8_t)*s++;
    uint16_t cp = b;
    if ((b & 0xE0) == 0xC0 && (*s & 0xC0) == 0x80) cp = (uint16_t)(((b & 0x1F) << 6) | (*s++ & 0x3F));
    if (cp < 0x80) {
      oled.drawChar(x, y, (char)cp, SSD1306_WHITE, SSD1306_BLACK, 1);
    } else {
      for (const auto& g : kSame)
        if (g.cp == cp) oled.drawChar(x, y, g.latin, SSD1306_WHITE, SSD1306_BLACK, 1);
      for (const Glyph& g : kCyr) {
        if (g.cp != cp) continue;
        for (int i = 0; i < 5; i++)
          for (int j = 0; j < 8; j++)
            if (g.col[i] & (1 << j)) oled.drawPixel(x + i, y + j, SSD1306_WHITE);
      }
    }
    x += 6;
  }
}

// Значок входа idx (15×15): норма — рамка, тревога — залит, обрыв — пунктир,
// короткое замыкание — рамка с крестом, вход off — только номер.
void icon(int x, int y, uint8_t idx, sm::Loop st, bool off) {
  const int s = 15;
  char d = (char)('1' + idx);
  if (off) {
    oled.drawChar(x + 5, y + 4, d, SSD1306_WHITE, SSD1306_BLACK, 1);
    return;
  }
  switch (st) {
    case sm::Loop::Normal:
      oled.drawRect(x, y, s, s, SSD1306_WHITE);
      oled.drawChar(x + 5, y + 4, d, SSD1306_WHITE, SSD1306_BLACK, 1);
      break;
    case sm::Loop::Alarm:
      oled.fillRect(x, y, s, s, SSD1306_WHITE);
      oled.drawChar(x + 5, y + 4, d, SSD1306_BLACK, SSD1306_WHITE, 1);
      break;
    case sm::Loop::Open:
      for (int k = 0; k < s; k += 2) {
        oled.drawPixel(x + k, y, SSD1306_WHITE);
        oled.drawPixel(x + k, y + s - 1, SSD1306_WHITE);
        oled.drawPixel(x, y + k, SSD1306_WHITE);
        oled.drawPixel(x + s - 1, y + k, SSD1306_WHITE);
      }
      oled.drawChar(x + 5, y + 4, d, SSD1306_WHITE, SSD1306_BLACK, 1);
      break;
    case sm::Loop::Short:
      oled.drawRect(x, y, s, s, SSD1306_WHITE);
      oled.drawLine(x, y, x + s - 1, y + s - 1, SSD1306_WHITE);
      oled.drawLine(x + s - 1, y, x, y + s - 1, SSD1306_WHITE);
      break;
  }
}

}  // namespace

bool Ui::begin(uint16_t screen_s, uint32_t now) {
  screen_s_ = screen_s;
  // Питание экрана (Vext) на плате стенда (V4.3) включается НИЗКИМ уровнем GPIO36, вопреки
  // PIN_VEXT_EN_ACTIVE=HIGH из флагов MeshCore: при высоком SDA/SCL лежат в нуле.
  pinMode(PIN_VEXT_EN, OUTPUT);
  if (screen_s_ == kAlwaysOff) {
    digitalWrite(PIN_VEXT_EN, HIGH);
    ok_ = false;
    on_ = false;
    return false;
  }
  digitalWrite(PIN_VEXT_EN, LOW);
  delay(50);
  pinMode(PIN_OLED_RESET, OUTPUT);   // сброс экрана; в сбросе он не отвечает на шине
  digitalWrite(PIN_OLED_RESET, LOW);
  delay(10);
  digitalWrite(PIN_OLED_RESET, HIGH);
  delay(10);
  // Сначала одна проба: без экрана каждая команда библиотеки ждала бы таймаута шины.
  Wire.beginTransmission(kAddr);
  ok_ = Wire.endTransmission() == 0 && oled.begin(SSD1306_SWITCHCAPVCC, kAddr, false, false);
  if (!ok_) {
    digitalWrite(PIN_VEXT_EN, HIGH);
    return false;
  }
  on_ = true;
  wake_ms_ = now;
  return true;
}

bool Ui::press(uint32_t now) {
  if (!ok_ || screen_s_ == kAlwaysOff) return true;   // экрана нет — нажатие сразу прибору
  wake_ms_ = now;
  if (on_) return true;
  power(true);
  return false;
}

void Ui::loop(uint32_t now, const UiView& v) {
  if (!ok_) return;
  uint32_t limit_s = v.configured ? screen_s_ : kUnconfiguredScreenS;
  if (on_ && limit_s != 0 && limit_s != kAlwaysOff && now - wake_ms_ >= limit_s * 1000u) power(false);
  if (!on_) return;
  if (!drawn_ || now - draw_ms_ >= kRedrawMs) {
    compose(v);
    const uint8_t* buf = oled.getBuffer();
    for (uint8_t p = 0; p < kH / 8; p++)
      if (!drawn_ || memcmp(buf + p * kW, shadow_ + p * kW, kW) != 0) dirty_ |= (uint8_t)(1u << p);
    drawn_ = true;
    draw_ms_ = now;
  }
  for (uint8_t p = 0; p < kH / 8; p++) {
    if (dirty_ & (1u << p)) {
      sendPage(p);
      dirty_ &= (uint8_t)~(1u << p);
      break;
    }
  }
}

void Ui::compose(const UiView& v) {
  char s[64];
  oled.clearDisplay();
  if (!v.configured) {
    text(31, 28, "не настроен");
    return;
  }
  snprintf(s, sizeof s, "объект %u", (unsigned)v.object);
  text(0, 0, s);
  // Справа в верхней строке (правый край 128, шаг 6): «взят»/«снят» — x = 104, «взят K/N» — x = 80;
  // «объект 9999» занимает x 0…65, наложения нет.
  if (v.keys == 1) {
    const char* k = v.keys_armed != 0 ? "взят" : "снят";
    text(kW - 4 * 6, 0, k);
  } else if (v.keys > 1) {
    snprintf(s, sizeof s, "взят %u/%u", (unsigned)v.keys_armed, (unsigned)v.keys);
    text(kW - 8 * 6, 0, s);
  }
  for (uint8_t i = 0; i < sm::INPUT_COUNT; i++) icon(1 + i * 18, 13, i, v.in[i], v.off[i]);
  if (!v.radio_ok) {
    snprintf(s, sizeof s, "радио: отказ");
  } else if (v.ever_acked) {
    unsigned long age = v.ack_age_s > 999999 ? 999999 : (unsigned long)v.ack_age_s;
    snprintf(s, sizeof s, "связь: %lu с назад", age);
  } else {
    snprintf(s, sizeof s, "связь: нет");
  }
  text(0, 36, s);
  snprintf(s, sizeof s, "очередь: %u", (unsigned)v.queued);
  text(0, 50, s);
}

void Ui::power(bool on) {
  if (on) {
    oled.ssd1306_command(SSD1306_CHARGEPUMP);
    oled.ssd1306_command(0x14);
    oled.ssd1306_command(SSD1306_DISPLAYON);
  } else {
    oled.ssd1306_command(SSD1306_DISPLAYOFF);
    oled.ssd1306_command(SSD1306_CHARGEPUMP);
    oled.ssd1306_command(0x10);
  }
  on_ = on;
}

void Ui::sendPage(uint8_t p) {
  const uint8_t* buf = oled.getBuffer() + p * kW;
  // Горизонтальная адресация (её ставит begin()): окно — столбцы 0–127, страница p.
  const uint8_t cmd[] = {0x00, 0x21, 0, kW - 1, 0x22, p, p};
  Wire.beginTransmission(kAddr);
  Wire.write(cmd, sizeof cmd);
  Wire.endTransmission();
  for (int off = 0; off < kW; off += 64) {
    Wire.beginTransmission(kAddr);
    Wire.write((uint8_t)0x40);
    Wire.write(buf + off, 64);
    Wire.endTransmission();
  }
  memcpy(shadow_ + p * kW, buf, kW);
}
