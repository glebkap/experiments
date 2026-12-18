#include "usb_lines.h"

#include <Arduino.h>
#include <cfgproto.h>
#include <esp_log.h>
#include <monocypher.h>
#include <string.h>

namespace {
constexpr size_t kBytesPerPoll = 256;   // не задерживать цикл на длинной строке
constexpr uint32_t kLineIdleMs = 5000;  // обрыв недописанной строки — стереть буфер (может нести секрет)
constexpr uint32_t kDefaultTxTimeoutMs = 20;
}

void UsbLines::begin() {
  esp_log_level_set("*", ESP_LOG_NONE);   // порт несёт только протокол: журнал ESP-IDF молчит
  // Буферы больше строки запроса: цикл может быть занят записью во flash.
  Serial.setRxBufferSize(sm::kCfgMaxLine + 512);
  Serial.setTxBufferSize(2048);
  Serial.setTxTimeoutMs(kDefaultTxTimeoutMs);
  Serial.begin(115200);
}

bool UsbLines::poll(char* line, size_t cap, size_t* n) {
  if (line == nullptr || n == nullptr) return false;
  if (done_ != nullptr) {
    crypto_wipe(done_, done_cap_);
    done_ = nullptr;
  }
  uint32_t now = millis();
  if ((len_ > 0 || over_ || saw_cr_ || bad_char_) && (uint32_t)(now - last_rx_ms_) >= kLineIdleMs) {
    if (len_ > 0) crypto_wipe(line, len_);
    len_ = 0;
    over_ = false;
    saw_cr_ = false;
    bad_char_ = false;
  }
  for (size_t i = 0; i < kBytesPerPoll; i++) {
    int c = Serial.read();
    if (c < 0) return false;
    last_rx_ms_ = now;
    if (c != '\n') {
      if (saw_cr_) {
        // '\r' в середине строки (не перед '\n'): отбросим как некорректный символ.
        bad_char_ = true;
        saw_cr_ = false;
      }
      if (c == '\r') {
        saw_cr_ = true;
        continue;
      }
      if (c == 0) {
        bad_char_ = true;
        continue;
      }
      if (len_ < cap) line[len_++] = (char)c;
      else over_ = true;
      continue;
    }
    size_t got = len_;
    if (over_) {
      got = (cap > sm::kCfgMaxLine ? cap : sm::kCfgMaxLine) + 1;
    } else if (bad_char_) {
      // Передаём заведомо негодный JSON, чтобы handleLine ответил bad_json.
      if (cap > 0) line[0] = '!';
      got = cap > 0 ? 1 : 0;
    }
    *n = got;
    len_ = 0;
    over_ = false;
    saw_cr_ = false;
    bad_char_ = false;
    done_ = line;
    done_cap_ = cap;
    return true;
  }
  return false;
}

void UsbLines::reply(const char* s) {
  if (s == nullptr) return;
  Serial.write((const uint8_t*)s, strlen(s));
  Serial.write((uint8_t)'\n');
}
