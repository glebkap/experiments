#include "usb_lines.h"

#include <Arduino.h>
#include <cfgproto.h>
#include <esp_log.h>
#include <monocypher.h>
#include <string.h>

namespace {
constexpr size_t kBytesPerPoll = 256;   // не задерживать цикл на длинной строке
}

void UsbLines::begin() {
  esp_log_level_set("*", ESP_LOG_NONE);   // порт несёт только протокол: журнал ESP-IDF молчит
  // Буферы больше строки запроса: цикл может быть занят записью во flash.
  Serial.setRxBufferSize(sm::kCfgMaxLine + 512);
  Serial.setTxBufferSize(2048);
  Serial.begin(115200);
}

bool UsbLines::poll(char* line, size_t cap, size_t* n) {
  if (done_ != nullptr) {
    crypto_wipe(done_, done_cap_);
    done_ = nullptr;
  }
  for (size_t i = 0; i < kBytesPerPoll; i++) {
    int c = Serial.read();
    if (c < 0) return false;
    if (c != '\n') {
      if (len_ < cap) line[len_++] = (char)c;
      else over_ = true;
      continue;
    }
    size_t got = len_;
    if (over_) got = (cap > sm::kCfgMaxLine ? cap : sm::kCfgMaxLine) + 1;
    else if (got > 0 && line[got - 1] == '\r') got--;
    *n = got;
    len_ = 0;
    over_ = false;
    done_ = line;
    done_cap_ = cap;
    return true;
  }
  return false;
}

void UsbLines::reply(const char* s) {
  Serial.write((const uint8_t*)s, strlen(s));
  Serial.write((uint8_t)'\n');
}
