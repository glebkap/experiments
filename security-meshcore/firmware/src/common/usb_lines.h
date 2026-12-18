// Строки USB-протокола настройки поверх Serial (USB CDC).
#pragma once

#include <stddef.h>
#include <stdint.h>

class UsbLines {
 public:
  // После MeshTransport::begin() (см. mesh_transport.h): до этого Serial молчит.
  void begin();

  // Собирает байты в line[0..cap) до '\n' (стоящий перед ним '\r' отбрасывается).
  // true — строка готова, *n — её длина без перевода строки. Строка длиннее cap дочитывается
  // до конца и отдаётся с *n > max(cap, 2048): содержимое line тогда не годно, handleLine
  // ответит too_long по одной длине. Между вызовами передавать тот же буфер.
  // В начале следующего вызова буфер стирается (crypto_wipe): строка может нести секрет.
  bool poll(char* line, size_t cap, size_t* n);

  // Строка ответа и '\n'.
  void reply(const char* s);

 private:
  size_t len_ = 0;
  bool over_ = false;
  bool saw_cr_ = false;
  bool bad_char_ = false;
  uint32_t last_rx_ms_ = 0;
  char* done_ = nullptr;   // буфер отданной строки, ещё не стёртый
  size_t done_cap_ = 0;
};
