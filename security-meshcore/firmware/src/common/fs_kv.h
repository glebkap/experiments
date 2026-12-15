// Хранилище «ключ → байты» на LittleFS: файл на ключ в каталоге /kv.
// Ключ — 1–15 символов [a-z0-9_]. put атомарен: запись во временный файл и rename поверх.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ports.h"

class FsKv : public sm::KvStore {
 public:
  // Монтирует ФС; при неудаче монтирования (первый запуск) форматирует.
  bool begin();
  // Удаляет все ключи.
  bool wipe();

  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override;
  bool put(const char* key, const uint8_t* buf, size_t len) override;
  bool del(const char* key) override;
};
