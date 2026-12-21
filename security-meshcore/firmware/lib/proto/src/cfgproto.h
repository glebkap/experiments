// USB-протокол настройки: одна строка JSON на запрос и на ответ (docs/protocol.md,
// «Настройка по USB»). Код времени настройки: ArduinoJson здесь пользуется кучей.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ArduinoJson.h>

#include "netcode.h"
#include "object_core.h"

namespace sm {

constexpr size_t kCfgMaxLine = 3072;   // длиннее — too_long без разбора

// Итог provisionBase: Store — ошибка записи (ответ store), NotEmpty — в хранилище очередь
// прежней настройки, ничего не записано (ответ not_empty).
enum class ProvisionResult : uint8_t { Ok, Store, NotEmpty };

struct SecurityStatus {
  bool flash_enc = false;   // аппаратное шифрование flash (SPI_BOOT_CRYPT_CNT)
  bool kv_enc = false;      // шифрование хранилища smkv аппаратным ключом (eFuse HMAC + SealingKv)
};

// Действия прошивки. Методы, не относящиеся к её виду, не вызываются.
struct CfgHandlers {
  virtual bool loadObject(ObjectCfg* c, NetCode* n) = 0;   // false — настроек нет (во flash)
  // Настройки — одна запись (сеть и cfg), одна запись в хранилище; false — ошибка записи
  // (что во flash после неё — неизвестно).
  virtual bool saveObject(const ObjectCfg& c, const NetCode& n) = 0;
  virtual bool runningObject(ObjectCfg* c, NetCode* n) = 0;   // false — ядро прибора не работает
  virtual void requestRestart() = 0;   // перезапуск прибора после отправки ответа
  virtual bool devicePub(uint8_t pub[32]) = 0;             // false — ключа прибора нет
  virtual bool ensureDeviceKey() = 0;                      // создаёт ключ, если его нет
  virtual void fillState(JsonObject out) = 0;              // поля ответа на state
  virtual bool eraseAll() = 0;
  virtual bool provisioned() = 0;
  virtual ProvisionResult provisionBase(const uint8_t priv[32], const NetCode& n, uint8_t rr,
                                        uint8_t line, uint8_t base_id) = 0;
  virtual size_t queuedEvents() = 0;   // недоставленные события в очереди прибора (во flash)
  virtual bool dropQueue() = 0;        // удаляет их, нумерация сохраняется; false — ошибка записи
  virtual SecurityStatus security() const { return SecurityStatus{}; }

 protected:
  ~CfgHandlers() = default;
};

// Обрабатывает запрос line[0..n) (NUL в конце не нужен). Пишет ответ — JSON-объект без
// перевода строки, с NUL — в out и возвращает его длину; 0, если ответ с NUL не влезает
// в cap (тогда в out ничего не пишется). Перевод строки добавляет вызывающий.
size_t handleLine(const char* line, size_t n, bool is_base, const char* ver, CfgHandlers& h,
                  char* out, size_t cap);

}  // namespace sm
