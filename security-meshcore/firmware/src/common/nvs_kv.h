// Хранилище «ключ → байты» на ESP-IDF NVS: раздел "smkv" (partitions_sm.csv), пространство
// имён "sm", значение — blob. Ключ — 1–15 символов [a-z0-9_]; иной ключ — false, хранилище
// не трогается.
//
// Атомарность put: NVS при замене значения сначала пишет новую запись и только потом помечает
// старую стёртой, а при запуске (nvs_flash_init_partition) из двух записей одного ключа оставляет
// одну. put полагается на это: после пропадания питания значение — либо прежнее, либо новое.
//
// На платах с прожжённым eFuse HMAC_UP поверх NvsKv работает sm::SealingKv (XChaCha20-Poly1305).
// Класс ничего не пишет в USB-порт. Раздел "nvs" ядра не трогается.
#pragma once

#include <nvs.h>
#include <stddef.h>
#include <stdint.h>

#include "ports.h"

class NvsKv : public sm::KvStore {
 public:
  NvsKv() = default;
  ~NvsKv() { end(); }
  NvsKv(const NvsKv&) = delete;
  NvsKv& operator=(const NvsKv&) = delete;

  // nvs_flash_init_partition("smkv") и открытие пространства имён.
  // allow_erase == true разрешает авто-форматирование при NO_FREE_PAGES / NEW_VERSION_FOUND
  // (для базового передаётся false — без молчаливого стирания очереди и ключей).
  bool begin(bool allow_erase = false);
  // Закрывает дескриптор NVS (для kvbench и переинициализации).
  void end();
  // Физически стирает весь раздел "smkv" (nvs_flash_erase_partition) и открывает его заново,
  // чтобы закрытые ключи не оставались в секторах flash.
  bool wipe();

  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override;
  bool put(const char* key, const uint8_t* buf, size_t len) override;   // nvs_set_blob + nvs_commit
  bool del(const char* key) override;                                   // отсутствие ключа — не ошибка

 private:
  nvs_handle_t h_ = 0;
  bool open_ = false;
};
