// Шифрующая обёртка поверх KvStore: XChaCha20-Poly1305 (Monocypher) с привязкой к имени ключа.
//
// Формат записи в нижележащем хранилище:
//   magic[4] ("SMK1") | nonce[24] | mac[16] | ciphertext[len]
// Дополнительные данные (AD): "SMK1:" || key — подмена записи одного ключа записью другого
// не проходит проверку имитовставки. На каждый put берётся новый случайный 24-байтный nonce.
// При уничтожении объекта ключ шифрования стирается (crypto_wipe).
// Незашифрованные записи при чтении отвергаются (возврат false).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ports.h"

namespace sm {

class SealingKv final : public KvStore {
 public:
  static constexpr size_t kKeyLen = 32;
  static constexpr size_t kMagicLen = 4;
  static constexpr size_t kNonceLen = 24;
  static constexpr size_t kMacLen = 16;
  static constexpr size_t kOverhead = kMagicLen + kNonceLen + kMacLen;   // 44 байта
  static constexpr size_t kMaxPlain = 512;

  // Копирует key (32 байта); хранит ссылки на inner и rng.
  SealingKv(KvStore& inner, Rng& rng, const uint8_t key[kKeyLen]);
  ~SealingKv();
  SealingKv(const SealingKv&) = delete;
  SealingKv& operator=(const SealingKv&) = delete;

  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override;
  bool put(const char* key, const uint8_t* buf, size_t len) override;
  bool del(const char* key) override;

 private:
  KvStore& inner_;
  Rng& rng_;
  uint8_t key_[kKeyLen];
};

}  // namespace sm
