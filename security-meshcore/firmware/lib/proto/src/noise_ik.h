// Noise_IK_25519_ChaChaPoly_BLAKE2b (Noise rev. 34) и AEAD ChaCha20-Poly1305 (RFC 8439).
//   <- s
//   ...
//   -> e, es, s, ss
//   <- e, ee, se
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "ports.h"

namespace sm {

// Открытый ключ X25519 по закрытому; закрытый копируется в out->priv.
void keypairFromPriv(const uint8_t priv[32], KeyPair* out);

struct Ciphers {
  uint8_t i2r[32];   // инициатор -> ответчик
  uint8_t r2i[32];   // ответчик -> инициатор
};

// Рукопожатие IK. Порядок вызовов обязателен:
//   инициатор: initInitiator -> writeMsg1 -> readMsg2 -> split
//   ответчик:  initResponder -> readMsg1  -> writeMsg2 -> split
// Нарушение порядка — ошибка программиста: память не портится, но результат бессмыслен.
// Эфемерный закрытый ключ даёт вызывающий (случайный, новый на каждое рукопожатие).
// Входные и выходные буферы не должны перекрываться.
// split и неудача readMsg1/writeMsg1/writeMsg2 стирают секреты объекта (crypto_wipe);
// неудача readMsg2 состояние инициатора не портит (поддельный msg2 не рвёт знакомство).
class NoiseIK {
 public:
  NoiseIK();
  ~NoiseIK();
  NoiseIK(const NoiseIK&) = delete;
  NoiseIK& operator=(const NoiseIK&) = delete;

  void initInitiator(const KeyPair& s, const uint8_t rs_pub[32], const uint8_t e_priv[32],
                     const uint8_t* prologue, size_t plen);
  void initResponder(const KeyPair& s, const uint8_t e_priv[32], const uint8_t* prologue,
                     size_t plen);

  // Пишет в out (ёмкость >= 96 + n) и возвращает 96 + n;
  // 0, если rs_pub — точка малого порядка (нулевой DH).
  size_t writeMsg1(const uint8_t* payload, size_t n, uint8_t* out);
  // false при n < 96 и при любой ошибке проверки. При успехе: initiator_pub —
  // открытый ключ инициатора, payload (ёмкость >= n - 96) — данные, *plen = n - 96.
  bool readMsg1(const uint8_t* in, size_t n, uint8_t initiator_pub[32], uint8_t* payload,
                size_t* plen);
  // Пишет в out (ёмкость >= 48 + n) и возвращает 48 + n.
  size_t writeMsg2(const uint8_t* payload, size_t n, uint8_t* out);
  // false при n < 48 и при любой ошибке проверки. При успехе payload (ёмкость >= n - 48),
  // *plen = n - 48.
  bool readMsg2(const uint8_t* in, size_t n, uint8_t* payload, size_t* plen);
  // Ключи направлений; затем секреты рукопожатия стираются.
  void split(Ciphers* out);

  // Стереть всё состояние.
  void wipe();
  // Копирует состояние рукопожатия (для пробной проверки HS2 от нескольких базовых).
  void copyFrom(const NoiseIK& src);

 private:
  void init(const KeyPair& s, const uint8_t e_priv[32], const uint8_t* prologue, size_t plen);
  void mixHash(const uint8_t* data, size_t n);
  bool mixKeyDh(const uint8_t priv[32], const uint8_t pub[32]);
  void encryptAndHash(const uint8_t* pt, size_t n, uint8_t* out);
  bool decryptAndHash(const uint8_t* ct, size_t n, uint8_t* out);

  uint8_t ck_[64];
  uint8_t h_[64];
  uint8_t k_[32];
  uint64_t n_;
  KeyPair s_;
  KeyPair e_;
  uint8_t rs_[32];   // статический ключ собеседника
  uint8_t re_[32];   // эфемерный ключ собеседника
};

// ChaCha20-Poly1305 IETF, одноразовое число = 4 нулевых байта + nonce (u64 LE).
// out = шифротекст || метка (16), возвращает n + 16. out может совпадать с pt.
size_t aeadSeal(const uint8_t key[32], uint64_t nonce, const uint8_t* ad, size_t ad_len,
                const uint8_t* pt, size_t n, uint8_t* out);
// n — длина шифротекста с меткой. true и n - 16 байт в pt при успехе;
// false при n < 16 или неверной метке (pt тогда не записывается). pt может совпадать с ct.
bool aeadOpen(const uint8_t key[32], uint64_t nonce, const uint8_t* ad, size_t ad_len,
              const uint8_t* ct, size_t n, uint8_t* pt);

}  // namespace sm
