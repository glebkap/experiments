// Строки «код сети» (SMN1-…) и «секретный ключ сети» (SMS1-…): base32 + CRC16.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace sm {

struct NetCode {
  uint8_t base_pub[32];
  uint32_t freq_khz;   // 150000..960000
  uint16_t bw_hz100;   // 625, 1250, 2500, 5000
  uint8_t sf;          // 5..12
  uint8_t cr;          // 5..8
  int8_t tx_dbm;       // без ограничений
};

// Двоичное тело кода сети (оно же запись во flash прибора):
// base_pub 32 | freq_khz LE32 | bw_hz100 LE16 | sf | cr | tx_dbm | CRC-16 LE по байтам 0..40.
constexpr size_t kNetCodeBinLen = 43;

// Размеры результата без NUL: префикс (5) + base32 тела.
constexpr size_t kNetCodeStrLen = 5 + 69;   // 43 байта -> 69 символов
constexpr size_t kSecretStrLen = 5 + 55;    // 34 байта -> 55 символов

// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, без отражения, xorout 0).
uint16_t crc16Ccitt(const uint8_t* data, size_t n);

// Поля частоты, полосы, SF и CR в допустимых границах.
bool netFieldsValid(const NetCode& c);

// false, если поля вне границ; при false out не меняется.
bool encodeNetBin(const NetCode& c, uint8_t out[kNetCodeBinLen]);
// false при длине не kNetCodeBinLen, неверной CRC или полях вне границ; при false out не меняется.
bool decodeNetBin(const uint8_t* b, size_t len, NetCode* out);

// Возвращают длину строки без NUL; 0, если cap мал или поля вне допустимых границ.
size_t formatNetCode(const NetCode& c, char* out, size_t cap);
size_t formatSecret(const uint8_t priv[32], char* out, size_t cap);

// false при любой ошибке; при false out не меняется.
bool parseNetCode(const char* s, NetCode* out);
bool parseSecret(const char* s, uint8_t priv[32]);

}  // namespace sm
