// Строки «код сети» (SMN1-…) и «секретный ключ сети» (SMS1-…): base32 + CRC16.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace sm {

// Максимальная длина канонического имени региона MeshCore ("#<имя>", как RegionEntry::name[31]).
constexpr size_t kMaxRegionLen = 30;

struct NetCode {
  uint8_t base_pub[32];
  uint32_t freq_khz;                     // 150000..960000
  uint16_t bw_hz100;                     // 625, 1250, 2500, 5000
  uint8_t sf;                            // 5..12
  uint8_t cr;                            // 5..8
  int8_t tx_dbm;                         // без ограничений
  uint8_t path_hash_size = 1;            // 1..3 байт хэша пути MeshCore (1 по умолчанию)
  char region[kMaxRegionLen + 1] = {};   // "" — без региона (unscoped flood), иначе "#<имя>"
};

// Двоичное тело кода сети (оно же запись во flash прибора):
// Байт 39 хранит cr (биты 0..3: 5..8) и режим хэша пути (биты 6..7: path_hash_size - 1 = 0..2;
// биты 4..5 всегда 0). При path_hash_size == 1 байт 39 совпадает с cr (полная обратная совместимость).
// Без региона (43 байта):
//   base_pub 32 | freq_khz LE32 | bw_hz100 LE16 | sf | cr_and_ph | tx_dbm | CRC-16 LE по байтам 0..40.
// С регионом (46..74 байта):
//   base_pub 32 | freq_khz LE32 | bw_hz100 LE16 | sf | cr_and_ph | tx_dbm |
//   region_len u8 (2..30) | region[region_len] | CRC-16 LE по байтам 0..(41+region_len).
constexpr size_t kNetCodeBinLen = 43;
constexpr size_t kNetCodeMaxBinLen = 41 + 1 + kMaxRegionLen + 2;   // 74 байта

// Размеры результата без NUL: префикс (5) + base32 тела.
constexpr size_t kNetCodeStrLen = 5 + 69;       // 43 байта -> 69 символов (без региона)
constexpr size_t kNetCodeMaxStrLen = 5 + 119;   // 74 байта -> 119 символов (с регионом)
constexpr size_t kSecretStrLen = 5 + 55;        // 34 байта -> 55 символов

// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, без отражения, xorout 0).
uint16_t crc16Ccitt(const uint8_t* data, size_t n);

// Проверка имени региона: "" (не задан) или "#<имя>" длиной 2..30 из [A-Za-z0-9_-].
bool regionValid(const char* region);
// Нормализует ввод (убирает пробелы по краям, добавляет '#' к непустому имени);
// при false out не меняется.
bool normalizeRegion(const char* in, char out[kMaxRegionLen + 1]);

// Поля частоты, полосы, SF, CR и региона в допустимых границах.
bool netFieldsValid(const NetCode& c);

// Кодирует NetCode без региона в ровно 43 байта; false, если поля вне границ или задан регион.
// При false out не меняется.
bool encodeNetBin(const NetCode& c, uint8_t out[kNetCodeBinLen]);
// Кодирует NetCode (с регионом или без) в out[0..cap); возвращает число байт (43 или 46..74),
// либо 0 при ошибке (out не меняется).
size_t encodeNetBin(const NetCode& c, uint8_t* out, size_t cap);
// false при неверной длине, неверной CRC или полях вне границ; при false out не меняется.
bool decodeNetBin(const uint8_t* b, size_t len, NetCode* out);

// Возвращают длину строки без NUL; 0, если cap мал или поля вне допустимых границ.
size_t formatNetCode(const NetCode& c, char* out, size_t cap);
size_t formatSecret(const uint8_t priv[32], char* out, size_t cap);

// false при любой ошибке; при false out не меняется.
bool parseNetCode(const char* s, NetCode* out);
bool parseSecret(const char* s, uint8_t priv[32]);

}  // namespace sm
