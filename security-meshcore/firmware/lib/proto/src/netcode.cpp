#include "netcode.h"

#include <string.h>

namespace sm {

namespace {

constexpr size_t kNetBin = 43;      // 32 + 4 + 2 + 1 + 1 + 1 + crc16
constexpr size_t kSecretBin = 34;   // 32 + crc16
constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

// Кодирует n байт в base32 без «=»; возвращает число символов. out без NUL.
size_t b32Encode(const uint8_t* d, size_t n, char* out) {
  uint32_t acc = 0;
  int bits = 0;
  size_t o = 0;
  for (size_t i = 0; i < n; i++) {
    acc = (acc << 8) | d[i];
    bits += 8;
    while (bits >= 5) {
      out[o++] = kAlphabet[(acc >> (bits - 5)) & 31];
      bits -= 5;
    }
    acc &= (1u << bits) - 1;
  }
  if (bits > 0) out[o++] = kAlphabet[(acc << (5 - bits)) & 31];
  return o;
}

int b32Value(char ch) {
  if (ch >= 'A' && ch <= 'Z') return ch - 'A';
  if (ch >= 'a' && ch <= 'z') return ch - 'a';
  if (ch >= '2' && ch <= '7') return ch - '2' + 26;
  return -1;
}

bool isSpace(char ch) {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

char lower(char ch) { return (ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : ch; }

// Разбирает строку вида <prefix><base32> в ровно want байт.
// Пробелы по краям игнорируются, внутри тела пропускаются пробелы и '-'.
bool decodeString(const char* s, const char* prefix, uint8_t* out, size_t want) {
  if (s == nullptr) return false;
  while (isSpace(*s)) s++;
  size_t pl = strlen(prefix);
  for (size_t i = 0; i < pl; i++) {
    if (s[i] == 0 || lower(s[i]) != lower(prefix[i])) return false;
  }
  s += pl;

  size_t total = 0;
  uint32_t acc = 0;
  int bits = 0;
  for (; *s; s++) {
    char ch = *s;
    if (ch == '-' || ch == ' ') continue;
    if (isSpace(ch)) {
      // Пробельные символы допустимы только в конце строки.
      const char* t = s;
      while (isSpace(*t)) t++;
      if (*t != 0) return false;
      break;
    }
    int v = b32Value(ch);
    if (v < 0) return false;
    acc = (acc << 5) | (uint32_t)v;
    bits += 5;
    if (bits >= 8) {
      if (total >= want) return false;   // слишком длинно
      out[total++] = (uint8_t)(acc >> (bits - 8));
      bits -= 8;
      acc &= (1u << bits) - 1;
    }
  }
  if (total != want) return false;
  if (bits >= 5) return false;   // лишний символ после последнего байта
  return acc == 0;   // неиспользованные хвостовые биты должны быть нулевыми
}

void putLe16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
uint16_t getLe16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

bool fieldsValid(uint32_t freq_khz, uint16_t bw, uint8_t sf, uint8_t cr) {
  if (freq_khz < 150000 || freq_khz > 960000) return false;
  if (!(bw == 625 || bw == 1250 || bw == 2500 || bw == 5000)) return false;
  return sf >= 5 && sf <= 12 && cr >= 5 && cr <= 8;
}

// Пишет prefix + base32(bin) + NUL; 0, если не хватает места.
size_t emit(const char* prefix, const uint8_t* bin, size_t n, char* out, size_t cap) {
  if (out == nullptr) return 0;
  size_t pl = strlen(prefix);
  size_t body = (n * 8 + 4) / 5;
  if (cap < pl + body + 1) return 0;
  memcpy(out, prefix, pl);
  b32Encode(bin, n, out + pl);
  out[pl + body] = 0;
  return pl + body;
}

}  // namespace

uint16_t crc16Ccitt(const uint8_t* data, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < n; i++) {
    crc ^= (uint16_t)(data[i] << 8);
    for (int b = 0; b < 8; b++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  }
  return crc;
}

size_t formatNetCode(const NetCode& c, char* out, size_t cap) {
  if (!fieldsValid(c.freq_khz, c.bw_hz100, c.sf, c.cr)) return 0;
  uint8_t b[kNetBin];
  memcpy(b, c.base_pub, 32);
  for (int i = 0; i < 4; i++) b[32 + i] = (uint8_t)(c.freq_khz >> (8 * i));
  putLe16(b + 36, c.bw_hz100);
  b[38] = c.sf;
  b[39] = c.cr;
  b[40] = (uint8_t)c.tx_dbm;
  putLe16(b + 41, crc16Ccitt(b, 41));
  return emit("SMN1-", b, sizeof b, out, cap);
}

bool parseNetCode(const char* s, NetCode* out) {
  if (out == nullptr) return false;
  uint8_t b[kNetBin];
  if (!decodeString(s, "SMN1-", b, sizeof b)) return false;
  if (crc16Ccitt(b, 41) != getLe16(b + 41)) return false;
  uint32_t freq = (uint32_t)b[32] | ((uint32_t)b[33] << 8) | ((uint32_t)b[34] << 16) | ((uint32_t)b[35] << 24);
  uint16_t bw = getLe16(b + 36);
  if (!fieldsValid(freq, bw, b[38], b[39])) return false;
  memcpy(out->base_pub, b, 32);
  out->freq_khz = freq;
  out->bw_hz100 = bw;
  out->sf = b[38];
  out->cr = b[39];
  out->tx_dbm = (int8_t)b[40];
  return true;
}

size_t formatSecret(const uint8_t priv[32], char* out, size_t cap) {
  uint8_t b[kSecretBin];
  memcpy(b, priv, 32);
  putLe16(b + 32, crc16Ccitt(b, 32));
  size_t n = emit("SMS1-", b, sizeof b, out, cap);
  memset(b, 0, sizeof b);   // секрет не оставляем на стеке
  return n;
}

bool parseSecret(const char* s, uint8_t priv[32]) {
  if (priv == nullptr) return false;
  uint8_t b[kSecretBin];
  bool ok = decodeString(s, "SMS1-", b, sizeof b) && crc16Ccitt(b, 32) == getLe16(b + 32);
  if (ok) memcpy(priv, b, 32);
  memset(b, 0, sizeof b);
  return ok;
}

}  // namespace sm
