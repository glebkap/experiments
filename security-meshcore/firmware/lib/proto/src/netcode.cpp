#include "netcode.h"

#include <monocypher.h>
#include <string.h>

namespace sm {

namespace {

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

// Разбирает строку вида <prefix><base32> в [min_want..max_want] байт.
// Пробелы по краям игнорируются, внутри тела пропускаются пробелы и '-'.
bool decodeStringRange(const char* s, const char* prefix, uint8_t* out,
                       size_t min_want, size_t max_want, size_t* out_len) {
  if (s == nullptr || out == nullptr || out_len == nullptr) return false;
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
      if (total >= max_want) return false;   // слишком длинно
      out[total++] = (uint8_t)(acc >> (bits - 8));
      bits -= 8;
      acc &= (1u << bits) - 1;
    }
  }
  if (total < min_want || total > max_want) return false;
  if (bits >= 5) return false;   // лишний символ после последнего байта
  if (acc != 0) return false;    // неиспользованные хвостовые биты должны быть нулевыми
  *out_len = total;
  return true;
}

bool decodeString(const char* s, const char* prefix, uint8_t* out, size_t want) {
  size_t got = 0;
  return decodeStringRange(s, prefix, out, want, want, &got) && got == want;
}

bool isRegionBodyChar(char ch) {
  return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
         (ch >= '0' && ch <= '9') || ch == '-' || ch == '_';
}

void putLe16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
uint16_t getLe16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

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

bool regionValid(const char* region) {
  if (region == nullptr) return false;
  if (region[0] == '\0') return true;
  if (region[0] != '#') return false;
  size_t len = 1;
  while (region[len] != '\0') {
    if (len >= kMaxRegionLen) return false;
    if (!isRegionBodyChar(region[len])) return false;
    len++;
  }
  return len >= 2;
}

bool normalizeRegion(const char* in, char out[kMaxRegionLen + 1]) {
  if (out == nullptr) return false;
  if (in == nullptr) {
    memset(out, 0, kMaxRegionLen + 1);
    return true;
  }
  while (isSpace(*in)) in++;
  size_t end = strlen(in);
  while (end > 0 && isSpace(in[end - 1])) end--;
  if (end == 0) {
    memset(out, 0, kMaxRegionLen + 1);
    return true;
  }
  char tmp[kMaxRegionLen + 1];
  memset(tmp, 0, sizeof tmp);
  size_t pos = 0;
  if (in[0] != '#') tmp[pos++] = '#';
  if (pos + end > kMaxRegionLen) return false;
  memcpy(tmp + pos, in, end);
  tmp[pos + end] = '\0';
  if (!regionValid(tmp)) return false;
  memcpy(out, tmp, sizeof tmp);
  return true;
}

bool netFieldsValid(const NetCode& c) {
  if (c.freq_khz < 150000 || c.freq_khz > 960000) return false;
  uint16_t bw = c.bw_hz100;
  if (!(bw == 625 || bw == 1250 || bw == 2500 || bw == 5000)) return false;
  if (c.sf < 5 || c.sf > 12 || c.cr < 5 || c.cr > 8) return false;
  if (c.path_hash_size < 1 || c.path_hash_size > 3) return false;
  // Защита от нетерминированного массива region.
  bool has_nul = false;
  for (size_t i = 0; i <= kMaxRegionLen; i++) {
    if (c.region[i] == '\0') {
      has_nul = true;
      break;
    }
  }
  return has_nul && regionValid(c.region);
}

size_t encodeNetBin(const NetCode& c, uint8_t* out, size_t cap) {
  if (out == nullptr || !netFieldsValid(c)) return 0;
  size_t rlen = strlen(c.region);
  size_t need = rlen == 0 ? kNetCodeBinLen : (41 + 1 + rlen + 2);
  if (cap < need) return 0;
  memcpy(out, c.base_pub, 32);
  for (int i = 0; i < 4; i++) out[32 + i] = (uint8_t)(c.freq_khz >> (8 * i));
  putLe16(out + 36, c.bw_hz100);
  out[38] = c.sf;
  out[39] = (uint8_t)((c.cr & 0x0F) | ((uint8_t)(c.path_hash_size - 1) << 6));
  out[40] = (uint8_t)c.tx_dbm;
  size_t crc_off = 41;
  if (rlen > 0) {
    out[41] = (uint8_t)rlen;
    memcpy(out + 42, c.region, rlen);
    crc_off = 42 + rlen;
  }
  putLe16(out + crc_off, crc16Ccitt(out, crc_off));
  return need;
}

bool encodeNetBin(const NetCode& c, uint8_t out[kNetCodeBinLen]) {
  if (out == nullptr || c.region[0] != '\0') return false;
  return encodeNetBin(c, out, kNetCodeBinLen) == kNetCodeBinLen;
}

bool decodeNetBin(const uint8_t* b, size_t len, NetCode* out) {
  if (b == nullptr || out == nullptr) return false;
  if (len != kNetCodeBinLen && (len < 46 || len > kNetCodeMaxBinLen)) return false;
  if ((b[39] & 0x30) != 0) return false;
  uint8_t ph_mode = (uint8_t)((b[39] >> 6) & 0x03);
  if (ph_mode > 2) return false;
  NetCode r{};
  memcpy(r.base_pub, b, 32);
  r.freq_khz = (uint32_t)b[32] | ((uint32_t)b[33] << 8) | ((uint32_t)b[34] << 16) | ((uint32_t)b[35] << 24);
  r.bw_hz100 = getLe16(b + 36);
  r.sf = b[38];
  r.cr = (uint8_t)(b[39] & 0x0F);
  r.path_hash_size = (uint8_t)(ph_mode + 1);
  r.tx_dbm = (int8_t)b[40];
  size_t crc_off = 41;
  if (len != kNetCodeBinLen) {
    uint8_t rlen = b[41];
    if (rlen < 2 || rlen > kMaxRegionLen || len != (size_t)(44 + rlen)) return false;
    memcpy(r.region, b + 42, rlen);
    r.region[rlen] = '\0';
    crc_off = 42 + rlen;
  }
  if (crc16Ccitt(b, crc_off) != getLe16(b + crc_off)) return false;
  if (!netFieldsValid(r)) return false;
  *out = r;
  return true;
}

size_t formatNetCode(const NetCode& c, char* out, size_t cap) {
  uint8_t b[kNetCodeMaxBinLen];
  size_t blen = encodeNetBin(c, b, sizeof b);
  if (blen == 0) return 0;
  return emit("SMN1-", b, blen, out, cap);
}

bool parseNetCode(const char* s, NetCode* out) {
  if (out == nullptr) return false;
  uint8_t b[kNetCodeMaxBinLen];
  size_t blen = 0;
  return decodeStringRange(s, "SMN1-", b, kNetCodeBinLen, sizeof b, &blen) &&
         decodeNetBin(b, blen, out);
}

size_t formatSecret(const uint8_t priv[32], char* out, size_t cap) {
  if (priv == nullptr) return 0;
  uint8_t b[kSecretBin];
  memcpy(b, priv, 32);
  putLe16(b + 32, crc16Ccitt(b, 32));
  size_t n = emit("SMS1-", b, sizeof b, out, cap);
  crypto_wipe(b, sizeof b);   // секрет не оставляем на стеке
  return n;
}

bool parseSecret(const char* s, uint8_t priv[32]) {
  if (priv == nullptr) return false;
  uint8_t b[kSecretBin];
  bool ok = decodeString(s, "SMS1-", b, sizeof b) && crc16Ccitt(b, 32) == getLe16(b + 32);
  if (ok) memcpy(priv, b, 32);
  crypto_wipe(b, sizeof b);
  return ok;
}

}  // namespace sm
