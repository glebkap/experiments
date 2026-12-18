#include "sealing_kv.h"

#include <monocypher.h>
#include <string.h>

namespace sm {

namespace {

constexpr uint8_t kMagic[SealingKv::kMagicLen] = {'S', 'M', 'K', '1'};
constexpr char kAdPrefix[] = "SMK1:";
constexpr size_t kMaxKeyName = 32;

// Строит AD = "SMK1:" || key; 0 — ключ пуст, nullptr или длиннее kMaxKeyName.
size_t buildAd(const char* key, uint8_t* ad, size_t cap) {
  if (key == nullptr) return 0;
  size_t klen = strlen(key);
  if (klen == 0 || klen > kMaxKeyName) return 0;
  constexpr size_t plen = sizeof(kAdPrefix) - 1;
  if (plen + klen > cap) return 0;
  memcpy(ad, kAdPrefix, plen);
  memcpy(ad + plen, key, klen);
  return plen + klen;
}

}  // namespace

SealingKv::SealingKv(KvStore& inner, Rng& rng, const uint8_t key[kKeyLen])
    : inner_(inner), rng_(rng) {
  memcpy(key_, key, kKeyLen);
}

SealingKv::~SealingKv() { crypto_wipe(key_, sizeof key_); }

bool SealingKv::put(const char* key, const uint8_t* buf, size_t len) {
  if (len > kMaxPlain) return false;
  if (len > 0 && buf == nullptr) return false;
  uint8_t ad[sizeof(kAdPrefix) + kMaxKeyName];
  size_t ad_len = buildAd(key, ad, sizeof ad);
  if (ad_len == 0) return false;

  uint8_t raw[kOverhead + kMaxPlain];
  memcpy(raw, kMagic, kMagicLen);
  uint8_t* nonce = raw + kMagicLen;
  uint8_t* mac = nonce + kNonceLen;
  uint8_t* ct = mac + kMacLen;
  rng_.fill(nonce, kNonceLen);
  static const uint8_t kEmpty = 0;
  crypto_aead_lock(ct, mac, key_, nonce, ad, ad_len, len > 0 ? buf : &kEmpty, len);
  bool ok = inner_.put(key, raw, kOverhead + len);
  crypto_wipe(raw, sizeof raw);
  return ok;
}

bool SealingKv::get(const char* key, uint8_t* buf, size_t cap, size_t* len) {
  uint8_t ad[sizeof(kAdPrefix) + kMaxKeyName];
  size_t ad_len = buildAd(key, ad, sizeof ad);
  if (ad_len == 0) return false;

  uint8_t raw[kOverhead + kMaxPlain];
  size_t raw_len = 0;
  if (!inner_.get(key, raw, sizeof raw, &raw_len)) return false;
  if (raw_len < kOverhead || raw_len > sizeof raw || memcmp(raw, kMagic, kMagicLen) != 0) {
    crypto_wipe(raw, sizeof raw);
    return false;
  }
  size_t pt_len = raw_len - kOverhead;
  if (pt_len > cap || (pt_len > 0 && buf == nullptr)) {
    crypto_wipe(raw, sizeof raw);
    return false;
  }

  const uint8_t* nonce = raw + kMagicLen;
  const uint8_t* mac = nonce + kNonceLen;
  uint8_t* ct = raw + kOverhead;
  // Расшифровка на месте (Monocypher поддерживает plain == cipher): экономит 512 Б стека.
  int bad = crypto_aead_unlock(ct, mac, key_, nonce, ad, ad_len, ct, pt_len);
  if (bad != 0) {
    crypto_wipe(raw, sizeof raw);
    return false;
  }
  if (pt_len > 0) memcpy(buf, ct, pt_len);
  crypto_wipe(raw, sizeof raw);
  if (len != nullptr) *len = pt_len;
  return true;
}

bool SealingKv::del(const char* key) {
  uint8_t ad[sizeof(kAdPrefix) + kMaxKeyName];
  if (buildAd(key, ad, sizeof ad) == 0) return false;
  return inner_.del(key);
}

}  // namespace sm
