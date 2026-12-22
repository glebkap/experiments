#include "noise_ik.h"

#include <monocypher.h>
#include <string.h>

namespace sm {

namespace {

constexpr size_t kHashLen = 64;
constexpr size_t kBlockLen = 128;
constexpr size_t kTagLen = 16;
const char kProtocolName[] = "Noise_IK_25519_ChaChaPoly_BLAKE2b";

void makeNonce(uint64_t n, uint8_t nonce[12]) {
  memset(nonce, 0, 4);
  for (int i = 0; i < 8; i++) nonce[4 + i] = (uint8_t)(n >> (8 * i));
}

// HMAC-BLAKE2b (RFC 2104): ключ 64 байта, данные — склейка d1 || d2.
void hmac(const uint8_t key[kHashLen], const uint8_t* d1, size_t n1, const uint8_t* d2,
          size_t n2, uint8_t out[kHashLen]) {
  uint8_t pad[kBlockLen];
  uint8_t inner[kHashLen];
  crypto_blake2b_ctx ctx;

  memset(pad, 0x36, kBlockLen);
  for (size_t i = 0; i < kHashLen; i++) pad[i] ^= key[i];
  crypto_blake2b_init(&ctx, kHashLen);
  crypto_blake2b_update(&ctx, pad, kBlockLen);
  crypto_blake2b_update(&ctx, d1, n1);
  crypto_blake2b_update(&ctx, d2, n2);
  crypto_blake2b_final(&ctx, inner);

  memset(pad, 0x5c, kBlockLen);
  for (size_t i = 0; i < kHashLen; i++) pad[i] ^= key[i];
  crypto_blake2b_init(&ctx, kHashLen);
  crypto_blake2b_update(&ctx, pad, kBlockLen);
  crypto_blake2b_update(&ctx, inner, kHashLen);
  crypto_blake2b_final(&ctx, out);

  crypto_wipe(pad, sizeof(pad));
  crypto_wipe(inner, sizeof(inner));
}

// HKDF по Noise §4.3 с двумя выходами.
void hkdf2(const uint8_t ck[kHashLen], const uint8_t* ikm, size_t n, uint8_t out1[kHashLen],
           uint8_t out2[kHashLen]) {
  uint8_t temp[kHashLen];
  const uint8_t one = 0x01, two = 0x02;
  hmac(ck, ikm, n, nullptr, 0, temp);
  hmac(temp, &one, 1, nullptr, 0, out1);
  hmac(temp, out1, kHashLen, &two, 1, out2);
  crypto_wipe(temp, sizeof(temp));
}

bool isZero32(const uint8_t a[32]) {
  static const uint8_t zero[32] = {0};
  return crypto_verify32(a, zero) == 0;
}

}  // namespace

void keypairFromPriv(const uint8_t priv[32], KeyPair* out) {
  memmove(out->priv, priv, 32);
  crypto_x25519_public_key(out->pub, out->priv);
}

size_t aeadSeal(const uint8_t key[32], uint64_t nonce, const uint8_t* ad, size_t ad_len,
                const uint8_t* pt, size_t n, uint8_t* out) {
  uint8_t nb[12];
  makeNonce(nonce, nb);
  crypto_aead_ctx ctx;   // свой на каждый вызов: потоковый интерфейс меняет ключ после записи
  crypto_aead_init_ietf(&ctx, key, nb);
  crypto_aead_write(&ctx, out, out + n, ad, ad_len, pt, n);
  crypto_wipe(&ctx, sizeof(ctx));
  return n + kTagLen;
}

bool aeadOpen(const uint8_t key[32], uint64_t nonce, const uint8_t* ad, size_t ad_len,
              const uint8_t* ct, size_t n, uint8_t* pt) {
  if (n < kTagLen) return false;
  uint8_t nb[12];
  makeNonce(nonce, nb);
  crypto_aead_ctx ctx;
  crypto_aead_init_ietf(&ctx, key, nb);
  // При неверной метке crypto_aead_read в pt не пишет.
  int bad = crypto_aead_read(&ctx, pt, ct + n - kTagLen, ad, ad_len, ct, n - kTagLen);
  crypto_wipe(&ctx, sizeof(ctx));
  return bad == 0;
}

NoiseIK::NoiseIK() { wipe(); }

NoiseIK::~NoiseIK() { wipe(); }

void NoiseIK::wipe() {
  crypto_wipe(ck_, sizeof(ck_));
  crypto_wipe(h_, sizeof(h_));
  crypto_wipe(k_, sizeof(k_));
  n_ = 0;
  crypto_wipe(&s_, sizeof(s_));
  crypto_wipe(&e_, sizeof(e_));
  crypto_wipe(rs_, sizeof(rs_));
  crypto_wipe(re_, sizeof(re_));
}

void NoiseIK::copyFrom(const NoiseIK& src) {
  memcpy(ck_, src.ck_, sizeof(ck_));
  memcpy(h_, src.h_, sizeof(h_));
  memcpy(k_, src.k_, sizeof(k_));
  n_ = src.n_;
  s_ = src.s_;
  e_ = src.e_;
  memcpy(rs_, src.rs_, sizeof(rs_));
  memcpy(re_, src.re_, sizeof(re_));
}

void NoiseIK::init(const KeyPair& s, const uint8_t e_priv[32], const uint8_t* prologue,
                   size_t plen) {
  wipe();
  // Имя короче HASHLEN: h = имя, дополненное нулями.
  memcpy(h_, kProtocolName, sizeof(kProtocolName) - 1);
  memcpy(ck_, h_, kHashLen);
  mixHash(prologue, plen);
  s_ = s;
  keypairFromPriv(e_priv, &e_);
}

void NoiseIK::initInitiator(const KeyPair& s, const uint8_t rs_pub[32], const uint8_t e_priv[32],
                            const uint8_t* prologue, size_t plen) {
  init(s, e_priv, prologue, plen);
  memcpy(rs_, rs_pub, 32);
  mixHash(rs_, 32);   // <- s
}

void NoiseIK::initResponder(const KeyPair& s, const uint8_t e_priv[32], const uint8_t* prologue,
                            size_t plen) {
  init(s, e_priv, prologue, plen);
  mixHash(s_.pub, 32);   // <- s
}

void NoiseIK::mixHash(const uint8_t* data, size_t n) {
  crypto_blake2b_ctx ctx;
  crypto_blake2b_init(&ctx, kHashLen);
  crypto_blake2b_update(&ctx, h_, kHashLen);
  crypto_blake2b_update(&ctx, data, n);
  crypto_blake2b_final(&ctx, h_);
}

// MixKey(DH(priv, pub)); false, если DH нулевой (ключ малого порядка).
bool NoiseIK::mixKeyDh(const uint8_t priv[32], const uint8_t pub[32]) {
  uint8_t dh[32];
  uint8_t temp_k[kHashLen];
  crypto_x25519(dh, priv, pub);
  bool ok = !isZero32(dh);
  hkdf2(ck_, dh, sizeof(dh), ck_, temp_k);
  memcpy(k_, temp_k, 32);
  n_ = 0;
  crypto_wipe(dh, sizeof(dh));
  crypto_wipe(temp_k, sizeof(temp_k));
  return ok;
}

void NoiseIK::encryptAndHash(const uint8_t* pt, size_t n, uint8_t* out) {
  aeadSeal(k_, n_++, h_, kHashLen, pt, n, out);
  mixHash(out, n + kTagLen);
}

bool NoiseIK::decryptAndHash(const uint8_t* ct, size_t n, uint8_t* out) {
  if (!aeadOpen(k_, n_++, h_, kHashLen, ct, n, out)) return false;
  mixHash(ct, n);
  return true;
}

size_t NoiseIK::writeMsg1(const uint8_t* payload, size_t n, uint8_t* out) {
  memcpy(out, e_.pub, 32);                          // e
  mixHash(e_.pub, 32);
  if (!mixKeyDh(e_.priv, rs_)) {                    // es
    wipe();
    return 0;
  }
  encryptAndHash(s_.pub, 32, out + 32);             // s
  if (!mixKeyDh(s_.priv, rs_)) {                    // ss
    wipe();
    return 0;
  }
  encryptAndHash(payload, n, out + 32 + 48);
  return 96 + n;
}

bool NoiseIK::readMsg1(const uint8_t* in, size_t n, uint8_t initiator_pub[32], uint8_t* payload,
                       size_t* plen) {
  if (n < 96) {
    wipe();
    return false;
  }
  const size_t pn = n - 96;
  memcpy(re_, in, 32);                              // e
  mixHash(re_, 32);
  bool ok = mixKeyDh(s_.priv, re_)                  // es
            && decryptAndHash(in + 32, 48, rs_)     // s
            && mixKeyDh(s_.priv, rs_)               // ss
            && decryptAndHash(in + 80, pn + kTagLen, payload);
  if (!ok) {
    // payload пишется только последним шагом и только при верной метке.
    wipe();
    return false;
  }
  memcpy(initiator_pub, rs_, 32);
  *plen = pn;
  return true;
}

size_t NoiseIK::writeMsg2(const uint8_t* payload, size_t n, uint8_t* out) {
  memcpy(out, e_.pub, 32);                          // e
  mixHash(e_.pub, 32);
  if (!mixKeyDh(e_.priv, re_) || !mixKeyDh(e_.priv, rs_)) {   // ee, se
    wipe();
    return 0;
  }
  encryptAndHash(payload, n, out + 32);
  return 48 + n;
}

bool NoiseIK::readMsg2(const uint8_t* in, size_t n, uint8_t* payload, size_t* plen) {
  if (n < 48) return false;
  const size_t pn = n - 48;

  // Проверяем msg2 на локальных копиях: поддельный HS2 с перехваченным hs_id
  // не должен уничтожать состояние незавершённого знакомства инициатора.
  uint8_t ck[kHashLen], h[kHashLen], k[32], re[32], dh[32], temp_k[kHashLen];
  memcpy(ck, ck_, kHashLen);
  memcpy(h, h_, kHashLen);
  memcpy(k, k_, 32);
  memcpy(re, in, 32);
  uint64_t nonce = n_;

  auto mixH = [&](const uint8_t* data, size_t len) {
    crypto_blake2b_ctx ctx;
    crypto_blake2b_init(&ctx, kHashLen);
    crypto_blake2b_update(&ctx, h, kHashLen);
    crypto_blake2b_update(&ctx, data, len);
    crypto_blake2b_final(&ctx, h);
  };
  auto mixDh = [&](const uint8_t priv[32], const uint8_t pub[32]) -> bool {
    crypto_x25519(dh, priv, pub);
    bool nz = !isZero32(dh);
    hkdf2(ck, dh, sizeof(dh), ck, temp_k);
    memcpy(k, temp_k, 32);
    nonce = 0;
    return nz;
  };

  mixH(re, 32);                                     // e
  bool ok = mixDh(e_.priv, re)                      // ee
            && mixDh(s_.priv, re)                   // se
            && aeadOpen(k, nonce++, h, kHashLen, in + 32, pn + kTagLen, payload);
  if (ok) {
    mixH(in + 32, pn + kTagLen);
    memcpy(ck_, ck, kHashLen);
    memcpy(h_, h, kHashLen);
    memcpy(k_, k, 32);
    memcpy(re_, re, 32);
    n_ = nonce;
    *plen = pn;
  }
  crypto_wipe(ck, sizeof(ck));
  crypto_wipe(h, sizeof(h));
  crypto_wipe(k, sizeof(k));
  crypto_wipe(re, sizeof(re));
  crypto_wipe(dh, sizeof(dh));
  crypto_wipe(temp_k, sizeof(temp_k));
  return ok;
}

void NoiseIK::split(Ciphers* out) {
  uint8_t k1[kHashLen], k2[kHashLen];
  hkdf2(ck_, nullptr, 0, k1, k2);
  memcpy(out->i2r, k1, 32);
  memcpy(out->r2i, k2, 32);
  crypto_wipe(k1, sizeof(k1));
  crypto_wipe(k2, sizeof(k2));
  wipe();
}

}  // namespace sm
