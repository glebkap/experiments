#include "frames.h"

#include <string.h>

#include "noise_ik.h"

namespace sm {

bool parseFrame(const uint8_t* f, size_t n, Frame* out) {
  if (f == nullptr || out == nullptr || n < kHdrLen) return false;
  size_t len = f[1];
  if (n < kHdrLen + len) return false;
  bool ok = false;
  switch (f[0]) {
    case kHs1: ok = len == kHs1Body; break;
    case kHs2: ok = len == kHs2Body; break;
    case kAck: ok = len == kAckBody; break;
    case kNoSess: ok = len == kNoSessBody; break;
    case kData: ok = len >= kDataBodyMin && len <= kDataBodyMax; break;
    default: break;
  }
  if (!ok) return false;
  out->type = f[0];
  out->body = f + kHdrLen;
  out->len = len;
  return true;
}

uint32_t getU32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

void putU32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

size_t sealCounted(uint8_t type, const uint8_t key[32], const uint8_t sid[4], uint32_t ctr,
                   const uint8_t* pt, size_t n, uint8_t* out) {
  if (n > kMaxPlain) return 0;
  out[0] = type;
  out[1] = (uint8_t)(8 + n + kTagLen);
  memcpy(out + 2, sid, 4);
  putU32(out + 6, ctr);
  return kAdLen + aeadSeal(key, ctr, out, kAdLen, pt, n, out + kAdLen);
}

bool openCounted(const uint8_t* f, const Frame& fr, const uint8_t key[32], uint8_t* pt,
                 size_t* pt_len) {
  if (f == nullptr || fr.body != f + kHdrLen || key == nullptr || pt == nullptr || pt_len == nullptr)
    return false;
  if (fr.type == kAck) {
    if (fr.len != kAckBody) return false;
  } else if (fr.type == kData) {
    if (fr.len < kDataBodyMin || fr.len > kDataBodyMax) return false;
  } else {
    return false;
  }
  uint32_t ctr = getU32(fr.body + 4);
  size_t ct_len = fr.len - 8;
  if (!aeadOpen(key, ctr, f, kAdLen, fr.body + 8, ct_len, pt)) return false;
  *pt_len = ct_len - kTagLen;
  return true;
}

size_t buildNoSess(const uint8_t sid[4], uint8_t* out) {
  out[0] = kNoSess;
  out[1] = (uint8_t)kNoSessBody;
  memcpy(out + 2, sid, 4);
  return kHdrLen + kNoSessBody;
}

}  // namespace sm
