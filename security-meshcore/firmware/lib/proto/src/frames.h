// Кадры радиоканала (раскладка — docs/protocol.md).
// Байт 0 — тип, байт 1 — длина тела N, далее тело; байты после 2 + N игнорируются.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace sm {

// Пролог Noise в обоих направлениях.
constexpr uint8_t kPrologue[3] = {'S', 'M', '1'};
constexpr size_t kPrologueLen = sizeof(kPrologue);

// Типы кадров.
constexpr uint8_t kHs1 = 0x11;
constexpr uint8_t kHs2 = 0x12;
constexpr uint8_t kData = 0x13;
constexpr uint8_t kAck = 0x14;
constexpr uint8_t kNoSess = 0x15;

constexpr size_t kHdrLen = 2;          // тип + N
constexpr size_t kTagLen = 16;
constexpr size_t kAdLen = 10;          // AD для DATA и ACK: тип, N, sid, счётчик
constexpr size_t kMaxPlain = 139;      // открытый текст DATA

// Точные длины тел.
constexpr size_t kHs1Body = 4 + 96;    // hs_id · noise_msg1
constexpr size_t kHs2Body = 4 + 4 + 48;   // hs_id · sid · noise_msg2
constexpr size_t kAckBody = 8 + 4 + kTagLen;   // sid · actr · E(evno)
constexpr size_t kNoSessBody = 4;      // sid
// Границы тела DATA: sid · ctr · E(0…139 байт).
constexpr size_t kDataBodyMin = 8 + kTagLen;
constexpr size_t kDataBodyMax = 8 + kMaxPlain + kTagLen;

// Наибольший кадр (DATA с 139 байтами) = MAX_GROUP_DATA_LENGTH MeshCore.
constexpr size_t kMaxFrame = kHdrLen + kDataBodyMax;
static_assert(kMaxFrame == 165, "кадр не длиннее 165 байт");

// Разобранный кадр: body указывает внутрь исходного буфера.
struct Frame {
  uint8_t type;
  const uint8_t* body;
  size_t len;
};

// true, если тип известен и N допустима для него, и n >= 2 + N.
bool parseFrame(const uint8_t* f, size_t n, Frame* out);

uint32_t getU32(const uint8_t* p);         // LE
void putU32(uint8_t* p, uint32_t v);       // LE

// Кадр DATA или ACK: type, N, sid, ctr, шифротекст pt ключом key с nonce ctr;
// AD — первые 10 байт кадра. out — не меньше kMaxFrame байт и не пересекается с pt.
// Возвращает длину кадра; 0, если n > kMaxPlain.
size_t sealCounted(uint8_t type, const uint8_t key[32], const uint8_t sid[4], uint32_t ctr,
                   const uint8_t* pt, size_t n, uint8_t* out);
// Открывает DATA или ACK, уже проверенный parseFrame (f — начало того же кадра).
// pt — не меньше kMaxPlain байт; пишется только при верной метке.
bool openCounted(const uint8_t* f, const Frame& fr, const uint8_t key[32], uint8_t* pt,
                 size_t* pt_len);

// Кадр NOSESS; out — не меньше kMaxFrame байт. Возвращает 6.
size_t buildNoSess(const uint8_t sid[4], uint8_t* out);

}  // namespace sm
