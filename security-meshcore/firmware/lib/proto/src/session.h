// Сеансы поверх Noise IK: прибор (инициатор) и базовый (ответчик).
// Правила — docs/protocol.md. Все буферы out — не меньше kMaxFrame байт.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "frames.h"
#include "noise_ik.h"
#include "ports.h"

namespace sm {

// Сторона объектового прибора: до kPendingHs знакомств «в полёте» (для многохоповых сетей,
// где HS2 может прийти после повторного HS1) и один рабочий сеанс.
class ObjectSession {
 public:
  static constexpr size_t kPendingHs = 8;

  // target_base_id: 0..255 — принимать HS2 только от базовой с этим base_id (sid[0]);
  // < 0 (-1) — принимать от любой базовой сети (режим автовыбора / тестов).
  ObjectSession(const KeyPair& dev, const uint8_t base_pub[32], Rng& rng,
                int16_t target_base_id = -1);
  ~ObjectSession();
  ObjectSession(const ObjectSession&) = delete;
  ObjectSession& operator=(const ObjectSession&) = delete;
  int16_t targetBaseId() const { return target_base_id_; }

  // Кадр HS1; прежний сеанс сохраняется до HS2. Хранит последние kPendingHs знакомств.
  // 0, если base_pub — точка малого порядка.
  size_t startHandshake(uint8_t* out);

  enum class Rx { Ignored, HandshakeDone, Ack, NoSession };
  // *acked_evno пишется только при Rx::Ack. NoSession — NOSESS с sid рабочего
  // сеанса; сеанс не сбрасывается, новое знакомство начинает вызывающий.
  Rx onFrame(const uint8_t* f, size_t n, uint32_t* acked_evno);

  bool ready() const { return ready_; }
  bool handshaking() const { return hs_active_; }
  uint32_t hs2OkCount() const { return hs2_ok_count_; }
  uint32_t hs2RxCount() const { return hs2_rx_count_; }
  uint32_t hs2IdMissCount() const { return hs2_id_miss_count_; }
  uint32_t hs2CryptFailCount() const { return hs2_crypt_fail_count_; }
  uint32_t ackOkCount() const { return ack_ok_count_; }
  uint32_t nosessCount() const { return nosess_count_; }
  uint32_t wrongBaseCount() const { return wrong_base_count_; }
  uint8_t lastWrongBaseId() const { return last_wrong_base_id_; }
  // Кадр DATA (pt не пересекается с out); 0, если !ready, n > 139 или ctr исчерпан.
  size_t sealData(const uint8_t* pt, size_t n, uint8_t* out);
  bool exhausted() const { return ctr_ == 0xFFFFFFFFu; }   // это значение не отправляется
#ifdef UNIT_TEST
  void debugSetCtr(uint32_t v) { ctr_ = v; }                // только для тестов
#endif

 private:
  struct PendingHs {
    NoiseIK hs;
    bool active = false;
    uint8_t id[4] = {};
  };

  KeyPair dev_;
  uint8_t base_pub_[32];
  Rng& rng_;
  int16_t target_base_id_;
  // Знакомства в полёте (кольцевой буфер: все очищаются при завершении любого одного).
  PendingHs hs_[kPendingHs];
  size_t hs_next_ = 0;
  bool hs_active_;
  // Рабочий сеанс.
  bool ready_;
  uint8_t sid_[4];
  Ciphers keys_;
  uint32_t ctr_;        // следующий ctr для DATA
  uint32_t last_actr_;  // последний принятый actr
  // Диагностические счётчики (для экрана RF / DIAG и USB state).
  uint32_t hs2_ok_count_ = 0;
  uint32_t hs2_rx_count_ = 0;
  uint32_t hs2_id_miss_count_ = 0;
  uint32_t hs2_crypt_fail_count_ = 0;
  uint32_t ack_ok_count_ = 0;
  uint32_t nosess_count_ = 0;
  uint32_t wrong_base_count_ = 0;
  uint8_t last_wrong_base_id_ = 0;
};

// Что пришло базовому в DATA. sid — 4 байта sid как u32 LE.
struct RxData {
  uint8_t dev_pub[32];
  uint32_t sid;
  bool first;     // первый верный DATA сеанса: он стал рабочим
  size_t pt_len;
};

// Сторона базового: таблица сеансов фиксированного размера (без кучи).
class BaseSessions {
 public:
  static constexpr size_t kMaxSessions = 64;

  // capacity приводится к 1…64. base_id кладётся в sid[0]; чужие DATA (sid[0] != base_id)
  // игнорируются без NOSESS, чтобы несколько базовых в одной сети не срывали сеансы друг друга.
  BaseSessions(const KeyPair& base, Rng& rng, size_t capacity = kMaxSessions, uint8_t base_id = 1);
  ~BaseSessions();
  BaseSessions(const BaseSessions&) = delete;
  BaseSessions& operator=(const BaseSessions&) = delete;
  uint8_t baseId() const { return base_id_; }

  enum class Rx { Ignored, Reply, Data };
  // Reply: в out готовый кадр HS2 или NOSESS, длина в *out_len; для HS1 (out[0]==kHs2)
  // при ненулевом hs1_pub копирует 32-байтный открытый ключ прибора.
  // Data: в pt (не меньше kMaxPlain байт) открытый текст, в d — чей он.
  Rx onFrame(const uint8_t* f, size_t n, uint8_t* out, size_t* out_len, uint8_t* pt, RxData* d,
             uint8_t* hs1_pub = nullptr);
  // Кадр ACK для рабочего сеанса sid; 0, если сеанса нет или actr исчерпан.
  size_t sealAck(uint32_t sid, uint32_t evno, uint8_t* out);
#ifdef UNIT_TEST
  void debugSetActr(uint32_t sid, uint32_t v);              // только для тестов
#endif

 private:
  struct Slot {
    bool used;
    bool live;           // false — ожидает первого верного DATA
    uint8_t sid[4];
    uint8_t dev_pub[32];
    Ciphers keys;
    uint32_t last_ctr;   // последний принятый ctr
    uint32_t actr;       // следующий actr
    uint64_t stamp;      // момент последнего использования
  };

  Rx onHs1(const Frame& fr, uint8_t* out, size_t* out_len, uint8_t* hs1_pub);
  Rx onData(const uint8_t* f, const Frame& fr, uint8_t* out, size_t* out_len, uint8_t* pt,
            RxData* d);
  int find(const uint8_t sid[4]) const;
  size_t pickSlot();   // свободный или вытесненный
  void freeSlot(size_t i);

  KeyPair base_;
  Rng& rng_;
  size_t cap_;
  uint8_t base_id_;
  uint64_t clock_;
  Slot slots_[kMaxSessions];
};

}  // namespace sm
