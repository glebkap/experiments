#include "surgard.h"

namespace sm {

namespace {

constexpr uint8_t ACK = 0x06;
constexpr uint8_t NAK = 0x15;
constexpr uint8_t END = 0x14;
constexpr uint32_t REPLY_MS = 2000;
constexpr uint32_t HEARTBEAT_MS = 30000;

// Пишет число width цифр с ведущими нулями.
void putDec(uint8_t* p, unsigned v, int width) {
  for (int i = width - 1; i >= 0; i--) {
    p[i] = (uint8_t)('0' + v % 10);
    v /= 10;
  }
}

}  // namespace

size_t formatCid(uint8_t rr, uint8_t line, uint16_t object, const Event& e, uint8_t out[SG_LINE_LEN]) {
  if (out == nullptr || rr > 99 || line > 9 || object > 9999 || e.code > 999 || e.part > 99 || e.zone > 999)
    return 0;
  if (e.qual != QUAL_EVENT && e.qual != QUAL_RESTORE) return 0;
  out[0] = '5';
  putDec(out + 1, rr, 2);
  putDec(out + 3, line, 1);
  out[4] = ' ';
  out[5] = '1';
  out[6] = '8';
  putDec(out + 7, object, 4);
  out[11] = (e.qual == QUAL_EVENT) ? 'E' : 'R';
  putDec(out + 12, e.code, 3);
  putDec(out + 15, e.part, 2);
  putDec(out + 17, e.zone, 3);
  out[20] = END;
  return SG_LINE_LEN;
}

size_t formatHeartbeat(uint8_t rr, uint8_t line, uint8_t out[SG_LINE_LEN]) {
  if (out == nullptr || rr > 99 || line > 9) return 0;
  out[0] = '1';
  putDec(out + 1, rr, 2);
  putDec(out + 3, line, 1);
  for (int i = 4; i < 15; i++) out[i] = ' ';
  out[15] = '@';
  for (int i = 16; i < 20; i++) out[i] = ' ';
  out[20] = END;
  return SG_LINE_LEN;
}

SurgardLink::SurgardLink(ByteStream& host, uint8_t rr, uint8_t line)
    : host_(host), rr_(rr), line_(line) {
  for (size_t i = 0; i < SG_LINE_LEN; i++) pending_[i] = 0;
}

void SurgardLink::writeLine(const uint8_t* line, uint32_t now) {
  host_.write(line, SG_LINE_LEN);
  sent_at_ = now;
}

void SurgardLink::send(uint16_t object, const Event& e) {
  if (!idle()) return;
  if (formatCid(rr_, line_, object, e, pending_) == 0) {
    rejected_ = true;
    return;
  }
  while (host_.read() >= 0) {}  // устаревшие байты не относятся к новому событию
  host_.writeNew(pending_, SG_LINE_LEN);
  state_ = EVENT;
  fresh_ = true;
}

bool SurgardLink::tick(uint32_t now) {
  bool confirmed = rejected_;
  last_confirmed_by_ack_ = false;
  if (rejected_) error_count_++;
  rejected_ = false;
  if (fresh_) {
    sent_at_ = now;
    fresh_ = false;
  }

  bool nak = false;
  for (int c = host_.read(); c >= 0; c = host_.read()) {
    if (state_ == EVENT) {
      if (c == ACK) {
        state_ = IDLE;
        confirmed = true;
        last_confirmed_by_ack_ = true;
        ever_ack_ = true;
        last_ack_ms_ = now;
        nak = false;
      } else if (c == NAK) {
        nak = true;
        error_count_++;
      }
    } else if (state_ == HB_WAIT) {
      if (c == ACK) {
        state_ = IDLE;
        ever_ack_ = true;
        last_ack_ms_ = now;
      } else if (c == NAK) {
        state_ = IDLE;  // ответ на контроль связи не повторяется
        error_count_++;
      }
    }
    // в IDLE байты отбрасываются
  }
  if (state_ == EVENT && nak) writeLine(pending_, now);

  if (state_ == EVENT && (uint32_t)(now - sent_at_) >= REPLY_MS) {
    error_count_++;
    writeLine(pending_, now);
  } else if (state_ == HB_WAIT && (uint32_t)(now - sent_at_) >= REPLY_MS) {
    error_count_++;
    state_ = IDLE;
  }

  if (state_ == IDLE && (!hb_started_ || (uint32_t)(now - last_hb_) >= HEARTBEAT_MS)) {
    uint8_t hb[SG_LINE_LEN];
    if (formatHeartbeat(rr_, line_, hb) == SG_LINE_LEN) {
      host_.writeNew(hb, SG_LINE_LEN);   // новая строка; writeLine — только повторы события
      sent_at_ = now;
      state_ = HB_WAIT;
    }
    hb_started_ = true;
    last_hb_ = now;
  }
  return confirmed;
}

}  // namespace sm
