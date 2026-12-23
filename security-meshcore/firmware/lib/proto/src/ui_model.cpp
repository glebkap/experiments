#include "ui_model.h"

#include <stdio.h>
#include <string.h>

namespace sm {

uint8_t batteryPercent(uint16_t mv) {
  static constexpr struct {
    uint16_t mv;
    uint8_t pct;
  } kCurve[] = {
      {3000, 0},   {3300, 5},   {3500, 15}, {3650, 30}, {3750, 50},
      {3850, 65},  {3950, 80},  {4080, 95}, {4200, 100},
  };
  constexpr size_t kN = sizeof(kCurve) / sizeof(kCurve[0]);
  if (mv <= kCurve[0].mv) return 0;
  if (mv >= kCurve[kN - 1].mv) return 100;
  for (size_t i = 1; i < kN; i++) {
    if (mv <= kCurve[i].mv) {
      uint32_t dm = kCurve[i].mv - kCurve[i - 1].mv;
      uint32_t dp = kCurve[i].pct - kCurve[i - 1].pct;
      return (uint8_t)(kCurve[i - 1].pct + ((uint32_t)(mv - kCurve[i - 1].mv) * dp + dm / 2) / dm);
    }
  }
  return 100;
}

uint8_t signalBars(bool has_rx, int16_t rssi) {
  if (!has_rx) return 0;
  if (rssi >= -85) return 5;
  if (rssi >= -95) return 4;
  if (rssi >= -105) return 3;
  if (rssi >= -115) return 2;
  return 1;
}

const char* cidLabel(uint8_t qual, uint16_t code) {
  bool rst = (qual == QUAL_RESTORE);
  switch (code) {
    case 110: return rst ? "Fire restore" : "Fire alarm";
    case 120: return rst ? "Panic restore" : "Panic alarm";
    case 130: return rst ? "Burglary rst" : "Burglary";
    case 137: return rst ? "Tamper rst" : "Tamper";
    case 150: return rst ? "24h aux rst" : "24h aux";
    case 154: return rst ? "Leak restore" : "Water leak";
    case 301: return rst ? "AC restore" : "AC loss";
    case 302: return rst ? "Batt restore" : "Low battery";
    case 305: return "System reset";
    case 371: return rst ? "Open restore" : "Loop open";
    case 372: return rst ? "Short restore" : "Loop short";
    case 409: return rst ? "Armed" : "Disarmed";
    case 531: return "New device key";
    case 601: return "Manual test";
    case 602: return "Periodic test";
    default: return rst ? "Restore" : "Alarm";
  }
}

const char* contactShortName(Contact c) {
  switch (c) {
    case Contact::NO: return "NO";
    case Contact::NC: return "NC";
    case Contact::EOL: return "EOL";
    case Contact::EOL2: return "EOL2";
  }
  return "NC";
}

const char* loopShortName(Loop l) {
  switch (l) {
    case Loop::Normal: return "OK";
    case Loop::Alarm: return "ALM";
    case Loop::Open: return "OPN";
    case Loop::Short: return "SHT";
  }
  return "OK";
}

void formatAge(uint32_t age_s, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  if (age_s < 60) {
    snprintf(buf, cap, "%lus", (unsigned long)age_s);
  } else if (age_s < 3600) {
    snprintf(buf, cap, "%lum", (unsigned long)(age_s / 60));
  } else if (age_s < 86400) {
    snprintf(buf, cap, "%luh", (unsigned long)(age_s / 3600));
  } else {
    snprintf(buf, cap, ">24h");
  }
}

void formatSnr(int16_t snr_db10, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  char sign = snr_db10 < 0 ? '-' : '+';
  int32_t mag = snr_db10 < 0 ? -(int32_t)snr_db10 : (int32_t)snr_db10;
  snprintf(buf, cap, "%c%ld.%ld", sign, (long)(mag / 10), (long)(mag % 10));
}

void formatFreqMhz(uint32_t freq_khz, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  snprintf(buf, cap, "%lu.%03luMHz", (unsigned long)(freq_khz / 1000u),
           (unsigned long)(freq_khz % 1000u));
}

void formatBwKhz(uint16_t bw_hz100, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  if (bw_hz100 % 10u != 0) {
    snprintf(buf, cap, "BW%u.%uk", (unsigned)(bw_hz100 / 10u), (unsigned)(bw_hz100 % 10u));
  } else {
    snprintf(buf, cap, "BW%uk", (unsigned)(bw_hz100 / 10u));
  }
}

void formatTxPower(int8_t tx_dbm, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  static constexpr const char* kMwTable[] = {
      "0.13", "0.16", "0.2",  "0.25", "0.32", "0.4",  "0.5",  "0.63", "0.79",  // -9..-1
      "1",    "1.3",  "1.6",  "2",    "2.5",  "3.2",  "4",    "5",    "6.3",  "7.9",  // 0..9
      "10",   "13",   "16",   "20",   "25",   "32",   "40",   "50",   "63",   "79",   // 10..19
      "100",  "126",  "158",  "200",  "251",  "316",  "398",  "501",  "631",          // 20..28
  };
  if (tx_dbm >= -9 && tx_dbm <= 28) {
    snprintf(buf, cap, "%ddBm (%smW)", (int)tx_dbm, kMwTable[tx_dbm + 9]);
  } else {
    snprintf(buf, cap, "%ddBm", (int)tx_dbm);
  }
}

void formatNetId(const uint8_t base_pub[32], char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  if (base_pub == nullptr) {
    snprintf(buf, cap, "Net:--");
    return;
  }
  snprintf(buf, cap, "Net:%02x%02x%02x%02x", (unsigned)base_pub[0], (unsigned)base_pub[1],
           (unsigned)base_pub[2], (unsigned)base_pub[3]);
}

void formatRegionShort(const char* region, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  if (region == nullptr || region[0] == '\0') {
    snprintf(buf, cap, "global (flood)");
    return;
  }
  size_t len = strlen(region);
  if (len < cap) {
    memcpy(buf, region, len + 1);
  } else if (cap >= 2) {
    memcpy(buf, region, cap - 2);
    buf[cap - 2] = '~';
    buf[cap - 1] = '\0';
  } else {
    buf[0] = '\0';
  }
}

void formatObjectHealth(const ObjectDiag& od, const RadioDiag& rd, char* buf, size_t cap) {
  if (buf == nullptr || cap == 0) return;
  if (!rd.radio_ok) {
    snprintf(buf, cap, "ERR: RADIO FAULT");
    return;
  }
  if (od.sess_ready && od.queued == 0 && od.unanswered == 0) {
    snprintf(buf, cap, "OK: Link active");
    return;
  }
  if (od.sess_ready && od.unanswered == 0 && od.queued > 0) {
    snprintf(buf, cap, "TX: Sending data");
    return;
  }
  if (od.wrong_base_rx > 0 && od.hs2_ok == 0) {
    snprintf(buf, cap, "WRONG BASE (saw B%u)", (unsigned)od.last_wrong_base_id);
    return;
  }
  if (rd.has_noise && rd.noise_dbm > -85) {
    snprintf(buf, cap, "RF JAM / HIGH NOISE");
    return;
  }
  if (rd.lora_crc_err >= 2 && rd.lora_crc_err > rd.lora_rx_ok) {
    snprintf(buf, cap, "RF CRC ERR (noise)");
    return;
  }
  if (od.tx_fail > 0 && od.tx_ok == 0) {
    snprintf(buf, cap, "ERR: TX FAILED");
    return;
  }
  if (od.queued == 0 && !od.sess_ready) {
    snprintf(buf, cap, "IDLE (no events)");
    return;
  }
  if (od.hs2_ok == 0) {
    if (rd.lora_rx_ok == 0 && rd.lora_crc_err == 0)
      snprintf(buf, cap, "NO RX (deaf/far)");
    else if (rd.ch_rx == 0)
      snprintf(buf, cap, "NO BASE (net/key?)");
    else
      snprintf(buf, cap, "NO HS2 (base/id?)");
    return;
  }
  if (od.unanswered > 0) {
    snprintf(buf, cap, "WAIT ACK (try %u)", (unsigned)od.unanswered);
    return;
  }
  snprintf(buf, cap, "OK: Ready");
}

// --- RepeaterTable & AutoTxPower ---

void RepeaterTable::clear() {
  for (size_t i = 0; i < kMaxRepeaters; i++) entries_[i] = RepeaterEntry{};
}

void RepeaterTable::note(const uint8_t* hash, uint8_t hash_len, int16_t rssi, int16_t snr_db10,
                         uint32_t now_ms, const char* name) {
  if (hash == nullptr || hash_len == 0 || hash_len > 3) return;
  size_t slot = kMaxRepeaters;
  // Сначала ищем совпадение по префиксу (длинный хэш из ADVERT обновляет короткий 1..2B из path и наоборот).
  for (size_t i = 0; i < kMaxRepeaters; i++) {
    if (!entries_[i].used) continue;
    uint8_t cmp_len = entries_[i].hash_len < hash_len ? entries_[i].hash_len : hash_len;
    if (cmp_len > 0 && memcmp(entries_[i].hash, hash, cmp_len) == 0) {
      slot = i;
      break;
    }
  }
  if (slot == kMaxRepeaters) {
    // Свободный слот или самый старый (LRU).
    for (size_t i = 0; i < kMaxRepeaters; i++) {
      if (!entries_[i].used) {
        slot = i;
        break;
      }
      if (slot == kMaxRepeaters ||
          (int32_t)(entries_[i].last_seen_ms - entries_[slot].last_seen_ms) < 0) {
        slot = i;
      }
    }
    entries_[slot] = RepeaterEntry{};
    entries_[slot].used = true;
  }
  RepeaterEntry& e = entries_[slot];
  if (hash_len >= e.hash_len) {
    memcpy(e.hash, hash, hash_len);
    e.hash_len = hash_len;
  }
  if (name != nullptr && name[0] != '\0') {
    size_t k = 0;
    while (k + 1 < sizeof(e.name) && name[k] != '\0') {
      char c = name[k];
      e.name[k] = (c >= 0x20 && c < 0x7F) ? c : '?';
      k++;
    }
    e.name[k] = '\0';
  }
  e.rssi = rssi;
  e.snr_db10 = snr_db10;
  e.last_seen_ms = now_ms;
  e.packets++;
}

size_t RepeaterTable::snapshot(RepeaterEntry* out, size_t max) const {
  if (out == nullptr || max == 0) return 0;
  RepeaterEntry tmp[kMaxRepeaters];
  size_t n = 0;
  for (size_t i = 0; i < kMaxRepeaters; i++) {
    if (entries_[i].used) tmp[n++] = entries_[i];
  }
  // Сортировка вставками: сначала по убыванию RSSI, при равенстве — более свежие первыми.
  for (size_t i = 1; i < n; i++) {
    RepeaterEntry key = tmp[i];
    size_t j = i;
    while (j > 0) {
      bool better = (key.rssi > tmp[j - 1].rssi) ||
                    (key.rssi == tmp[j - 1].rssi &&
                     (int32_t)(key.last_seen_ms - tmp[j - 1].last_seen_ms) > 0);
      if (!better) break;
      tmp[j] = tmp[j - 1];
      j--;
    }
    tmp[j] = key;
  }
  if (n > max) n = max;
  for (size_t i = 0; i < n; i++) out[i] = tmp[i];
  return n;
}

size_t RepeaterTable::count() const {
  size_t n = 0;
  for (size_t i = 0; i < kMaxRepeaters; i++) {
    if (entries_[i].used) n++;
  }
  return n;
}

int8_t AutoTxPower::clamp(int8_t v) const {
  if (v < kMinDbm) return kMinDbm;
  if (v > max_dbm_) return max_dbm_;
  return v;
}

void AutoTxPower::begin(int8_t max_dbm) {
  if (max_dbm < kMinDbm) max_dbm = kMinDbm;
  if (max_dbm > kMaxDbm) max_dbm = kMaxDbm;
  max_dbm_ = max_dbm;
  cur_dbm_ = max_dbm_ < kStartDbm ? max_dbm_ : kStartDbm;
  good_streak_ = 0;
}

bool AutoTxPower::onRetry(uint8_t unanswered) {
  if (unanswered == 0) return false;
  good_streak_ = 0;
  int8_t next = clamp((int8_t)(cur_dbm_ + kStepUpDb));
  if (next == cur_dbm_) return false;
  cur_dbm_ = next;
  return true;
}

bool AutoTxPower::onSuccess(int16_t rssi, int16_t snr_db10, uint8_t last_retries) {
  if (last_retries > 0) {
    good_streak_ = 0;
    return false;
  }
  // При слабом сигнале — поднимаем (сразу реагируем на ухудшение трассы).
  if (rssi < -105 || snr_db10 < -20) {
    good_streak_ = 0;
    int8_t next = clamp((int8_t)(cur_dbm_ + kStepDownDb));
    if (next == cur_dbm_) return false;
    cur_dbm_ = next;
    return true;
  }
  // При уверенном запасе (RSSI >= -85 дБм и SNR >= +5.0 дБ) — после серии чистых ACK
  // аккуратно снижаем мощность шагами по 2 дБ.
  if (rssi >= -85 && snr_db10 >= 50) {
    if (good_streak_ < 255) good_streak_++;
    if (good_streak_ >= kGoodAcksToLower) {
      good_streak_ = 0;
      int8_t next = clamp((int8_t)(cur_dbm_ - kStepDownDb));
      if (next == cur_dbm_) return false;
      cur_dbm_ = next;
      return true;
    }
    return false;
  }
  good_streak_ = 0;
  return false;
}

int8_t nextManualTxDbm(int8_t cur_dbm) {
  for (size_t i = 0; i < kTxPowerPresetCount; i++) {
    if (kTxPowerPresets[i] > cur_dbm) return kTxPowerPresets[i];
  }
  return kTxPowerPresets[0];
}

// --- ObjectUiController ---

void ObjectUiController::begin(uint16_t screen_s, uint32_t now_ms) {
  screen_s_ = screen_s;
  page_ = ObjectPage::Status;
  test_ = LinkTestView{};
  if (screen_s_ == kAlwaysOff) {
    on_ = false;
  } else {
    on_ = true;
    wake_ms_ = now_ms;
  }
}

void ObjectUiController::onHoldProgress(bool holding, uint32_t now_ms) {
  if (!holding || screen_s_ == kAlwaysOff) return;
  if (!on_) {
    on_ = true;
    page_ = ObjectPage::Status;
  }
  wake_ms_ = now_ms;
}

ObjectUiAction ObjectUiController::handleButton(ButtonEvent ev, bool configured, uint32_t now_ms) {
  if (ev == ButtonEvent::None) return ObjectUiAction::None;
  if (screen_s_ == kAlwaysOff) {
    return (ev == ButtonEvent::LongHold && configured) ? ObjectUiAction::StartLinkTest
                                                       : ObjectUiAction::None;
  }
  if (!on_) {
    on_ = true;
    wake_ms_ = now_ms;
    if (ev == ButtonEvent::Short) {
      page_ = ObjectPage::Status;
      return ObjectUiAction::None;
    }
    if (ev == ButtonEvent::Double) {
      page_ = ObjectPage::Diag1;
      return ObjectUiAction::None;
    }
    if (ev == ButtonEvent::LongHold) {
      if (configured) {
        page_ = ObjectPage::LinkTest;
        return ObjectUiAction::StartLinkTest;
      }
      page_ = ObjectPage::Status;
      return ObjectUiAction::None;
    }
    return ObjectUiAction::None;
  }

  wake_ms_ = now_ms;
  switch (ev) {
    case ButtonEvent::Short:
      switch (page_) {
        case ObjectPage::Status:
          page_ = configured ? ObjectPage::Radio : ObjectPage::Status;
          break;
        case ObjectPage::Radio:
          page_ = ObjectPage::RfDiag;
          break;
        case ObjectPage::RfDiag:
          page_ = ObjectPage::Repeaters;
          break;
        case ObjectPage::Repeaters:
          page_ = ObjectPage::TxPower;
          break;
        case ObjectPage::TxPower:
          page_ = ObjectPage::NetInfo;
          break;
        case ObjectPage::NetInfo:
          page_ = ObjectPage::Status;
          break;
        case ObjectPage::Diag1:
          page_ = ObjectPage::Diag2;
          break;
        case ObjectPage::Diag2:
          page_ = ObjectPage::Diag1;
          break;
        case ObjectPage::LinkTest:
          page_ = ObjectPage::Status;
          break;
      }
      return ObjectUiAction::None;
    case ButtonEvent::Double:
      if (page_ == ObjectPage::TxPower && configured) {
        return ObjectUiAction::ToggleTxPowerMode;
      }
      if (page_ == ObjectPage::Diag1 || page_ == ObjectPage::Diag2)
        page_ = ObjectPage::Status;
      else
        page_ = ObjectPage::Diag1;
      return ObjectUiAction::None;
    case ButtonEvent::LongHold:
      if (!configured) return ObjectUiAction::None;
      if (page_ == ObjectPage::TxPower) {
        return ObjectUiAction::StepTxPowerDbm;
      }
      page_ = ObjectPage::LinkTest;
      return ObjectUiAction::StartLinkTest;
    case ButtonEvent::None:
      return ObjectUiAction::None;
  }
  return ObjectUiAction::None;
}

bool ObjectUiController::onButton(ButtonEvent ev, bool configured, uint32_t now_ms) {
  return handleButton(ev, configured, now_ms) == ObjectUiAction::StartLinkTest;
}

void ObjectUiController::startLinkTest(uint32_t target_evno, uint32_t epoch, uint32_t start_attempts,
                                       bool radio_ok, uint32_t now_ms) {
  test_ = LinkTestView{};
  start_ms_ = now_ms;
  start_attempts_ = start_attempts;
  target_evno_ = target_evno;
  target_epoch_ = epoch;
  wake_ms_ = now_ms;
  if (!radio_ok) {
    test_.state = LinkTestState::RadioFault;
    return;
  }
  if (target_evno == 0) {
    test_.state = LinkTestState::QueueFail;
    return;
  }
  test_.state = LinkTestState::Pending;
  test_.attempt = 1;
}

void ObjectUiController::updateLinkTest(const ObjectStatus& st, bool has_rx, int16_t last_rssi,
                                        uint8_t fast_retries, uint32_t timeout_ms,
                                        uint32_t now_ms) {
  if (test_.state != LinkTestState::Pending && test_.state != LinkTestState::Timeout) return;
  uint32_t da = (uint32_t)(st.attempts - start_attempts_);
  uint8_t att = da == 0 ? 1 : (da > 99 ? 99 : (uint8_t)da);

  bool acked = st.ever_acked && st.epoch == target_epoch_ && st.last_ack_evno >= target_evno_ &&
               (int32_t)(st.last_ack_ms - start_ms_) >= 0;
  if (acked) {
    test_.state = LinkTestState::Success;
    test_.elapsed_ms = (uint32_t)(st.last_ack_ms - start_ms_);
    test_.has_rssi = has_rx;
    test_.rssi = last_rssi;
    test_.attempt = att;
    wake_ms_ = now_ms;
    return;
  }

  if (test_.state == LinkTestState::Pending) {
    test_.elapsed_ms = (uint32_t)(now_ms - start_ms_);
    test_.attempt = att;
    if (test_.elapsed_ms >= timeout_ms || (st.unanswered >= fast_retries && da >= fast_retries)) {
      test_.state = LinkTestState::Timeout;
      wake_ms_ = now_ms;
    }
  }
}

void ObjectUiController::tick(bool configured, uint32_t now_ms) {
  if (!on_) return;
  if (page_ == ObjectPage::LinkTest && test_.state == LinkTestState::Pending) return;
  uint32_t limit_s = configured ? screen_s_ : kUnconfiguredScreenS;
  if (limit_s != 0 && limit_s != kAlwaysOff && (uint32_t)(now_ms - wake_ms_) >= limit_s * 1000u) {
    on_ = false;
    page_ = ObjectPage::Status;
  }
}

// --- BaseUiController ---

void BaseUiController::begin(uint32_t now_ms) {
  on_ = true;
  dimmed_ = false;
  wake_ms_ = now_ms;
  dim_ms_ = now_ms;
  page_ = BasePage::Status;
  event_idx_ = 0;
}

void BaseUiController::onHoldProgress(bool holding, uint32_t now_ms) {
  if (!holding) return;
  if (!on_ || dimmed_) {
    on_ = true;
    dimmed_ = false;
  }
  wake_ms_ = now_ms;
}

void BaseUiController::onButton(ButtonEvent ev, size_t event_count, uint32_t now_ms) {
  if (ev == ButtonEvent::None) return;
  if (!on_ || dimmed_) {
    on_ = true;
    dimmed_ = false;
    wake_ms_ = now_ms;
    if (ev == ButtonEvent::Double) {
      page_ = BasePage::Events;
      event_idx_ = 0;
    } else if (ev == ButtonEvent::LongHold) {
      page_ = BasePage::RfMonitor;
    } else {
      page_ = BasePage::Status;
    }
    return;
  }

  wake_ms_ = now_ms;
  switch (ev) {
    case ButtonEvent::Short:
      switch (page_) {
        case BasePage::Status:
          page_ = BasePage::Stats;
          break;
        case BasePage::Stats:
          page_ = BasePage::NetInfo;
          break;
        case BasePage::NetInfo:
          page_ = BasePage::Status;
          break;
        case BasePage::Events:
          if (event_count > 0) event_idx_ = (event_idx_ + 1) % event_count;
          break;
        case BasePage::RfMonitor:
          page_ = BasePage::Status;
          break;
      }
      break;
    case ButtonEvent::Double:
      if (page_ == BasePage::Events) {
        page_ = BasePage::Status;
      } else {
        page_ = BasePage::Events;
        event_idx_ = 0;
      }
      break;
    case ButtonEvent::LongHold:
      if (page_ == BasePage::RfMonitor)
        page_ = BasePage::Status;
      else
        page_ = BasePage::RfMonitor;
      break;
    case ButtonEvent::None:
      break;
  }
}

void BaseUiController::tick(size_t event_count, uint32_t now_ms) {
  if (event_count == 0)
    event_idx_ = 0;
  else if (event_idx_ >= event_count)
    event_idx_ = event_count - 1;

  if (!on_ || dimmed_) return;
  uint32_t limit = (page_ == BasePage::RfMonitor) ? kMonitorTimeoutMs : kDefaultTimeoutMs;
  if ((uint32_t)(now_ms - wake_ms_) >= limit) {
    dimmed_ = true;
    dim_ms_ = now_ms;
    page_ = BasePage::Status;
    event_idx_ = 0;
  }
}

uint8_t BaseUiController::burnInShiftY(uint32_t now_ms) const {
  if (!dimmed_) return 0;
  static constexpr uint8_t kSeq[4] = {0, 1, 2, 1};
  uint32_t step = (uint32_t)(now_ms - dim_ms_) / kBurnInShiftMs;
  return kSeq[step & 3u];
}

}  // namespace sm
