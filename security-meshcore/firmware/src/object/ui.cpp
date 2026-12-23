#include "ui.h"

#include <stdio.h>

namespace {

constexpr uint32_t kRedrawMs = 200;
constexpr uint32_t kHoldRedrawMs = 50;

}  // namespace

bool Ui::begin(uint16_t screen_s, uint32_t now_ms) {
  ctrl_.begin(screen_s, now_ms);
  if (ctrl_.alwaysOff()) {
    disp_.begin(false);
    return false;
  }
  bool ok = disp_.begin(true);
  drawn_ = false;
  draw_ms_ = now_ms;
  return ok;
}

void Ui::onHoldProgress(bool holding, uint32_t now_ms) {
  bool was_on = ctrl_.isOn();
  ctrl_.onHoldProgress(holding, now_ms);
  syncPower();
  if (!was_on && ctrl_.isOn()) drawn_ = false;
}

sm::ObjectUiAction Ui::handleButton(sm::ButtonEvent ev, bool configured, uint32_t now_ms) {
  sm::ObjectUiAction act = ctrl_.handleButton(ev, configured, now_ms);
  syncPower();
  if (ev != sm::ButtonEvent::None) drawn_ = false;
  return act;
}

void Ui::startLinkTest(uint32_t target_evno, uint32_t epoch, uint32_t start_attempts, bool radio_ok,
                       uint32_t now_ms) {
  ctrl_.startLinkTest(target_evno, epoch, start_attempts, radio_ok, now_ms);
  drawn_ = false;
}

void Ui::updateLinkTest(const sm::ObjectStatus& st, bool has_rx, int16_t last_rssi,
                        uint8_t fast_retries, uint32_t now_ms) {
  ctrl_.updateLinkTest(st, has_rx, last_rssi, fast_retries,
                       sm::ObjectUiController::kDefaultTestTimeoutMs, now_ms);
}

void Ui::syncPower() {
  if (!disp_.isOk()) return;
  disp_.setPower(ctrl_.isOn());
}

void Ui::loop(uint32_t now_ms, const UiView& v) {
  ctrl_.tick(v.configured, now_ms);
  syncPower();
  if (!disp_.isOn()) return;

  uint32_t period = v.hold_active ? kHoldRedrawMs : kRedrawMs;
  if (!drawn_ || (uint32_t)(now_ms - draw_ms_) >= period) {
    compose(v);
    disp_.commitFrame();
    drawn_ = true;
    draw_ms_ = now_ms;
  }
  disp_.flushOnePage();
}

void Ui::compose(const UiView& v) {
  disp_.clear();
  sm::ObjectPage p = ctrl_.page();
  if (!v.configured && p != sm::ObjectPage::Diag1 && p != sm::ObjectPage::Diag2) {
    drawUnconfigured(v);
  } else {
    switch (p) {
      case sm::ObjectPage::Status:
        drawStatus(v);
        break;
      case sm::ObjectPage::Radio:
        drawRadio(v);
        break;
      case sm::ObjectPage::RfDiag:
        drawRfDiag(v);
        break;
      case sm::ObjectPage::Repeaters:
        drawRepeaters(v);
        break;
      case sm::ObjectPage::TxPower:
        drawTxPower(v);
        break;
      case sm::ObjectPage::NetInfo:
        drawNetInfo(v);
        break;
      case sm::ObjectPage::Diag1:
        drawDiag(v, 0);
        break;
      case sm::ObjectPage::Diag2:
        drawDiag(v, 1);
        break;
      case sm::ObjectPage::LinkTest:
        drawLinkTest();
        break;
    }
  }
  if (v.hold_active) {
    const char* hold_label = "Not configured";
    if (v.configured) {
      hold_label = (p == sm::ObjectPage::TxPower) ? "Hold: Step TX dBm" : "Hold: Link test";
    }
    disp_.drawHoldOverlay(hold_label, v.hold_pct);
  }
}

void Ui::drawUnconfigured(const UiView& v) {
  char s[32];
  disp_.text(0, 0, "OBJECT DEVICE");
  disp_.hline(9);
  disp_.textCenter(22, "Not configured");
  if (v.batt_mv > 0) {
    snprintf(s, sizeof s, "Bat: %u.%02uV", (unsigned)(v.batt_mv / 1000),
             (unsigned)((v.batt_mv % 1000) / 10));
    disp_.text(0, 42, s);
    snprintf(s, sizeof s, "%u%%", (unsigned)sm::batteryPercent(v.batt_mv));
    disp_.textRight(42, s);
  }
  disp_.text(0, 55, "2x PRG: loop diag");
}

void Ui::drawStatus(const UiView& v) {
  char s[32];
  snprintf(s, sizeof s, "Obj %04u B%u", (unsigned)v.object, (unsigned)v.base_id);
  disp_.text(0, 0, s);

  if (v.keys == 0) {
    disp_.textRight(0, "ARMED");
  } else if (v.keys == 1) {
    disp_.textRight(0, v.keys_armed != 0 ? "ARMED" : "DISARM");
  } else {
    snprintf(s, sizeof s, "ARM %u/%u", (unsigned)v.keys_armed, (unsigned)v.keys);
    disp_.textRight(0, s);
  }

  disp_.hline(9);

  // Входы: если задействованы только 1..7 — рисуем 7 колонок с подписями;
  // если активен хотя бы один из 8..12 — рисуем 2 ряда значков (верхний 1..7, нижний 8..12).
  bool ext_active = false;
  for (uint8_t i = 7; i < sm::INPUT_COUNT; i++) {
    if (v.purpose[i] != sm::Purpose::Off) {
      ext_active = true;
      break;
    }
  }
  auto drawIcon = [&](uint8_t idx, int ix, int iy) {
    if (v.purpose[idx] == sm::Purpose::Off) {
      disp_.drawDash(ix, iy);
    } else {
      switch (v.in[idx]) {
        case sm::Loop::Normal:
          disp_.drawCheck(ix, iy);
          break;
        case sm::Loop::Alarm:
          disp_.drawBang(ix, iy);
          break;
        case sm::Loop::Open:
          disp_.drawOpen(ix, iy);
          break;
        case sm::Loop::Short:
          disp_.drawCross(ix, iy);
          break;
      }
    }
  };
  if (!ext_active) {
    for (uint8_t i = 0; i < 7 && i < sm::INPUT_COUNT; i++) {
      int col_x = 1 + i * 18;
      char d[2] = {(char)('1' + i), '\0'};
      disp_.text(col_x + 6, 11, d);
      drawIcon(i, col_x + 5, 21);
    }
  } else {
    for (uint8_t i = 0; i < 7 && i < sm::INPUT_COUNT; i++) {
      int col_x = 1 + i * 18;
      drawIcon(i, col_x + 5, 11);
      if (i + 7 < sm::INPUT_COUNT) drawIcon((uint8_t)(i + 7), col_x + 5, 21);
    }
  }

  if (!v.radio_ok) {
    disp_.text(0, 32, "Radio: FAULT");
  } else if (v.ever_acked) {
    char age[12];
    sm::formatAge(v.ack_age_s, age, sizeof age);
    if (age[0] == '>')
      snprintf(s, sizeof s, "Link: %s", age);
    else
      snprintf(s, sizeof s, "Link: %s ago", age);
    disp_.text(0, 32, s);
  } else {
    disp_.text(0, 32, "Link: none");
  }

  if (v.batt_mv > 0) {
    snprintf(s, sizeof s, "Bat: %u.%02uV", (unsigned)(v.batt_mv / 1000),
             (unsigned)((v.batt_mv % 1000) / 10));
    disp_.text(0, 44, s);
    snprintf(s, sizeof s, "%u%%", (unsigned)sm::batteryPercent(v.batt_mv));
    disp_.textRight(44, s);
  } else {
    disp_.text(0, 44, "Bat: --");
  }

  snprintf(s, sizeof s, "Queue: %u", (unsigned)v.queued);
  disp_.text(0, 55, s);
}

void Ui::drawRadio(const UiView& v) {
  char s[32];
  disp_.text(0, 0, "RADIO LINK");
  if (!v.radio_ok) disp_.textRight(0, "FAULT");
  disp_.hline(9);

  disp_.text(0, 13, "Signal:");
  disp_.drawSignalBars(48, 13, sm::signalBars(v.has_rx, v.last_rssi));

  if (v.has_rx) {
    snprintf(s, sizeof s, "RSSI: %d dBm", (int)v.last_rssi);
    disp_.text(0, 23, s);
    char snr[12];
    sm::formatSnr(v.last_snr_db10, snr, sizeof snr);
    snprintf(s, sizeof s, "SNR: %s dB", snr);
    disp_.text(0, 33, s);
  } else {
    disp_.text(0, 23, "RSSI: --");
    disp_.text(0, 33, "SNR: --");
  }

  if (v.ever_acked) {
    char age[12];
    sm::formatAge(v.ack_age_s, age, sizeof age);
    snprintf(s, sizeof s, "Last ACK: %s", age);
    disp_.text(0, 43, s);
  } else {
    disp_.text(0, 43, "Last ACK: --");
  }

  snprintf(s, sizeof s, "Retries: %u", (unsigned)v.retries);
  disp_.text(0, 53, s);
}

void Ui::drawRfDiag(const UiView& v) {
  char s[32];
  disp_.text(0, 0, "RF DIAG");
  if (!v.rdiag.radio_ok) {
    disp_.textRight(0, "FAULT");
  } else {
    snprintf(s, sizeof s, "%s %s", v.rdiag.radio_asleep ? "SLP" : "RX",
             v.rdiag.lna_on ? "LNA" : "BYP");
    disp_.textRight(0, s);
  }
  disp_.hline(9);

  sm::formatObjectHealth(v.odiag, v.rdiag, s, sizeof s);
  disp_.text(0, 12, s);

  if (v.rdiag.has_noise) {
    snprintf(s, sizeof s, "Noise: %d dBm", (int)v.rdiag.noise_dbm);
  } else {
    snprintf(s, sizeof s, "Noise: --");
  }
  disp_.text(0, 23, s);
  if (v.rdiag.err_flags != 0) {
    snprintf(s, sizeof s, "E%02X", (unsigned)v.rdiag.err_flags);
    disp_.textRight(23, s);
  }

  unsigned long rx_ok = (unsigned long)(v.rdiag.lora_rx_ok > 9999 ? 9999 : v.rdiag.lora_rx_ok);
  unsigned long crc_e = (unsigned long)(v.rdiag.lora_crc_err > 9999 ? 9999 : v.rdiag.lora_crc_err);
  unsigned long tx_n = (unsigned long)(v.rdiag.lora_tx > 9999 ? 9999 : v.rdiag.lora_tx);
  snprintf(s, sizeof s, "RF:%lu C:%lu T:%lu", rx_ok, crc_e, tx_n);
  disp_.text(0, 33, s);

  unsigned long hs1 = (unsigned long)(v.odiag.hs1_sent > 999 ? 999 : v.odiag.hs1_sent);
  unsigned long hs2 = (unsigned long)(v.odiag.hs2_ok > 999 ? 999 : v.odiag.hs2_ok);
  unsigned long ack = (unsigned long)(v.odiag.ack_ok > 999 ? 999 : v.odiag.ack_ok);
  snprintf(s, sizeof s, "HS:%lu/%lu ACK:%lu", hs1, hs2, ack);
  disp_.text(0, 43, s);

  if (v.odiag.wrong_base_rx > 0) {
    snprintf(s, sizeof s, "OtherB:%u (%lu)", (unsigned)v.odiag.last_wrong_base_id,
             (unsigned long)(v.odiag.wrong_base_rx > 999 ? 999 : v.odiag.wrong_base_rx));
  } else if (v.odiag.pending && v.odiag.next_try_s > 0) {
    snprintf(s, sizeof s, "Ch:%lu Next:%lus",
             (unsigned long)(v.rdiag.ch_rx > 999 ? 999 : v.rdiag.ch_rx),
             (unsigned long)v.odiag.next_try_s);
  } else {
    snprintf(s, sizeof s, "Ch:%lu Q:%u S:%s",
             (unsigned long)(v.rdiag.ch_rx > 999 ? 999 : v.rdiag.ch_rx),
             (unsigned)v.odiag.queued, v.odiag.sess_ready ? "OK" : "--");
  }
  disp_.text(0, 53, s);
}

void Ui::drawRepeaters(const UiView& v) {
  char s[32];
  disp_.text(0, 0, "REPEATERS");
  snprintf(s, sizeof s, "%u", (unsigned)v.repeater_count);
  disp_.textRight(0, s);
  disp_.hline(9);

  if (v.repeater_count == 0) {
    disp_.textCenter(24, "Listening...");
    disp_.textCenter(38, "No repeaters yet");
    return;
  }

  size_t shown = v.repeater_count > 4 ? 4 : v.repeater_count;
  for (size_t i = 0; i < shown; i++) {
    const sm::RepeaterEntry& r = v.repeaters[i];
    int y = 13 + (int)i * 12;
    char id_str[14];
    if (r.name[0] != '\0') {
      snprintf(id_str, sizeof id_str, "%.7s", r.name);
    } else {
      static constexpr char kHex[] = "0123456789ABCDEF";
      size_t k = 0;
      for (uint8_t b = 0; b < r.hash_len && b < 3; b++) {
        id_str[k++] = kHex[r.hash[b] >> 4];
        id_str[k++] = kHex[r.hash[b] & 0x0Fu];
      }
      id_str[k] = '\0';
    }
    disp_.text(0, y, id_str);

    char snr[10];
    sm::formatSnr(r.snr_db10, snr, sizeof snr);
    snprintf(s, sizeof s, "%ddBm %s", (int)r.rssi, snr);
    disp_.textRight(y, s);
  }
}

void Ui::drawTxPower(const UiView& v) {
  char s[32];
  char pbuf[20];
  disp_.text(0, 0, "TX POWER");
  disp_.textRight(0, v.tx_mode == sm::TxPowerMode::Auto ? "AUTO" : "MANUAL");
  disp_.hline(9);

  sm::formatTxPower(v.actual_tx_dbm, pbuf, sizeof pbuf);
  snprintf(s, sizeof s, "Now: %s", pbuf);
  disp_.text(0, 14, s);

  if (v.tx_mode == sm::TxPowerMode::Auto) {
    snprintf(s, sizeof s, "Cap: %d dBm (auto)", (int)v.max_tx_dbm);
  } else {
    snprintf(s, sizeof s, "Set: %d dBm (manual)", (int)v.manual_tx_dbm);
  }
  disp_.text(0, 26, s);

  disp_.text(0, 42, "2x PRG: Manual/Auto");
  disp_.text(0, 53, "Hold 3s: Step dBm");
}

void Ui::drawNetInfo(const UiView& v) {
  char s[32];
  char a[20];
  char b[16];
  disp_.text(0, 0, "RF / NET");
  disp_.textRight(0, "v" SM_FW_VERSION);
  disp_.hline(9);

  sm::formatFreqMhz(v.net.freq_khz, a, sizeof a);
  sm::formatBwKhz(v.net.bw_hz100, b, sizeof b);
  disp_.text(0, 13, a);
  disp_.textRight(13, b);

  snprintf(s, sizeof s, "SF%u CR4/%u", (unsigned)v.net.sf, (unsigned)v.net.cr);
  disp_.text(0, 23, s);
  snprintf(s, sizeof s, "Path:%uB", (unsigned)v.net.path_hash_size);
  disp_.textRight(23, s);

  sm::formatTxPower(v.actual_tx_dbm, a, sizeof a);
  snprintf(s, sizeof s, "TX: %s", a);
  disp_.text(0, 33, s);

  sm::formatRegionShort(v.net.region, a, sizeof a);
  snprintf(s, sizeof s, "Reg: %s", a);
  disp_.text(0, 43, s);

  sm::formatNetId(v.net.base_pub, a, sizeof a);
  disp_.text(0, 53, a);
  snprintf(s, sizeof s, "Obj:%04u", (unsigned)v.object);
  disp_.textRight(53, s);
}

void Ui::drawDiag(const UiView& v, uint8_t page_idx) {
  char s[32];
  disp_.text(0, 0, "LOOP DIAG");
  snprintf(s, sizeof s, "%u/2", (unsigned)(page_idx + 1));
  disp_.textRight(0, s);
  disp_.hline(9);

  uint8_t first = page_idx == 0 ? 0 : 4;
  uint8_t last = page_idx == 0 ? 4 : (sm::INPUT_COUNT < 7 ? (uint8_t)sm::INPUT_COUNT : 7);
  for (uint8_t i = first; i < last; i++) {
    int y = 13 + (i - first) * 12;
    const char* ctype = v.configured
                            ? (v.purpose[i] == sm::Purpose::Off ? "OFF"
                                                                : sm::contactShortName(v.contact[i]))
                            : "RAW";
    const char* st = "--";
    if (v.configured && v.purpose[i] != sm::Purpose::Off) {
      if (v.purpose[i] == sm::Purpose::ArmKey)
        st = v.part_armed[i] ? "ARM" : "DIS";
      else
        st = sm::loopShortName(v.in[i]);
    }
    if (i < 2) {
      snprintf(s, sizeof s, "%u %-4s %-3s %u.%02uV", (unsigned)(i + 1), ctype, st,
               (unsigned)(v.mv[i] / 1000), (unsigned)((v.mv[i] % 1000) / 10));
    } else {
      snprintf(s, sizeof s, "%u %-4s %-3s %s", (unsigned)(i + 1), ctype, st,
               v.mv[i] >= 1650 ? "HIGH" : "LOW");
    }
    disp_.text(0, y, s);
  }
  if (page_idx == 1) disp_.text(0, 54, "1x:next  2x:back");
}

void Ui::drawLinkTest() {
  char s[32];
  const sm::LinkTestView& t = ctrl_.linkTest();
  disp_.textCenter(0, "LINK TEST");
  disp_.hline(9);

  unsigned long tenths = (unsigned long)(t.elapsed_ms / 100);
  switch (t.state) {
    case sm::LinkTestState::Idle:
    case sm::LinkTestState::Pending:
      disp_.textCenter(16, "Sending E601...");
      snprintf(s, sizeof s, "Time: %lu.%lus", tenths / 10, tenths % 10);
      disp_.text(8, 34, s);
      snprintf(s, sizeof s, "Attempt: %u", (unsigned)t.attempt);
      disp_.text(8, 46, s);
      break;
    case sm::LinkTestState::Success:
      disp_.drawCheck(14, 14);
      disp_.text(26, 14, "Base ACKed");
      snprintf(s, sizeof s, "Time: %lu.%lus", tenths / 10, tenths % 10);
      disp_.text(8, 26, s);
      if (t.has_rssi)
        snprintf(s, sizeof s, "RSSI: %d dBm", (int)t.rssi);
      else
        snprintf(s, sizeof s, "RSSI: --");
      disp_.text(8, 36, s);
      snprintf(s, sizeof s, "Attempt: %u", (unsigned)t.attempt);
      disp_.text(8, 46, s);
      disp_.textCenter(56, "(base ACK, not SC)");
      break;
    case sm::LinkTestState::Timeout:
      disp_.drawCross(8, 16);
      disp_.text(20, 16, "No base reply");
      snprintf(s, sizeof s, "Time: %lu.%lus", tenths / 10, tenths % 10);
      disp_.text(8, 32, s);
      snprintf(s, sizeof s, "Attempts: %u", (unsigned)t.attempt);
      disp_.text(8, 44, s);
      disp_.textCenter(56, "1x PRG: back");
      break;
    case sm::LinkTestState::RadioFault:
      disp_.textCenter(26, "Radio FAULT");
      disp_.textCenter(54, "1x PRG: back");
      break;
    case sm::LinkTestState::QueueFail:
      disp_.textCenter(26, "Queue full/err");
      disp_.textCenter(54, "1x PRG: back");
      break;
  }
}
