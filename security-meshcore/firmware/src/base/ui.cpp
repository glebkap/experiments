#include "ui.h"

#include <stdio.h>

namespace {

constexpr uint32_t kRedrawMs = 200;
constexpr uint32_t kHoldRedrawMs = 50;

void drawKeyVal(OledDisplay& d, int y, const char* key, const char* val) {
  d.text(0, y, key);
  d.textRight(y, val);
}

void drawKeyNum(OledDisplay& d, int y, const char* key, unsigned long val) {
  char buf[16];
  snprintf(buf, sizeof buf, "%lu", val);
  drawKeyVal(d, y, key, buf);
}

}  // namespace

bool BaseUi::begin(uint32_t now_ms) {
  ctrl_.begin(now_ms);
  bool ok = disp_.begin(true);
  drawn_ = false;
  draw_ms_ = now_ms;
  return ok;
}

void BaseUi::onHoldProgress(bool holding, uint32_t now_ms) {
  bool was_dim = ctrl_.isDimmed();
  ctrl_.onHoldProgress(holding, now_ms);
  syncDisplay(now_ms);
  if (was_dim && !ctrl_.isDimmed()) drawn_ = false;
}

void BaseUi::onButton(sm::ButtonEvent ev, size_t event_count, uint32_t now_ms) {
  ctrl_.onButton(ev, event_count, now_ms);
  syncDisplay(now_ms);
  if (ev != sm::ButtonEvent::None) drawn_ = false;
}

void BaseUi::syncDisplay(uint32_t now_ms) {
  if (!disp_.isOk()) return;
  disp_.setPower(ctrl_.isOn());
  disp_.setDimmed(ctrl_.isDimmed());
  disp_.setShiftY(ctrl_.burnInShiftY(now_ms));
}

void BaseUi::loop(uint32_t now_ms, const BaseUiView& v) {
  size_t ev_cnt = v.core != nullptr ? v.core->eventLogCount() : 0;
  ctrl_.tick(ev_cnt, now_ms);
  syncDisplay(now_ms);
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

void BaseUi::compose(const BaseUiView& v) {
  disp_.clear();
  if (!v.provisioned && !v.fatal_fault) {
    drawUnprovisioned(v);
  } else {
    switch (ctrl_.page()) {
      case sm::BasePage::Status:
        drawStatus(v);
        break;
      case sm::BasePage::Stats:
        drawStats(v);
        break;
      case sm::BasePage::NetInfo:
        drawNetInfo(v);
        break;
      case sm::BasePage::Events:
        drawEvents(v);
        break;
      case sm::BasePage::RfMonitor:
        drawRfMonitor(v);
        break;
    }
  }
  if (v.hold_active) {
    const char* lbl =
        (ctrl_.page() == sm::BasePage::RfMonitor) ? "Hold: Exit monitor" : "Hold: RF monitor";
    disp_.drawHoldOverlay(lbl, v.hold_pct);
  }
}

void BaseUi::drawUnprovisioned(const BaseUiView& v) {
  disp_.text(0, 0, "BASE RECEIVER");
  disp_.hline(9);
  disp_.textCenter(20, "Not provisioned");
  drawKeyVal(disp_, 38, "USB:", v.usb_ok ? "OK" : "NONE");
  disp_.textCenter(54, "Use configurator");
}

void BaseUi::drawStatus(const BaseUiView& v) {
  disp_.text(0, 0, "BASE RECEIVER");
  if (v.provisioned) {
    char id_buf[12];
    snprintf(id_buf, sizeof id_buf, "ID:%u", (unsigned)v.base_id);
    disp_.textRight(0, id_buf);
  }
  disp_.hline(9);

  if (v.fatal_fault) {
    drawKeyVal(disp_, 13, "Store:", "FAULT");
    drawKeyVal(disp_, 23, "USB:", v.usb_ok ? "OK" : "NONE");
    disp_.textCenter(42, "Reboot in 30s");
    return;
  }

  drawKeyVal(disp_, 13, "Radio:", v.radio_ok ? "OK" : "FAULT");
  drawKeyVal(disp_, 23, "USB:", v.usb_ok ? "OK" : "NONE");
  const char* sc_st = "WAIT";
  if (v.stalled)
    sc_st = "STALL";
  else if (v.sc_ok)
    sc_st = "OK";
  else if (v.sc_ever_ack)
    sc_st = "LOST";
  drawKeyVal(disp_, 33, "SC link:", sc_st);
  drawKeyNum(disp_, 43, "Devices 24h:", (unsigned long)v.devices_24h);
  drawKeyNum(disp_, 53, "SC queue:", (unsigned long)v.sc_queue);
}

void BaseUi::drawStats(const BaseUiView& v) {
  disp_.text(0, 0, "STATS (24H)");
  disp_.hline(9);
  drawKeyNum(disp_, 13, "Received:", (unsigned long)v.stats.received);
  drawKeyNum(disp_, 23, "Duplicates:", (unsigned long)v.stats.duplicates);
  drawKeyNum(disp_, 33, "Sent to SC:", (unsigned long)v.stats.sent_to_sc);
  drawKeyNum(disp_, 43, "SC errors:", (unsigned long)v.stats.sc_errors);
  drawKeyNum(disp_, 53, "Radio errors:", (unsigned long)v.stats.radio_errors);
}

void BaseUi::drawNetInfo(const BaseUiView& v) {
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
  snprintf(s, sizeof s, "R%02uL%u", (unsigned)v.rr, (unsigned)v.line);
  disp_.textRight(53, s);
}

void BaseUi::drawEvents(const BaseUiView& v) {
  char s[32];
  size_t cnt = v.core != nullptr ? v.core->eventLogCount() : 0;
  disp_.text(0, 0, "EVENTS");
  if (cnt == 0) {
    disp_.textRight(0, "0/0");
    disp_.hline(9);
    disp_.textCenter(28, "No events yet");
    disp_.textCenter(54, "2x PRG: back");
    return;
  }

  size_t idx = ctrl_.eventIndex();
  if (idx >= cnt) idx = cnt - 1;
  snprintf(s, sizeof s, "%u/%u", (unsigned)(idx + 1), (unsigned)cnt);
  disp_.textRight(0, s);
  disp_.hline(9);

  sm::BaseEventView ev{};
  if (!v.core->eventLogAt(idx, &ev)) return;

  snprintf(s, sizeof s, "Obj: %04u", (unsigned)ev.object);
  disp_.text(0, 13, s);

  char q = ev.qual == sm::QUAL_RESTORE ? 'R' : 'E';
  if (ev.zone > 0) {
    snprintf(s, sizeof s, "%c%03u Zone: %03u", q, (unsigned)ev.code, (unsigned)ev.zone);
  } else if (ev.part > 0) {
    snprintf(s, sizeof s, "%c%03u Part: %02u", q, (unsigned)ev.code, (unsigned)ev.part);
  } else {
    snprintf(s, sizeof s, "%c%03u System", q, (unsigned)ev.code);
  }
  disp_.text(0, 23, s);

  disp_.text(0, 33, sm::cidLabel(ev.qual, ev.code));

  if (ev.has_rssi)
    snprintf(s, sizeof s, "RSSI: %d dBm", (int)ev.rssi);
  else
    snprintf(s, sizeof s, "RSSI: --");
  disp_.text(0, 43, s);

  const char* sc = ev.sc_acked ? "SC: ACKed" : (v.stalled ? "SC: stalled" : "SC: queued");
  disp_.text(0, 53, sc);
}

void BaseUi::drawRfMonitor(const BaseUiView& v) {
  char s[32];
  disp_.text(0, 0, "RF MONITOR");
  if (v.core != nullptr && v.core->rfRxCount() > 0) {
    snprintf(s, sizeof s, "#%lu", (unsigned long)v.core->rfRxCount());
    disp_.textRight(0, s);
  } else {
    disp_.textRight(0, "LIVE");
  }
  disp_.hline(9);

  size_t cnt = v.core != nullptr ? v.core->rfLogCount() : 0;
  if (cnt == 0) {
    disp_.textCenter(28, "Waiting packets...");
    disp_.textCenter(54, "1x PRG: back");
    return;
  }

  size_t rows = cnt < 4 ? cnt : 4;
  for (size_t i = 0; i < rows; i++) {
    sm::RfPacketEntry e{};
    if (!v.core->rfLogAt(i, &e)) break;
    char snr[12];
    sm::formatSnr(e.snr_db10, snr, sizeof snr);
    if (e.object > 0)
      snprintf(s, sizeof s, "%04u %4d dBm %5s", (unsigned)e.object, (int)e.rssi, snr);
    else
      snprintf(s, sizeof s, "HS1  %4d dBm %5s", (int)e.rssi, snr);
    disp_.text(0, 14 + (int)i * 12, s);
  }
}
