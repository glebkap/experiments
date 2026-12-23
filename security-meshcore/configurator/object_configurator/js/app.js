// Главный контроллер веб-конфигуратора MeshCore Охрана.
// Хранит в localStorage ТОЛЬКО код сети (SMN1-…); секрет (SMS1-…) никогда не сохраняется.

import {
  formatNetcode,
  parseNetcode,
  parseSecret,
  secretMatchesNetcode,
  createNetwork,
  radioWarnings,
  formatNetSummary,
  formatTxPowerLabel,
  TX_POWER_MIN_DBM,
  TX_POWER_MAX_DBM,
  TX_POWER_OPTIONS,
} from "./netcode.js";
import {
  INPUT_COUNT,
  INPUT_PINS,
  PURPOSES,
  CONTACTS,
  defaultCfg,
  cloneCfg,
  parseStrictInt,
  validateCfg,
  validateBaseProvision,
  detectArmMode,
  applyArmMode,
  loopLabel,
  explainError,
} from "./cfg.js";
import { DeviceSerial, webSerialSupported, requestBoardPort } from "./serial.js";
import { loadFirmwareManifest, fetchFirmwareSegments, flashEsp32S3, eraseEsp32S3Flash } from "./flasher.js";

const STORAGE_NET_KEY = "sm_netcode_v1";
const STATE_POLL_MS = 1000;

const $ = (id) => document.getElementById(id);

const appState = {
  netcode: "",
  netParsed: null,
  manifest: null,
  // Объектовый прибор
  objPort: null,
  objSerial: new DeviceSerial(),
  objInfo: null,
  objCfg: defaultCfg(123),
  objState: null,
  objPollTimer: null,
  objPollGen: 0,
  objBusy: false,
  // Пультовой (базовый) прибор
  basePort: null,
  baseSerial: new DeviceSerial(),
  baseInfo: null,
  baseBusy: false,
  baseBadgeClass: "badge-muted",
  baseNetEdited: false,
};

// -------------------- Инициализация --------------------

function populateTxSelect(sel, defaultDbm = 14) {
  if (!sel) return;
  sel.textContent = "";
  for (const opt of TX_POWER_OPTIONS) {
    const o = document.createElement("option");
    o.value = String(opt.dbm);
    o.textContent = opt.label;
    sel.appendChild(o);
  }
  setTxSelectValue(sel, defaultDbm);
}

function populateArmPinSelect(sel) {
  if (!sel) return;
  sel.textContent = "";
  for (const pin of INPUT_PINS) {
    const o = document.createElement("option");
    o.value = String(pin.num);
    o.textContent = `Вход ${pin.num} (GPIO${pin.gpio}, ${pin.header})`;
    if (pin.num === 3) o.selected = true;
    sel.appendChild(o);
  }
}

function setTxSelectValue(sel, dbm) {
  if (!sel || !Number.isInteger(dbm)) return;
  const clamped = Math.max(TX_POWER_MIN_DBM, Math.min(TX_POWER_MAX_DBM, dbm));
  sel.value = String(clamped);
}

function renderRadioWarnings(el, freqKhz, txDbm) {
  if (!el) return;
  const warns = Number.isFinite(freqKhz) && Number.isFinite(txDbm) ? radioWarnings({ freqKhz, txDbm }) : [];
  if (warns.length > 0) {
    el.textContent = "";
    for (const w of warns) {
      const d = document.createElement("div");
      d.textContent = w;
      el.appendChild(d);
    }
    el.classList.remove("hidden");
  } else {
    el.classList.add("hidden");
  }
}

function init() {
  if (!webSerialSupported()) {
    $("browser-warning")?.classList.remove("hidden");
  }

  populateTxSelect($("cfg-tx"), 14);
  populateTxSelect($("base-tx"), 14);
  populateTxSelect($("nn-tx"), 14);
  populateArmPinSelect($("arm-input-select"));

  setupTabs();
  if ($("net-pill")) setupNetworkBar();
  if ($("tab-object")) setupObjectTab();
  if ($("tab-base")) setupBaseTab();
  if ($("tab-newnet")) setupNewNetTab();

  loadSavedNetcode();
  if ($("tab-object")) {
    renderInputsTable();
    syncFormFromCfg();
  }

  loadFirmwareManifest().then((m) => {
    appState.manifest = m;
    updateFirmwareBadges();
  });
}

function formatFwInfo(info) {
  const secTags = [];
  if (info.kv_enc) secTags.push("NVS шифр.");
  if (info.flash_enc) secTags.push("Flash шифр.");
  const secSuffix = secTags.length ? ` · ${secTags.join(", ")}` : "";
  return `${info.fw} v${info.ver} (${info.provisioned ? "настроен" : "не настроен"})${secSuffix}`;
}

function parseHexAddress(raw) {
  const s = String(raw || "").trim();
  if (!/^(0x)?[0-9a-f]+$/i.test(s)) return NaN;
  return parseInt(s, 16);
}

function setupTabs() {
  const buttons = Array.from(document.querySelectorAll(".tab"));
  const activate = (target, focusBtn = false) => {
    buttons.forEach((b) => {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
      b.tabIndex = active ? 0 : -1;
      if (active && focusBtn) b.focus();
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("hidden", p.id !== `tab-${target}`);
    });
  };
  buttons.forEach((btn, idx) => {
    btn.tabIndex = btn.classList.contains("active") ? 0 : -1;
    btn.addEventListener("click", () => activate(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
      e.preventDefault();
      let nextIdx = idx;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % buttons.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + buttons.length) % buttons.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = buttons.length - 1;
      activate(buttons[nextIdx].dataset.tab, true);
    });
  });
}

// -------------------- Верхняя панель сети (SMN1-…) --------------------

function loadSavedNetcode() {
  try {
    const saved = localStorage.getItem(STORAGE_NET_KEY);
    if (saved) applyNetcode(saved, false);
  } catch {
    // localStorage может быть запрещён
  }
}

function applyNetcode(raw, persist = true) {
  const trimmed = raw.trim();
  const parsed = parseNetcode(trimmed);
  appState.netcode = trimmed;
  appState.netParsed = parsed;
  if (persist) {
    try {
      localStorage.setItem(STORAGE_NET_KEY, trimmed);
    } catch {
      // игнорируем
    }
  }
  const badge = $("net-status-badge");
  if (badge) {
    badge.textContent = "Код сети сохранён";
    badge.className = "badge badge-ok";
  }
  const summary = $("net-summary");
  if (summary) summary.textContent = formatNetSummary(parsed);
  const baseNet = $("base-net");
  if (baseNet && (!appState.baseNetEdited || !baseNet.value.trim())) {
    baseNet.value = trimmed;
    setTxSelectValue($("base-tx"), parsed.txDbm);
    renderRadioWarnings($("base-radio-warnings"), parsed.freqKhz, parsed.txDbm);
  }
  setTxSelectValue($("cfg-tx"), parsed.txDbm);
  renderRadioWarnings($("cfg-radio-warnings"), parsed.freqKhz, parsed.txDbm);
  if ($("tab-object")) updateObjectButtons();
}

function setupNetworkBar() {
  $("btn-edit-net").addEventListener("click", () => {
    $("global-net-input").value = appState.netcode;
    $("global-net-error").classList.add("hidden");
    $("net-editor").classList.remove("hidden");
    $("global-net-input").focus();
  });

  $("btn-cancel-net").addEventListener("click", () => {
    $("net-editor").classList.add("hidden");
  });

  $("btn-save-net").addEventListener("click", () => {
    const errEl = $("global-net-error");
    try {
      applyNetcode($("global-net-input").value, true);
      errEl.classList.add("hidden");
      $("net-editor").classList.add("hidden");
    } catch (e) {
      errEl.textContent = `Неверный код сети: ${e.message}`;
      errEl.classList.remove("hidden");
    }
  });
}

function updateFirmwareBadges() {
  const m = appState.manifest;
  const objBadge = $("obj-fw-bundle-badge");
  const baseBadge = $("base-fw-bundle-badge");
  if (objBadge) {
    if (m && m.object) {
      objBadge.textContent = `Образ v${m.object.version || "?"} готов`;
      objBadge.className = "badge badge-ok";
    } else {
      objBadge.textContent = "Образ не собран (make all)";
      objBadge.className = "badge badge-warn";
    }
  }
  if (baseBadge) {
    if (m && m.base) {
      baseBadge.textContent = `Образ v${m.base.version || "?"} готов`;
      baseBadge.className = "badge badge-ok";
    } else {
      baseBadge.textContent = "Образ не собран (make all)";
      baseBadge.className = "badge badge-warn";
    }
  }
}

// -------------------- Вкладка 1: Объектовый прибор --------------------

function setupObjectTab() {
  appState.objSerial.setOnDisconnect(() => {
    stopObjectPolling();
    appState.objPort = null;
    appState.objInfo = null;
    appState.objState = null;
    clearLiveCells();
    $("obj-wrong-fw").classList.add("hidden");
    updateObjectConnectionUI("Отключено (USB отсоединён)", "badge-warn");
  });

  $("btn-obj-connect").addEventListener("click", () => connectObject(false));
  $("btn-obj-connect-all").addEventListener("click", () => connectObject(true));
  $("btn-obj-reboot")?.addEventListener("click", rebootObjectDevice);
  $("btn-obj-disconnect").addEventListener("click", disconnectObject);

  $("btn-obj-flash").addEventListener("click", () => flashObjectFromBundle());
  $("btn-obj-flash-manual").addEventListener("click", () => flashObjectManual());
  $("btn-obj-erase-flash")?.addEventListener("click", () => eraseObjectFullFlash());

  $("btn-obj-read").addEventListener("click", readObjectConfig);
  $("btn-obj-save").addEventListener("click", () => saveObjectConfig(false));
  $("btn-obj-save-drop-queue").addEventListener("click", () => saveObjectConfig(true));
  $("btn-obj-cancel-drop").addEventListener("click", () => $("obj-queue-conflict").classList.add("hidden"));
  $("btn-obj-erase").addEventListener("click", eraseObjectDevice);

  // Режим охраны (радиокнопки + выбор входа)
  document.querySelectorAll('input[name="arm-mode"]').forEach((el) => {
    el.addEventListener("change", onArmControlChanged);
  });
  $("arm-input-select").addEventListener("change", onArmControlChanged);

  $("toggle-advanced-inputs").addEventListener("change", (e) => {
    const show = e.target.checked;
    document.querySelectorAll(".adv-col").forEach((el) => el.classList.toggle("hidden", !show));
  });

  const updateObjWarnings = () => {
    if (!$("cfg-tx")) return;
    const freqKhz = appState.netParsed ? appState.netParsed.freqKhz : 868950;
    const txDbm = parseStrictInt($("cfg-tx").value);
    renderRadioWarnings($("cfg-radio-warnings"), freqKhz, txDbm);
  };
  $("cfg-tx")?.addEventListener("change", updateObjWarnings);
  updateObjWarnings();
}

function updateObjectConnectionUI(text, badgeClass) {
  const badge = $("obj-conn-badge");
  badge.textContent = text;
  badge.className = `badge ${badgeClass}`;
  const connected = appState.objSerial.isOpen;
  $("btn-obj-disconnect").classList.toggle("hidden", !connected);
  if ($("btn-obj-reboot")) $("btn-obj-reboot").classList.toggle("hidden", !connected && !appState.objPort);
  $("obj-device-status").classList.toggle("hidden", !connected);
  updateObjectButtons();
}

function updateObjectButtons() {
  const busy = appState.objBusy;
  const readyObject =
    appState.objSerial.isOpen && !busy && appState.objInfo && appState.objInfo.fw === "object";
  $("btn-obj-connect").disabled = busy;
  $("btn-obj-connect-all").disabled = busy;
  $("btn-obj-disconnect").disabled = busy;
  if ($("btn-obj-reboot")) $("btn-obj-reboot").disabled = busy || (!appState.objSerial.isOpen && !appState.objPort);
  $("btn-obj-flash").disabled = busy;
  $("btn-obj-flash-manual").disabled = busy;
  if ($("btn-obj-erase-flash")) $("btn-obj-erase-flash").disabled = busy;
  $("btn-obj-read").disabled = !readyObject || !appState.objInfo.provisioned;
  $("btn-obj-save").disabled = !readyObject;
  $("btn-obj-erase").disabled = !readyObject;
}

async function connectObject(allPorts) {
  if (appState.objBusy) return;
  clearObjectAlerts();
  try {
    const port = await requestBoardPort({ allPorts });
    if (appState.baseSerial.isOpen && appState.basePort === port) {
      await disconnectBase();
    }
    stopObjectPolling();
    await appState.objSerial.open(port);
    appState.objPort = port;
    updateObjectConnectionUI("Подключено", "badge-ok");
    await probeObjectDevice();
  } catch (e) {
    if (e && e.name === "NotFoundError") return; // пользователь закрыл диалог выбора порта
    showObjError(`Не удалось открыть порт: ${e.message || e}`);
  }
}

async function disconnectObject() {
  if (appState.objBusy) return;
  stopObjectPolling();
  await appState.objSerial.close();
  appState.objPort = null;
  appState.objInfo = null;
  appState.objState = null;
  clearLiveCells();
  updateObjectConnectionUI("Не подключено", "badge-muted");
  $("obj-wrong-fw").classList.add("hidden");
}

async function rebootObjectDevice() {
  if (appState.objBusy) return;
  const port = appState.objPort;
  if (!port) return;
  clearObjectAlerts();
  appState.objBusy = true;
  stopObjectPolling();
  updateObjectConnectionUI("Перезагрузка…", "badge-warn");
  try {
    if (!appState.objSerial.isOpen) {
      await appState.objSerial.open(port);
    }
    await appState.objSerial.hardReset();
    // Закрываем и заново открываем порт после аппаратного сброса, как при физическом переподключении USB.
    await appState.objSerial.close();
    await new Promise((res) => setTimeout(res, 1200));
    await appState.objSerial.open(port);
    updateObjectConnectionUI("Подключено", "badge-ok");
    try {
      await appState.objSerial.waitForInfo(10000);
    } catch {
      // probeObjectDevice покажет статус, если прошивка не ответила
    }
    await probeObjectDevice();
    showObjOk("Устройство аппаратно перезагружено и подключено заново.");
  } catch (e) {
    showObjError(`Ошибка перезагрузки: ${e.message || e}`);
    updateObjectConnectionUI(
      appState.objSerial.isOpen ? "Подключено" : "Не подключено",
      appState.objSerial.isOpen ? "badge-ok" : "badge-warn"
    );
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
  }
}

async function probeObjectDevice() {
  const wrongEl = $("obj-wrong-fw");
  wrongEl.classList.add("hidden");
  try {
    const info = await appState.objSerial.request({ cmd: "info" }, 3000);
    appState.objInfo = info;
    if (!info || info.ok !== true) {
      showObjError(explainError(info?.err, info));
      updateObjectButtons();
      return;
    }
    $("obj-fw-info").textContent = formatFwInfo(info);
    $("obj-dev-pub").textContent = info.dev_pub ? `${info.dev_pub.slice(0, 12)}…` : "создастся при записи";

    if (info.fw !== "object") {
      wrongEl.textContent =
        `На этой плате прошивка «${info.fw}», а не объектового прибора. ` +
        `Прошейте её объектовой прошивкой (шаг 2) или откройте конфигуратор базовой станции (base.html).`;
      wrongEl.classList.remove("hidden");
      updateObjectButtons();
      return;
    }

    updateObjectButtons();
    if (info.provisioned) {
      await readObjectConfig();
    }
    startObjectPolling();
  } catch {
    appState.objInfo = null;
    $("obj-fw-info").textContent = "Нет ответа (чистая плата или другая прошивка)";
    $("obj-dev-pub").textContent = "—";
    wrongEl.textContent =
      "Плата не отвечает на протокол настройки — возможно, на ней заводская прошивка или настроенный базовый. " +
      "Нажмите «Прошить объектовый прибор» на шаге 2.";
    wrongEl.classList.remove("hidden");
    updateObjectButtons();
  }
}

function startObjectPolling() {
  stopObjectPolling();
  const gen = ++appState.objPollGen;
  const step = async () => {
    await pollObjectStateOnce(gen);
    if (gen !== appState.objPollGen) return;
    if (!appState.objSerial.isOpen || appState.objBusy || appState.objInfo?.fw !== "object") return;
    appState.objPollTimer = setTimeout(step, STATE_POLL_MS);
  };
  step();
}

function stopObjectPolling() {
  appState.objPollGen++;
  if (appState.objPollTimer) {
    clearTimeout(appState.objPollTimer);
    appState.objPollTimer = null;
  }
}

async function pollObjectStateOnce(gen = appState.objPollGen) {
  if (!appState.objSerial.isOpen || appState.objBusy || !appState.objInfo || appState.objInfo.fw !== "object") {
    return;
  }
  try {
    const st = await appState.objSerial.request({ cmd: "state" }, 2000);
    if (gen !== appState.objPollGen || !appState.objSerial.isOpen) return;
    if (st && st.ok === true) {
      appState.objState = st;
      renderObjectLiveState(st);
    }
  } catch {
    // пропускаем единичный таймаут опроса
  }
}

function renderObjectLiveState(st) {
  const link = st.link || {};
  let linkText = "нет связи";
  if (link.radio === false) {
    linkText = "ОТКАЗ РАДИО";
  } else if (link.ready) {
    const age = link.last_ack_s == null ? "—" : `${link.last_ack_s} с назад`;
    linkText = `OK (ACK: ${age}, оч.: ${link.queued ?? 0})`;
  } else {
    linkText = `ожидание (оч.: ${link.queued ?? 0})`;
  }
  $("obj-link-info").textContent = linkText;
  $("obj-batt-info").textContent = st.batt_mv != null ? `${(st.batt_mv / 1000).toFixed(2)} В (${st.batt_mv} мВ)` : "—";

  const armList = Array.isArray(st.arm) ? st.arm : [];
  if (armList.length === 0) {
    $("obj-arm-info").textContent = appState.objInfo?.provisioned ? "всегда под охраной" : "—";
  } else {
    $("obj-arm-info").textContent = armList
      .map((a) => `разд.${a.part}: ${a.armed ? "ВЗЯТ" : "снят"}`)
      .join(", ");
  }

  const armByInput = new Map(armList.map((a) => [a.input, a]));
  for (let i = 0; i < INPUT_COUNT; i++) {
    const cell = $(`live-${i}`);
    if (!cell) continue;
    const state = st.inputs?.[i];
    const mv = st.mv?.[i];
    const armInfo = armByInput.get(i + 1);

    let badgeClass = "badge-muted";
    let label = loopLabel(state);
    if (armInfo) {
      label = armInfo.armed ? "ВЗЯТ" : "СНЯТ";
      badgeClass = armInfo.armed ? "badge-ok" : "badge-warn";
    } else if (state === "normal") {
      badgeClass = "badge-ok";
    } else if (state === "alarm") {
      badgeClass = "badge-danger";
    } else if (state === "open" || state === "short") {
      badgeClass = "badge-warn";
    }

    cell.textContent = "";
    const badge = document.createElement("span");
    badge.className = `badge ${badgeClass}`;
    badge.textContent = label;
    cell.appendChild(badge);
    if (mv != null) {
      const mvEl = document.createElement("span");
      mvEl.className = "live-mv";
      mvEl.textContent = `${mv} мВ`;
      cell.appendChild(mvEl);
    }
  }
}

function clearLiveCells() {
  for (let i = 0; i < INPUT_COUNT; i++) {
    const cell = $(`live-${i}`);
    if (cell) cell.innerHTML = `<span class="badge badge-muted">—</span>`;
  }
}

async function readObjectConfig() {
  if (appState.objBusy) return;
  clearObjectAlerts();
  appState.objBusy = true;
  stopObjectPolling();
  updateObjectButtons();
  try {
    const r = await appState.objSerial.request({ cmd: "get" }, 3000);
    if (!r || r.ok !== true) {
      showObjError(explainError(r?.err, r));
      return;
    }
    let netDiffNote = "";
    let deviceNet = null;
    if (r.net) {
      try {
        deviceNet = parseNetcode(r.net);
      } catch {
        // игнорируем
      }
    }
    if (r.net && !appState.netcode) {
      try {
        applyNetcode(r.net, true);
      } catch {
        // игнорируем
      }
    } else if (deviceNet && appState.netParsed) {
      const sameNet =
        deviceNet.freqKhz === appState.netParsed.freqKhz &&
        deviceNet.bwHz100 === appState.netParsed.bwHz100 &&
        deviceNet.sf === appState.netParsed.sf &&
        deviceNet.cr === appState.netParsed.cr &&
        deviceNet.region === appState.netParsed.region &&
        deviceNet.basePub.every((b, idx) => b === appState.netParsed.basePub[idx]);
      if (!sameNet) {
        netDiffNote = " Внимание: прибор настроен на другую сеть (при записи переведётся в текущую сеть из верхней панели).";
      }
    }
    if (deviceNet) {
      setTxSelectValue($("cfg-tx"), deviceNet.txDbm);
      renderRadioWarnings($("cfg-radio-warnings"), deviceNet.freqKhz, deviceNet.txDbm);
    }
    if (r.cfg) {
      appState.objCfg = cloneCfg(r.cfg);
      syncFormFromCfg();
      showObjOk(`Настройки объекта ${r.cfg.object} прочитаны с прибора.${netDiffNote}`);
    }
  } catch (e) {
    showObjError(`Ошибка чтения настроек: ${e.message || e}`);
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
    if (appState.objSerial.isOpen && appState.objInfo?.fw === "object") {
      startObjectPolling();
    }
  }
}

function renderInputsTable() {
  const tbody = $("inputs-tbody");
  tbody.innerHTML = "";
  const showAdv = $("toggle-advanced-inputs").checked;

  for (const pin of INPUT_PINS) {
    const i = pin.idx;
    const tr = document.createElement("tr");
    tr.id = `input-row-${i}`;

    const purposeOpts = PURPOSES.map((p) => `<option value="${p.id}">${p.label}</option>`).join("");
    const contactOpts = CONTACTS.map((c) => `<option value="${c.id}">${c.label}</option>`).join("");

    tr.innerHTML = `
      <td><strong>${pin.num}</strong><div class="muted small">GPIO${pin.gpio} (${pin.header})</div></td>
      <td><select id="in-purpose-${i}" aria-label="Вход ${pin.num}: назначение">${purposeOpts}</select></td>
      <td><select id="in-contact-${i}" aria-label="Вход ${pin.num}: контакт">${contactOpts}</select></td>
      <td><input type="number" id="in-zone-${i}" min="1" max="999" value="${pin.num}" aria-label="Вход ${pin.num}: зона"></td>
      <td><input type="number" id="in-part-${i}" min="0" max="99" value="1" aria-label="Вход ${pin.num}: раздел"></td>
      <td class="adv-col ${showAdv ? "" : "hidden"}"><input type="number" id="in-deb-${i}" min="50" max="5000" value="300" aria-label="Вход ${pin.num}: антидребезг, мс"></td>
      <td class="adv-col ${showAdv ? "" : "hidden"}"><input type="number" id="in-mins-${i}" min="0" max="3600" value="30" aria-label="Вход ${pin.num}: мин. интервал, с"></td>
      <td class="adv-col ${showAdv ? "" : "hidden"}"><input type="checkbox" id="in-rest-${i}" checked aria-label="Вход ${pin.num}: восстановление"></td>
      <td class="adv-col ${showAdv ? "" : "hidden"}"><input type="number" id="in-code-${i}" min="0" max="999" value="0" aria-label="Вход ${pin.num}: код CID"></td>
      <td class="live-cell" id="live-${i}"><span class="badge badge-muted">—</span></td>
    `;
    tbody.appendChild(tr);

    $(`in-purpose-${i}`).addEventListener("change", () => {
      readFormIntoCfg();
      updateInputRowDisabledStates();
      syncArmControlsFromCfg();
    });
    $(`in-contact-${i}`).addEventListener("change", () => {
      readFormIntoCfg();
      syncArmControlsFromCfg();
    });
  }
}

function updateInputRowDisabledStates() {
  for (let i = 0; i < INPUT_COUNT; i++) {
    const p = $(`in-purpose-${i}`).value;
    const isOff = p === "off";
    const tr = $(`input-row-${i}`);
    tr.classList.toggle("row-off", isOff);
    $(`in-contact-${i}`).disabled = isOff;
    $(`in-zone-${i}`).disabled = isOff;
    $(`in-part-${i}`).disabled = isOff;
    $(`in-deb-${i}`).disabled = isOff;
    $(`in-mins-${i}`).disabled = isOff;
    $(`in-rest-${i}`).disabled = isOff;
    $(`in-code-${i}`).disabled = p !== "custom";
    if (p === "custom" && Number($(`in-code-${i}`).value) === 0) {
      $(`in-code-${i}`).value = "140";
    }
  }
}

function syncFormFromCfg() {
  const c = appState.objCfg;
  $("cfg-object").value = c.object;
  if ($("cfg-base-id")) $("cfg-base-id").value = c.base_id ?? 1;
  $("cfg-test-min").value = c.test_min;
  $("cfg-retries").value = c.retries;
  $("cfg-batt-mv").value = c.batt_mv;
  $("cfg-screen-s").value = c.screen_s;

  for (let i = 0; i < INPUT_COUNT; i++) {
    const x = c.inputs[i];
    $(`in-purpose-${i}`).value = x.purpose;
    $(`in-contact-${i}`).value = x.contact;
    $(`in-zone-${i}`).value = x.zone;
    $(`in-part-${i}`).value = x.part;
    $(`in-deb-${i}`).value = x.debounce_ms;
    $(`in-mins-${i}`).value = x.min_s;
    $(`in-rest-${i}`).checked = Boolean(x.restore);
    $(`in-code-${i}`).value = x.code ?? 0;
  }
  updateInputRowDisabledStates();
  syncArmControlsFromCfg();
}

function readFormIntoCfg() {
  const c = {
    object: parseStrictInt($("cfg-object").value),
    base_id: $("cfg-base-id") ? parseStrictInt($("cfg-base-id").value) : 1,
    test_min: parseStrictInt($("cfg-test-min").value),
    retries: parseStrictInt($("cfg-retries").value),
    batt_mv: parseStrictInt($("cfg-batt-mv").value),
    screen_s: parseStrictInt($("cfg-screen-s").value),
    inputs: [],
  };
  for (let i = 0; i < INPUT_COUNT; i++) {
    const purpose = $(`in-purpose-${i}`).value;
    const isOff = purpose === "off";
    const safeInt = (id, fallback, min, max) => {
      const v = parseStrictInt($(id).value);
      if (isOff && (!Number.isInteger(v) || v < min || v > max)) return fallback;
      return v;
    };
    c.inputs.push({
      purpose,
      contact: $(`in-contact-${i}`).value,
      zone: safeInt(`in-zone-${i}`, i + 1, 0, 65535),
      part: safeInt(`in-part-${i}`, 1, 0, 255),
      debounce_ms: safeInt(`in-deb-${i}`, 300, 0, 65535),
      restore: Boolean($(`in-rest-${i}`).checked),
      min_s: safeInt(`in-mins-${i}`, 30, 0, 65535),
      code: purpose === "custom" ? parseStrictInt($(`in-code-${i}`).value) : 0,
    });
  }
  appState.objCfg = c;
  return c;
}

function syncArmControlsFromCfg() {
  const det = detectArmMode(appState.objCfg);
  document.querySelectorAll('input[name="arm-mode"]').forEach((el) => {
    el.checked = el.value === det.mode;
  });
  $("arm-pin-row").classList.toggle("hidden", det.mode !== "high" && det.mode !== "low");
  if (det.input) $("arm-input-select").value = String(det.input);
}

function onArmControlChanged() {
  readFormIntoCfg();
  const checked = document.querySelector('input[name="arm-mode"]:checked');
  if (!checked) return;
  const mode = checked.value;
  const pinNum = parseInt($("arm-input-select").value, 10);
  appState.objCfg = applyArmMode(appState.objCfg, mode, pinNum);
  syncFormFromCfg();
}

async function saveObjectConfig(dropQueue) {
  clearObjectAlerts();
  $("obj-queue-conflict").classList.add("hidden");

  if (!appState.netcode || !appState.netParsed) {
    showObjError("Сначала задайте код сети SMN1-… в верхней панели (код сети создаётся в базовом конфигураторе).");
    $("net-editor").classList.remove("hidden");
    return;
  }
  const cfg = readFormIntoCfg();
  const check = validateCfg(cfg);
  if (!check.ok) {
    showObjError(check.error);
    return;
  }

  let netToSend = appState.netcode;
  if ($("cfg-tx")) {
    const txDbm = parseStrictInt($("cfg-tx").value);
    if (!Number.isInteger(txDbm) || txDbm < TX_POWER_MIN_DBM || txDbm > TX_POWER_MAX_DBM) {
      showObjError(`Выберите корректную мощность передатчика (${TX_POWER_MIN_DBM}…${TX_POWER_MAX_DBM} дБм).`);
      return;
    }
    netToSend = formatNetcode({ ...appState.netParsed, txDbm });
  }

  const req = { cmd: "set", net: netToSend, cfg };
  if (dropQueue) req.queue = "drop";

  appState.objBusy = true;
  stopObjectPolling();
  updateObjectButtons();

  try {
    const r = await appState.objSerial.request(req, 5000);
    if (!r || r.ok !== true) {
      if (r && r.err === "queue_not_empty") {
        $("obj-queue-conflict-text").textContent = explainError(r.err, r);
        $("obj-queue-conflict").classList.remove("hidden");
      } else {
        showObjError(explainError(r?.err, r));
      }
      return;
    }

    showObjOk(`Настройки записаны. Прибор ${cfg.object} перезапускается…`);
    await new Promise((res) => setTimeout(res, 1200));
    try {
      appState.objInfo = await appState.objSerial.waitForInfo(15000);
      $("obj-fw-info").textContent = formatFwInfo(appState.objInfo);
      $("obj-dev-pub").textContent = appState.objInfo.dev_pub ? `${appState.objInfo.dev_pub.slice(0, 12)}…` : "—";
      showObjOk(`Прибор ${String(cfg.object).padStart(4, "0")} готов. Отправьте тест кнопкой на плате или проверьте входы.`);
    } catch {
      showObjOk(`Настройки объекта ${cfg.object} записаны. Прибор перезапустился.`);
    }
  } catch (e) {
    showObjError(`Ошибка записи: ${e.message || e}`);
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
    if (appState.objSerial.isOpen && appState.objInfo?.fw === "object") {
      startObjectPolling();
    }
  }
}

async function eraseObjectDevice() {
  if (appState.objBusy) return;
  if (!confirm("Стереть ключ прибора, настройки и очередь событий?")) return;
  clearObjectAlerts();
  appState.objBusy = true;
  stopObjectPolling();
  updateObjectButtons();
  try {
    const r = await appState.objSerial.request({ cmd: "erase" }, 5000);
    if (!r || r.ok !== true) {
      showObjError(explainError(r?.err, r));
      return;
    }
    showObjOk("Прибор стёрт, ожидание перезапуска…");
    await new Promise((res) => setTimeout(res, 1200));
    try {
      appState.objInfo = await appState.objSerial.waitForInfo(15000);
      $("obj-fw-info").textContent = formatFwInfo(appState.objInfo);
      $("obj-dev-pub").textContent = "создастся при записи";
      showObjOk("Ключ, настройки и очередь прибора стерты.");
    } catch {
      showObjOk("Ключ, настройки и очередь прибора стерты. Прибор перезапустился.");
    }
  } catch (e) {
    showObjError(`Ошибка стирания: ${e.message || e}`);
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
    if (appState.objSerial.isOpen && appState.objInfo?.fw === "object") {
      startObjectPolling();
    }
  }
}

async function flashObjectFromBundle() {
  if (appState.objBusy) return;
  clearObjectAlerts();
  if (!appState.manifest?.object) {
    showObjError("В папке firmware/ нет собранного образа object.bin. Запустите make all или выберите .bin вручную.");
    return;
  }
  try {
    const segments = await fetchFirmwareSegments("object", appState.manifest);
    await runObjectFlash(segments, $("obj-flash-erase").checked);
  } catch (e) {
    showObjError(`Не удалось загрузить прошивку: ${e.message || e}`);
  }
}

async function flashObjectManual() {
  if (appState.objBusy) return;
  clearObjectAlerts();
  const file = $("obj-manual-bin").files?.[0];
  if (!file) {
    showObjError("Выберите .bin файл прошивки.");
    return;
  }
  const addr = parseHexAddress($("obj-manual-addr").value);
  if (!Number.isFinite(addr) || addr < 0) {
    showObjError("Неверный адрес flash (для единого образа укажите 0x0).");
    return;
  }
  const eraseAll = $("obj-flash-erase").checked;
  if (eraseAll && addr !== 0) {
    showObjError(
      "Полная очистка flash при записи одного файла по адресу != 0x0 сотрёт загрузчик и таблицу разделов. " +
      "Снимите флажок очистки или укажите объединённый образ по адресу 0x0."
    );
    return;
  }
  const data = new Uint8Array(await file.arrayBuffer());
  await runObjectFlash([{ address: addr, data, name: file.name }], eraseAll);
}

async function runObjectFlash(segments, eraseAll) {
  if (appState.objBusy) return;
  let port = appState.objPort;
  if (!port) {
    try {
      port = await requestBoardPort();
      appState.objPort = port;
    } catch (e) {
      if (e && e.name === "NotFoundError") return;
      showObjError(`Не удалось выбрать порт: ${e.message || e}`);
      return;
    }
  }

  appState.objBusy = true;
  stopObjectPolling();
  updateObjectButtons();

  const wrap = $("obj-flash-progress-wrap");
  const fill = $("obj-flash-progress");
  const bar = fill.parentElement;
  const status = $("obj-flash-status");
  const logEl = $("obj-flash-log");
  wrap.classList.remove("hidden");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  fill.style.width = "0%";
  if (bar) bar.setAttribute("aria-valuenow", "0");
  status.textContent = "Подготовка…";

  try {
    if (appState.objSerial.isOpen) await appState.objSerial.close();
    if (appState.baseSerial.isOpen && appState.basePort === port) await disconnectBase();
    await flashEsp32S3(port, segments, {
      eraseAll,
      onProgress(pct, text) {
        fill.style.width = `${pct}%`;
        if (bar) bar.setAttribute("aria-valuenow", String(pct));
        status.textContent = `${pct}% — ${text}`;
      },
      onLog(chunk) {
        logEl.textContent += chunk;
        logEl.scrollTop = logEl.scrollHeight;
      },
    });
    status.textContent = "Готово! Ожидание запуска прошивки…";
    await new Promise((res) => setTimeout(res, 1500));
    await appState.objSerial.open(port);
    updateObjectConnectionUI("Подключено", "badge-ok");
    try {
      await appState.objSerial.waitForInfo(10000);
    } catch {
      // probeObjectDevice покажет статус, если прошивка не ответила
    }
    await probeObjectDevice();
    showObjOk("Объектовая прошивка успешно записана.");
  } catch (e) {
    showObjError(`Ошибка прошивки: ${e.message || e}`);
    status.textContent = "Ошибка прошивки";
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
  }
}

async function eraseObjectFullFlash() {
  if (appState.objBusy) return;
  if (
    !confirm(
      "Полностью стереть всю flash-память платы (прошивку, загрузчик, ключ прибора, настройки и очередь)?\n" +
      "После очистки плату нужно будет прошить заново."
    )
  ) {
    return;
  }
  clearObjectAlerts();
  let port = appState.objPort;
  if (!port) {
    try {
      port = await requestBoardPort();
      appState.objPort = port;
    } catch (e) {
      if (e && e.name === "NotFoundError") return;
      showObjError(`Не удалось выбрать порт: ${e.message || e}`);
      return;
    }
  }

  appState.objBusy = true;
  stopObjectPolling();
  updateObjectButtons();

  const wrap = $("obj-flash-progress-wrap");
  const fill = $("obj-flash-progress");
  const bar = fill.parentElement;
  const status = $("obj-flash-status");
  const logEl = $("obj-flash-log");
  wrap.classList.remove("hidden");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  fill.style.width = "0%";
  if (bar) bar.setAttribute("aria-valuenow", "0");
  status.textContent = "Подготовка к полной очистке flash…";

  try {
    if (appState.objSerial.isOpen) await appState.objSerial.close();
    if (appState.baseSerial.isOpen && appState.basePort === port) await disconnectBase();
    await eraseEsp32S3Flash(port, {
      onProgress(pct, text) {
        fill.style.width = `${pct}%`;
        if (bar) bar.setAttribute("aria-valuenow", String(pct));
        status.textContent = `${pct}% — ${text}`;
      },
      onLog(chunk) {
        logEl.textContent += chunk;
        logEl.scrollTop = logEl.scrollHeight;
      },
    });
    appState.objInfo = null;
    appState.objState = null;
    clearLiveCells();
    $("obj-wrong-fw").classList.add("hidden");
    updateObjectConnectionUI("Flash стёрта (нет прошивки)", "badge-warn");
    status.textContent = "Flash полностью очищена";
    showObjOk("Вся flash-память платы полностью стёрта. Теперь нажмите «Прошить объектовый прибор».");
  } catch (e) {
    showObjError(`Ошибка полной очистки flash: ${e.message || e}`);
    status.textContent = "Ошибка очистки flash";
  } finally {
    appState.objBusy = false;
    updateObjectButtons();
  }
}

function clearObjectAlerts() {
  $("obj-action-error").classList.add("hidden");
  $("obj-action-ok").classList.add("hidden");
}
function showObjError(msg) {
  const el = $("obj-action-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}
function showObjOk(msg) {
  const el = $("obj-action-ok");
  el.textContent = msg;
  el.classList.remove("hidden");
}

// -------------------- Вкладка 2: Пультовой прибор (базовый) --------------------

function setupBaseTab() {
  appState.baseSerial.setOnDisconnect(() => {
    appState.basePort = null;
    appState.baseInfo = null;
    updateBaseUI("Отключено", "badge-warn");
  });

  $("btn-base-connect").addEventListener("click", () => connectBase(false));
  $("btn-base-connect-all").addEventListener("click", () => connectBase(true));
  $("btn-base-reboot")?.addEventListener("click", rebootBaseDevice);
  $("btn-base-disconnect").addEventListener("click", disconnectBase);

  $("btn-base-flash").addEventListener("click", flashBaseFromBundle);
  $("btn-base-flash-manual").addEventListener("click", flashBaseManual);
  $("btn-base-provision").addEventListener("click", provisionBaseDevice);
  const updateBaseWarnings = () => {
    const txDbm = parseStrictInt($("base-tx")?.value || "");
    let freqKhz = 868950;
    try {
      freqKhz = parseNetcode($("base-net").value.trim()).freqKhz;
    } catch {
      if (appState.netParsed) freqKhz = appState.netParsed.freqKhz;
    }
    renderRadioWarnings($("base-radio-warnings"), freqKhz, txDbm);
  };

  $("base-net").addEventListener("input", () => {
    appState.baseNetEdited = true;
    try {
      const p = parseNetcode($("base-net").value.trim());
      setTxSelectValue($("base-tx"), p.txDbm);
    } catch {
      // неполный ввод
    }
    updateBaseWarnings();
  });
  $("base-tx")?.addEventListener("change", updateBaseWarnings);
  updateBaseWarnings();

  $("btn-toggle-secret").addEventListener("click", () => {
    const inp = $("base-secret");
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    $("btn-toggle-secret").textContent = show ? "Скрыть" : "Показать";
  });
}

function updateBaseUI(text, badgeClass) {
  const badge = $("base-conn-badge");
  badge.textContent = text;
  badge.className = `badge ${badgeClass}`;
  appState.baseBadgeClass = badgeClass;
  const busy = appState.baseBusy;
  const hasPort = appState.baseSerial.isOpen || Boolean(appState.basePort);
  $("btn-base-disconnect").classList.toggle("hidden", !appState.baseSerial.isOpen);
  if ($("btn-base-reboot")) $("btn-base-reboot").classList.toggle("hidden", !hasPort);
  $("btn-base-connect").disabled = busy;
  $("btn-base-connect-all").disabled = busy;
  $("btn-base-disconnect").disabled = busy;
  if ($("btn-base-reboot")) $("btn-base-reboot").disabled = busy || !hasPort;
  $("btn-base-flash").disabled = busy;
  $("btn-base-flash-manual").disabled = busy;
  const canProvision =
    appState.baseSerial.isOpen &&
    !busy &&
    appState.baseInfo &&
    appState.baseInfo.fw === "base" &&
    appState.baseInfo.provisioned === false;
  $("btn-base-provision").disabled = !canProvision;
}

async function connectBase(allPorts) {
  if (appState.baseBusy) return;
  clearBaseAlerts();
  try {
    const port = await requestBoardPort({ allPorts });
    if (appState.objSerial.isOpen && appState.objPort === port) {
      await disconnectObject();
    }
    await appState.baseSerial.open(port);
    appState.basePort = port;
    updateBaseUI("Подключено", "badge-ok");
    await probeBaseDevice();
  } catch (e) {
    if (e && e.name === "NotFoundError") return;
    showBaseError(`Не удалось открыть порт: ${e.message || e}`);
  }
}

async function disconnectBase() {
  if (appState.baseBusy) return;
  await appState.baseSerial.close();
  appState.basePort = null;
  appState.baseInfo = null;
  updateBaseUI("Не подключено", "badge-muted");
}

async function rebootBaseDevice() {
  if (appState.baseBusy) return;
  const port = appState.basePort;
  if (!port) return;
  clearBaseAlerts();
  appState.baseBusy = true;
  updateBaseUI("Перезагрузка…", "badge-warn");
  try {
    if (!appState.baseSerial.isOpen) {
      await appState.baseSerial.open(port);
    }
    await appState.baseSerial.hardReset();
    await appState.baseSerial.close();
    await new Promise((res) => setTimeout(res, 1200));
    await appState.baseSerial.open(port);
    let gotInfo = false;
    try {
      await appState.baseSerial.waitForInfo(5000);
      gotInfo = true;
    } catch {
      // Настроенная база после аппаратного сброса стартует сразу в режиме Sur-Gard (JSON нет).
    }
    if (gotInfo) {
      await probeBaseDevice();
      showBaseOk("Устройство аппаратно перезагружено и подключено заново.");
    } else {
      await appState.baseSerial.close();
      appState.baseInfo = null;
      updateBaseUI("Перезагружен (режим Sur-Gard)", "badge-ok");
      showBaseOk("Базовый прибор аппаратно перезагружен (работает в режиме Sur-Gard).");
    }
  } catch (e) {
    showBaseError(`Ошибка перезагрузки: ${e.message || e}`);
    updateBaseUI(
      appState.baseSerial.isOpen ? "Подключено" : "Не подключено",
      appState.baseSerial.isOpen ? "badge-ok" : "badge-warn"
    );
  } finally {
    appState.baseBusy = false;
    updateBaseUI($("base-conn-badge").textContent, appState.baseBadgeClass);
  }
}

async function probeBaseDevice() {
  try {
    const info = await appState.baseSerial.request({ cmd: "info" }, 3000);
    appState.baseInfo = info;
    if (info && info.ok === true && info.fw === "base" && !info.provisioned) {
      const secTags = [];
      if (info.kv_enc) secTags.push("NVS шифр.");
      if (info.flash_enc) secTags.push("Flash шифр.");
      const secSuffix = secTags.length ? ` · ${secTags.join(", ")}` : "";
      updateBaseUI(`Базовый v${info.ver} (чистый)${secSuffix}`, "badge-ok");
      showBaseOk("Плата готова к однократной настройке базового прибора.");
    } else if (info && info.ok === true) {
      updateBaseUI(formatFwInfo(info), "badge-warn");
      showBaseError(
        `На плате прошивка «${info.fw}» (${info.provisioned ? "настроен" : "не настроен"}). ` +
        `Для настройки базового нажмите «Прошить базовый» (для сброса прежних данных отметьте «Стереть flash перед записью»).`
      );
    }
  } catch {
    appState.baseInfo = null;
    updateBaseUI("Нет ответа JSON", "badge-warn");
    showBaseError(
      "Плата не отвечает на протокол настройки (возможно, это уже настроенный базовый в режиме Sur-Gard или чистая плата). " +
      "Нажмите «Прошить базовый» для обновления без сброса настроек либо отметьте «Стереть flash перед записью» для полной перенастройки."
    );
  }
}

async function flashBaseFromBundle() {
  if (appState.baseBusy) return;
  clearBaseAlerts();
  if (!appState.manifest?.base) {
    showBaseError("В папке firmware/ нет собранного образа base.bin. Запустите make all или выберите .bin вручную.");
    return;
  }
  try {
    const segments = await fetchFirmwareSegments("base", appState.manifest);
    const eraseAll = Boolean($("base-flash-erase")?.checked);
    await runBaseFlash(segments, eraseAll);
  } catch (e) {
    showBaseError(`Не удалось загрузить прошивку: ${e.message || e}`);
  }
}

async function flashBaseManual() {
  if (appState.baseBusy) return;
  clearBaseAlerts();
  const file = $("base-manual-bin").files?.[0];
  if (!file) {
    showBaseError("Выберите единый .bin файл прошивки базового прибора.");
    return;
  }
  const addr = parseHexAddress($("base-manual-addr").value);
  if (!Number.isFinite(addr) || addr < 0) {
    showBaseError("Неверный адрес flash (для единого образа укажите 0x0).");
    return;
  }
  const eraseAll = Boolean($("base-flash-erase")?.checked);
  if (eraseAll && addr !== 0) {
    showBaseError(
      "Полная очистка flash при записи файла по адресу != 0x0 сотрёт загрузчик и таблицу разделов. " +
      "Снимите флажок очистки или укажите единый образ по адресу 0x0."
    );
    return;
  }
  const data = new Uint8Array(await file.arrayBuffer());
  await runBaseFlash([{ address: addr, data, name: file.name }], eraseAll);
}

async function runBaseFlash(segments, eraseAll = false) {
  if (appState.baseBusy) return;
  let port = appState.basePort;
  if (!port) {
    try {
      port = await requestBoardPort();
      appState.basePort = port;
    } catch (e) {
      if (e && e.name === "NotFoundError") return;
      showBaseError(`Не удалось выбрать порт: ${e.message || e}`);
      return;
    }
  }

  appState.baseBusy = true;
  updateBaseUI("Прошивка…", "badge-warn");

  const wrap = $("base-flash-progress-wrap");
  const fill = $("base-flash-progress");
  const bar = fill.parentElement;
  const status = $("base-flash-status");
  const logEl = $("base-flash-log");
  wrap.classList.remove("hidden");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  fill.style.width = "0%";
  if (bar) bar.setAttribute("aria-valuenow", "0");
  status.textContent = eraseAll ? "Очистка flash и запись…" : "Запись прошивки без сброса настроек…";

  try {
    if (appState.baseSerial.isOpen) await appState.baseSerial.close();
    if (appState.objSerial.isOpen && appState.objPort === port) await disconnectObject();
    await flashEsp32S3(port, segments, {
      eraseAll,
      onProgress(pct, text) {
        fill.style.width = `${pct}%`;
        if (bar) bar.setAttribute("aria-valuenow", String(pct));
        status.textContent = `${pct}% — ${text}`;
      },
      onLog(chunk) {
        logEl.textContent += chunk;
        logEl.scrollTop = logEl.scrollHeight;
      },
    });
    status.textContent = "Готово! Ожидание запуска базовой прошивки…";
    await new Promise((res) => setTimeout(res, 1500));
    await appState.baseSerial.open(port);
    let gotInfo = false;
    try {
      await appState.baseSerial.waitForInfo(eraseAll ? 10000 : 5000);
      gotInfo = true;
    } catch {
      // Настроенная база при обновлении без eraseAll сразу стартует в режиме Sur-Gard (JSON нет).
    }
    if (gotInfo || eraseAll) {
      await probeBaseDevice();
    } else {
      await appState.baseSerial.close();
      appState.baseInfo = null;
      updateBaseUI("Прошит (режим Sur-Gard)", "badge-ok");
      showBaseOk(
        "Базовая прошивка обновлена без сброса настроек: прибор уже настроен и перезапустился в режим Sur-Gard (ключи и очередь сохранены). " +
        "Для повторной настройки отметьте «Стереть flash перед записью»."
      );
    }
    status.textContent = "Прошивка завершена";
  } catch (e) {
    showBaseError(`Ошибка прошивки базового: ${e.message || e}`);
    status.textContent = "Ошибка прошивки";
  } finally {
    appState.baseBusy = false;
    updateBaseUI(
      appState.baseSerial.isOpen || appState.baseBadgeClass === "badge-ok"
        ? $("base-conn-badge").textContent
        : "Не подключено",
      appState.baseSerial.isOpen || appState.baseBadgeClass === "badge-ok"
        ? appState.baseBadgeClass
        : "badge-muted"
    );
  }
}

async function provisionBaseDevice() {
  clearBaseAlerts();
  const secretStr = $("base-secret").value.trim();
  const netStr = $("base-net").value.trim();
  const baseId = parseStrictInt($("base-id").value);
  const rr = parseStrictInt($("base-rr").value);
  const line = parseStrictInt($("base-line").value);

  try {
    parseSecret(secretStr);
  } catch {
    showBaseError("Неверный секретный ключ сети (SMS1-…). Проверьте опечатки.");
    return;
  }
  let parsedNet;
  try {
    parsedNet = parseNetcode(netStr);
  } catch (e) {
    showBaseError(`Неверный код сети: ${e.message}`);
    return;
  }
  if (!secretMatchesNetcode(secretStr, netStr)) {
    showBaseError("Секретный ключ и код сети относятся к разным сетям.");
    return;
  }
  const baseCheck = validateBaseProvision({ baseId, rr, line });
  if (!baseCheck.ok) {
    showBaseError(baseCheck.error);
    return;
  }

  let netToSend = netStr;
  let txDbm = parsedNet.txDbm;
  if ($("base-tx")) {
    txDbm = parseStrictInt($("base-tx").value);
    if (!Number.isInteger(txDbm) || txDbm < TX_POWER_MIN_DBM || txDbm > TX_POWER_MAX_DBM) {
      showBaseError(`Выберите корректную мощность передатчика (${TX_POWER_MIN_DBM}…${TX_POWER_MAX_DBM} дБм).`);
      return;
    }
    netToSend = formatNetcode({ ...parsedNet, txDbm });
  }
  const summaryNet = parseNetcode(netToSend);

  appState.baseBusy = true;
  updateBaseUI("Запись…", "badge-warn");

  try {
    const r = await appState.baseSerial.request(
      { cmd: "provision", secret: secretStr, net: netToSend, rr, line, base_id: baseId },
      5000
    );
    if (!r || r.ok !== true) {
      showBaseError(explainError(r?.err, r));
      return;
    }
    // Сохраняем актуальный код сети (без секрета) в верхней панели, чтобы было удобно копировать техникам.
    try {
      applyNetcode(netToSend, true);
    } catch {
      // игнорируем
    }
    // Стираем секрет из поля сразу после успешной записи.
    $("base-secret").value = "";
    $("base-secret").type = "password";
    $("btn-toggle-secret").textContent = "Показать";

    await appState.baseSerial.close();
    appState.baseInfo = null;
    updateBaseUI("Настроен (режим Sur-Gard)", "badge-ok");
    showBaseOk(
      `Базовый прибор настроен (ID=${baseId}, приёмник RR=${String(rr).padStart(2, "0")}, линия L=${line}, ${summaryNet ? formatNetSummary(summaryNet) : formatTxPowerLabel(txDbm)}) и перезапустился в режим Sur-Gard. ` +
      `Подключите его по USB к ПК с Центром охраны (источник Sur-Gard, 115200 8N1).`
    );
  } catch (e) {
    showBaseError(`Ошибка настройки базового: ${e.message || e}`);
  } finally {
    appState.baseBusy = false;
    if (appState.baseSerial.isOpen && appState.baseInfo) {
      updateBaseUI(`Базовый v${appState.baseInfo.ver} (${appState.baseInfo.provisioned ? "настроен" : "чистый"})`, "badge-ok");
    } else {
      // Пересчитываем состояние всех кнопок после снятия baseBusy (подключение/прошивка снова доступны).
      updateBaseUI($("base-conn-badge").textContent, appState.baseBadgeClass);
    }
  }
}

function clearBaseAlerts() {
  $("base-action-error").classList.add("hidden");
  $("base-action-ok").classList.add("hidden");
}
function showBaseError(msg) {
  const el = $("base-action-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}
function showBaseOk(msg) {
  const el = $("base-action-ok");
  el.textContent = msg;
  el.classList.remove("hidden");
}

// -------------------- Вкладка 3: Создать сеть --------------------

function setupNewNetTab() {
  const updateWarnings = () => {
    const freqKhz = Math.round(parseFloat($("nn-freq").value) * 1000);
    const txDbm = parseStrictInt($("nn-tx").value);
    const warns = Number.isFinite(freqKhz) && Number.isFinite(txDbm) ? radioWarnings({ freqKhz, txDbm }) : [];
    const el = $("nn-warnings");
    if (warns.length > 0) {
      el.textContent = "";
      for (const w of warns) {
        const d = document.createElement("div");
        d.textContent = w;
        el.appendChild(d);
      }
      el.classList.remove("hidden");
    } else {
      el.classList.add("hidden");
    }
  };

  $("nn-freq").addEventListener("input", updateWarnings);
  $("nn-tx").addEventListener("input", updateWarnings);
  $("nn-tx").addEventListener("change", updateWarnings);
  updateWarnings();

  $("btn-newnet-gen").addEventListener("click", () => {
    const errEl = $("nn-error");
    errEl.classList.add("hidden");
    try {
      const freqKhz = Math.round(parseFloat($("nn-freq").value) * 1000);
      const bwHz100 = parseStrictInt($("nn-bw").value);
      const sf = parseStrictInt($("nn-sf").value);
      const cr = parseStrictInt($("nn-cr").value);
      const txDbm = parseStrictInt($("nn-tx").value);
      const pathHashSize = $("nn-path-hash") ? parseStrictInt($("nn-path-hash").value) : 1;
      const region = $("nn-region") ? $("nn-region").value : "";
      const res = createNetwork({ freqKhz, bwHz100, sf, cr, txDbm, region, pathHashSize });
      $("nn-out-secret").value = res.secret;
      $("nn-out-net").value = res.netcode;
      $("nn-result").classList.remove("hidden");
    } catch (e) {
      errEl.textContent = `Ошибка параметров: ${e.message || e}`;
      errEl.classList.remove("hidden");
    }
  });

  $("btn-copy-secret").addEventListener("click", () => copyField("nn-out-secret", "btn-copy-secret"));
  $("btn-copy-net").addEventListener("click", () => copyField("nn-out-net", "btn-copy-net"));
  $("btn-use-net").addEventListener("click", () => {
    const net = $("nn-out-net").value.trim();
    if (!net) return;
    appState.baseNetEdited = false;
    applyNetcode(net, true);
    const baseNet = $("base-net");
    if (baseNet) baseNet.value = net;
    try {
      const p = parseNetcode(net);
      setTxSelectValue($("base-tx"), p.txDbm);
      renderRadioWarnings($("base-radio-warnings"), p.freqKhz, p.txDbm);
    } catch {
      // игнорируем
    }
    // Секрет подставляем только в поле памяти формы (в localStorage не сохраняется).
    const sec = $("nn-out-secret").value.trim();
    const baseSec = $("base-secret");
    if (sec && baseSec) {
      baseSec.value = sec;
      baseSec.type = "password";
      const toggle = $("btn-toggle-secret");
      if (toggle) toggle.textContent = "Показать";
    }
    const btn = $("btn-use-net");
    if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
    btn.textContent = "Подставлено ✔";
    clearTimeout(btn._resetTimer);
    btn._resetTimer = setTimeout(() => (btn.textContent = btn.dataset.origLabel), 2000);
  });
}

async function copyField(inputId, btnId) {
  const val = $(inputId).value;
  if (!val) return;
  try {
    await navigator.clipboard.writeText(val);
  } catch {
    $(inputId).select();
    document.execCommand("copy");
  }
  const btn = $(btnId);
  if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
  btn.textContent = "Скопировано ✔";
  clearTimeout(btn._resetTimer);
  btn._resetTimer = setTimeout(() => (btn.textContent = btn.dataset.origLabel), 1800);
}

init();
