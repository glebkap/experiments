const $ = (id) => document.getElementById(id);

const ACTION_LABELS = {
  issued: "Выдан тикет (списан лимит)",
  issued_new: "Новая плата (списан лимит)",
  issued_reflash: "Перепрошивка известной платы",
  payload_sent: "Образ отправлен в браузер",
  flash_ok: "Прошивка завершена",
  flash_error: "Ошибка прошивки",
  denied_limit: "Отказ: лимит новых плат исчерпан",
  admin_quota: "Изменение квоты админом",
  admin_device_del: "Удаление платы админом",
};

let lastSummary = null;

function showAlert(kind, text) {
  const errEl = $("admin-error");
  const okEl = $("admin-ok");
  errEl.classList.add("hidden");
  okEl.classList.add("hidden");
  if (!text) return;
  const el = kind === "error" ? errEl : okEl;
  el.textContent = text;
  el.classList.remove("hidden");
}

function fmtTs(ts) {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  return d.toLocaleString("ru-RU", {
    year: "2-digit",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function renderRole(role, q, fw) {
  $(`${role}-used`).textContent = String(q.used);
  $(`${role}-limit`).textContent = String(q.limit);
  $(`${role}-rem`).textContent = String(q.remaining);

  const inLim = $(`input-${role}-limit`);
  const inUsed = $(`input-${role}-used`);
  if (document.activeElement !== inLim) inLim.value = String(q.limit);
  if (document.activeElement !== inUsed) inUsed.value = String(q.used);

  const pct = q.limit > 0 ? Math.min(100, Math.round((q.used / q.limit) * 100)) : 100;
  const bar = $(`${role}-bar`);
  bar.style.width = `${pct}%`;
  bar.className = "progress-fill" + (q.exhausted ? " danger" : pct >= 80 ? " warn" : "");

  const badge = $(`${role}-status-badge`);
  if (q.exhausted) {
    badge.textContent = "Лимит исчерпан";
    badge.className = "badge badge-danger";
  } else if (pct >= 80) {
    badge.textContent = `Почти исчерпан (${q.remaining})`;
    badge.className = "badge badge-warn";
  } else {
    badge.textContent = `Активен (${q.remaining} ост.)`;
    badge.className = "badge badge-ok";
  }

  const fwMeta = $(`${role}-fw-meta`);
  if (fw && fw.available) {
    const kb = Math.round((fw.size || 0) / 1024);
    fwMeta.textContent = `Образ v${fw.version} · ${kb} КБ · ${fw.address}`;
  } else {
    fwMeta.textContent = "Образ не найден в /firmware (запустите сборку)";
  }

  const extra = $(`${role}-extra-stats`);
  if (extra) {
    extra.textContent = `В реестре плат: ${q.devices_count ?? 0} · всего прошивок (с перепрошивками): ${q.total_flashes ?? 0}`;
  }
}

function renderDevices(devices) {
  const tbody = $("devices-tbody");
  $("devices-count").textContent = `${devices.length} плат`;
  tbody.textContent = "";
  if (!devices.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.className = "muted";
    td.textContent = "Зарегистрированных плат пока нет.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const dev of devices) {
    const tr = document.createElement("tr");
    const cells = [
      { text: dev.role, cls: "mono" },
      { text: dev.chip_id, cls: "mono" },
      { text: dev.chip_name || "—" },
      { text: String(dev.flash_count), cls: "mono" },
      { text: dev.last_version || "—", cls: "mono" },
      { text: fmtTs(dev.first_seen_at), cls: "mono" },
      { text: fmtTs(dev.last_seen_at), cls: "mono" },
      { text: [dev.last_actor, dev.last_ip].filter(Boolean).join(" / ") || "—", cls: "mono" },
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      td.textContent = c.text;
      tr.appendChild(td);
    }
    const tdAct = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-danger-outline";
    btn.textContent = "Удалить";
    btn.addEventListener("click", async () => {
      if (!confirm(`Удалить плату ${dev.chip_id} (${dev.role}) из реестра и освободить 1 слот?`)) return;
      await deleteDevice(dev.role, dev.chip_id);
    });
    tdAct.appendChild(btn);
    tr.appendChild(tdAct);
    tbody.appendChild(tr);
  }
}

function renderEvents(events) {
  const tbody = $("events-tbody");
  $("events-count").textContent = `${events.length} записей`;
  tbody.textContent = "";
  if (!events.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 8;
    td.className = "muted";
    td.textContent = "Событий пока нет.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const ev of events) {
    const tr = document.createElement("tr");
    const cells = [
      { text: fmtTs(ev.ts), cls: "mono" },
      { text: ev.role, cls: "mono" },
      { text: ACTION_LABELS[ev.action] || ev.action },
      { text: ev.actor || "—" },
      { text: ev.client_ip || "—", cls: "mono" },
      { text: [ev.mac, ev.chip].filter(Boolean).join(" / ") || "—", cls: "mono" },
      { text: ev.fw_version || "—", cls: "mono" },
      { text: ev.detail || "—", cls: "mono" },
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      td.textContent = c.text;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

async function loadSummary() {
  try {
    const resp = await fetch("/api/admin/summary?limit=150", {
      cache: "no-store",
      credentials: "same-origin",
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    lastSummary = data;
    renderRole("base", data.quotas.base, data.firmware.base);
    renderRole("object", data.quotas.object, data.firmware.object);
    renderDevices(data.devices || []);
    renderEvents(data.events || []);
    const sync = $("server-sync");
    sync.textContent = `Обновлено ${fmtTs(data.server_time)}`;
    sync.className = "badge badge-ok";
  } catch (e) {
    showAlert("error", `Не удалось загрузить данные сервера: ${e.message || e}`);
    const sync = $("server-sync");
    sync.textContent = "Ошибка связи";
    sync.className = "badge badge-danger";
  }
}

async function updateQuota(role, { limit, used, clearDevices = false }) {
  showAlert("", "");
  const body = { role };
  if (Number.isInteger(limit)) body.limit = limit;
  if (Number.isInteger(used)) body.used = used;
  if (clearDevices) body.clear_devices = true;

  const resp = await fetch("/api/admin/quota", {
    method: "POST",
    cache: "no-store",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    showAlert("error", `Не удалось обновить квоту (${data.error || resp.status}).`);
    return;
  }
  showAlert("ok", `Квота «${role}» обновлена: учтено ${data.quota.used} из ${data.quota.limit}.`);
  await loadSummary();
}

async function deleteDevice(role, chipId) {
  showAlert("", "");
  const resp = await fetch("/api/admin/device/delete", {
    method: "POST",
    cache: "no-store",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role, chip_id: chipId, decrement_used: true }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    showAlert("error", `Не удалось удалить плату (${data.error || resp.status}).`);
    return;
  }
  showAlert("ok", `Плата ${chipId} (${role}) удалена; учтено ${data.quota.used} из ${data.quota.limit}.`);
  await loadSummary();
}

function init() {
  $("btn-refresh").addEventListener("click", () => {
    showAlert("", "");
    loadSummary();
  });

  document.querySelectorAll("form.quota-form").forEach((form) => {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const role = form.dataset.role;
      const limit = parseInt($(`input-${role}-limit`).value, 10);
      const used = parseInt($(`input-${role}-used`).value, 10);
      if (!Number.isInteger(limit) || limit < 0 || !Number.isInteger(used) || used < 0) {
        showAlert("error", "Укажите неотрицательные целые числа.");
        return;
      }
      await updateQuota(role, { limit, used });
    });
  });

  document.querySelectorAll("button.btn-add").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const role = btn.dataset.role;
      const delta = parseInt(btn.dataset.delta, 10);
      const cur = lastSummary?.quotas?.[role]?.limit ?? 0;
      await updateQuota(role, { limit: cur + delta });
    });
  });

  document.querySelectorAll("button.btn-reset").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const role = btn.dataset.role;
      if (!confirm(`Сбросить счётчик «${role}» в 0 и очистить список зарегистрированных плат «${role}»?`)) return;
      await updateQuota(role, { used: 0, clearDevices: true });
    });
  });

  loadSummary();
  setInterval(loadSummary, 15000);
}

init();
