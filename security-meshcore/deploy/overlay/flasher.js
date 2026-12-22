// Серверная версия flasher.js (используется ТОЛЬКО в deploy поверх конфигураторов).
// Особенности:
// 1. Прямой доступ к .bin на сервере закрыт; fetchFirmwareSegments возвращает дескриптор квоты
//    без скачивания файла.
// 2. Перед выдачей прошивки браузер подключается к реальной плате ESP32-S3 через Web Serial,
//    считывает MAC-адрес чипа и запрашивает одноразовый тикет (/api/flash/start).
// 3. Сервер проверяет и списывает квоту, шифрует образ одноразовым ключом AES-256-GCM
//    с привязкой AAD=role:ticket (/api/flash/payload) и сразу сжигает тикет.
// 4. Расшифровка происходит только в памяти браузера (WebCrypto) и сразу записывается во flash,
//    после чего буфер затирается нулями.

import { ESPLoader, Transport } from "../vendor/esptool-js.bundle.js";

export const MANIFEST_URL = "/api/flash/status";
const CLIENT_HEADER = "sm-web-flasher-v1";

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function updateQuotaBadgesFromStatus(statusData) {
  if (!statusData || !statusData.quota) return;
  const role = statusData.role;
  const q = statusData.quota;
  const fw = statusData.firmware;
  const badgeId = role === "base" ? "base-fw-bundle-badge" : "obj-fw-bundle-badge";
  const btnId = role === "base" ? "btn-base-flash" : "btn-obj-flash";
  const badge = document.getElementById(badgeId);
  const btn = document.getElementById(btnId);

  if (badge) {
    if (!fw || !fw.available) {
      badge.textContent = "Образ прошивки не загружен на сервер";
      badge.className = "badge badge-warn";
    } else if (q.exhausted) {
      badge.textContent = `v${fw.version} · Новых плат: 0 из ${q.limit} (перепрошивка известных доступна)`;
      badge.className = "badge badge-warn";
    } else {
      badge.textContent = `v${fw.version} · Доступно новых плат: ${q.remaining} из ${q.limit}`;
      badge.className = "badge badge-ok";
    }
  }
  if (btn) {
    btn.disabled = !fw || !fw.available;
    btn.title =
      fw && fw.available && q.exhausted
        ? `Лимит новых плат исчерпан (${q.used}/${q.limit}); перепрошивка уже зарегистрированных плат разрешена`
        : "";
  }
}

function hideManualFlashBlock() {
  // В серверном деплое полностью скрываем и отключаем ручную загрузку своего .bin.
  document.querySelectorAll("details.manual-bin").forEach((el) => {
    el.classList.add("hidden");
    el.querySelectorAll("input, button").forEach((ctrl) => {
      ctrl.disabled = true;
    });
  });
}

async function fetchRoleStatus() {
  const resp = await fetch("/api/flash/status", {
    method: "GET",
    cache: "no-store",
    credentials: "same-origin",
    headers: { "X-SM-Client": CLIENT_HEADER },
  });
  if (!resp.ok) return null;
  const data = await resp.json();
  if (!data || typeof data !== "object") return null;
  return data;
}

export async function loadFirmwareManifest() {
  hideManualFlashBlock();
  try {
    const status = await fetchRoleStatus();
    if (!status || !status.role) return null;
    // Запланируем обновление бейджа с остатком квоты поверх стандартного текста app.js
    queueMicrotask(() => updateQuotaBadgesFromStatus(status));
    setTimeout(() => updateQuotaBadgesFromStatus(status), 50);

    if (!status.firmware || !status.firmware.available) {
      return {};
    }
    const role = status.role;
    return {
      version: status.firmware.version,
      _quota: status.quota,
      [role]: {
        role,
        version: status.firmware.version,
        size: status.firmware.size,
        address: status.firmware.address,
        managed: true,
      },
    };
  } catch {
    return null;
  }
}

export async function fetchFirmwareSegments(role, manifest) {
  const entry = manifest?.[role];
  if (!entry || !entry.managed) {
    throw new Error(`Прошивка «${role}» недоступна на сервере.`);
  }
  // Актуализируем статус; даже если лимит новых плат исчерпан, не блокируем до чтения chip_id,
  // т.к. перепрошивка уже зарегистрированной платы разрешена без списания лимита.
  const status = await fetchRoleStatus();
  if (status) {
    updateQuotaBadgesFromStatus(status);
    if (!status.firmware || !status.firmware.available) {
      throw new Error(`На сервере отсутствует файл прошивки «${role}».`);
    }
  }
  const address =
    typeof entry.address === "string" ? parseInt(entry.address, 16) : (entry.address ?? 0);
  // Возвращаем дескриптор без данных — реальная загрузка и расшифровка произойдут
  // внутри flashEsp32S3 только после подключения к ESP32-S3 и чтения chip_id (MAC) платы.
  return [
    {
      managed: true,
      role,
      address,
      name: `${role} v${entry.version || "?"}`,
      size: entry.size || 0,
      data: new Uint8Array(0),
    },
  ];
}

export function totalSegmentBytes(segments) {
  return segments.reduce((sum, s) => sum + (s.data?.length || s.size || 0), 0);
}

async function acquireAndDecryptManagedFirmware(role, { chip, mac, eraseAll }) {
  const startResp = await fetch("/api/flash/start", {
    method: "POST",
    cache: "no-store",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-SM-Client": CLIENT_HEADER,
    },
    body: JSON.stringify({ chip, chip_id: mac, mac, erase_all: Boolean(eraseAll) }),
  });

  let startData = null;
  try {
    startData = await startResp.json();
  } catch {
    startData = null;
  }

  if (!startResp.ok || !startData || !startData.ticket) {
    const msg =
      startData?.message ||
      (startData?.error === "quota_exceeded"
        ? "Лимит прошивок исчерпан. Обратитесь к администратору."
        : `Сервер отклонил запрос прошивки (HTTP ${startResp.status}).`);
    if (startData?.quota) {
      updateQuotaBadgesFromStatus({
        role,
        firmware: { available: true, version: startData.version || "?" },
        quota: startData.quota,
      });
    }
    throw new Error(msg);
  }

  updateQuotaBadgesFromStatus({
    role,
    firmware: { available: true, version: startData.version || "?" },
    quota: startData.quota,
  });

  const payloadResp = await fetch("/api/flash/payload", {
    method: "POST",
    cache: "no-store",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-SM-Client": CLIENT_HEADER,
    },
    body: JSON.stringify({ ticket: startData.ticket }),
  });

  if (!payloadResp.ok) {
    throw new Error(`Не удалось получить защищённый образ прошивки (HTTP ${payloadResp.status}).`);
  }

  const ciphertext = new Uint8Array(await payloadResp.arrayBuffer());
  const keyBytes = b64ToBytes(startData.key_b64);
  const nonceBytes = b64ToBytes(startData.nonce_b64);
  const aad = new TextEncoder().encode(`${role}:${startData.ticket}`);

  if (!globalThis.crypto?.subtle) {
    throw new Error("WebCrypto недоступен: откройте конфигуратор по HTTPS.");
  }

  const cryptoKey = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "AES-GCM" },
    false,
    ["decrypt"]
  );
  keyBytes.fill(0);

  const plainBuf = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: nonceBytes, additionalData: aad },
    cryptoKey,
    ciphertext
  );
  ciphertext.fill(0);

  const plain = new Uint8Array(plainBuf);
  if (typeof startData.size === "number" && plain.length !== startData.size) {
    plain.fill(0);
    throw new Error("Проверка целостности образа прошивки не пройдена.");
  }

  return {
    ticket: startData.ticket,
    address: startData.address ?? 0,
    version: startData.version || "?",
    isReflash: Boolean(startData.is_reflash),
    data: plain,
  };
}

async function reportManagedResult(ticket, ok, detail) {
  if (!ticket) return;
  try {
    await fetch("/api/flash/finish", {
      method: "POST",
      cache: "no-store",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-SM-Client": CLIENT_HEADER,
      },
      body: JSON.stringify({ ticket, ok: Boolean(ok), detail: String(detail || "") }),
    });
  } catch {
    // не ломаем итог прошивки при сетевой ошибке отчёта
  }
}

export async function flashEsp32S3(
  port,
  segments,
  { eraseAll = false, onProgress = null, onLog = null } = {}
) {
  if (!port) throw new Error("Порт не выбран.");
  if (!Array.isArray(segments) || segments.length === 0) {
    throw new Error("Нет данных прошивки для записи.");
  }

  const log = (text) => {
    if (onLog && text) onLog(String(text));
  };

  const terminal = {
    clean() {},
    writeLine(data) {
      log(data + "\n");
    },
    write(data) {
      log(data);
    },
  };

  const transport = new Transport(port, false);
  const loader = new ESPLoader({
    transport,
    baudrate: 115200,
    romBaudrate: 115200,
    terminal,
  });

  let connected = false;
  let activeTicket = null;
  let preparedSegments = segments;
  let managedPlainBuf = null;

  try {
    log("Подключение к загрузчику ESP32-S3…\n");
    if (onProgress) onProgress(2, "Подключение к загрузчику ESP32-S3…");
    const chip = await loader.main("default_reset");
    connected = true;
    log(`Обнаружен чип: ${chip}\n`);

    const isManaged = segments.length === 1 && segments[0]?.managed === true;
    if (isManaged) {
      const role = segments[0].role;
      let mac = "";
      try {
        mac = String((await loader.chip.readMac(loader)) || "").trim();
      } catch {
        mac = "";
      }
      if (!mac) {
        throw new Error("Не удалось считать MAC-адрес платы ESP32-S3.");
      }
      log(`MAC платы: ${mac}\n`);
      if (onProgress) onProgress(5, "Проверка квоты и получение образа…");
      log("Запрос одноразовой выдачи прошивки с сервера…\n");
      const acquired = await acquireAndDecryptManagedFirmware(role, { chip, mac, eraseAll });
      activeTicket = acquired.ticket;
      managedPlainBuf = acquired.data;
      preparedSegments = [
        {
          address: acquired.address,
          data: acquired.data,
          name: `${role} v${acquired.version}`,
        },
      ];
      log(
        `Образ v${acquired.version} (${acquired.data.length} Б) получен в память` +
        (acquired.isReflash ? " (перепрошивка известной платы, лимит не списан).\n" : " (новая плата учтена в лимите).\n")
      );
    }

    const totalBytes = totalSegmentBytes(preparedSegments);
    const writtenPerFile = new Array(preparedSegments.length).fill(0);

    if (eraseAll) {
      log("Полная очистка flash…\n");
      if (onProgress) onProgress(8, "Очистка flash…");
    }

    await loader.writeFlash({
      fileArray: preparedSegments.map((s) => ({ address: s.address, data: s.data })),
      flashSize: "keep",
      flashMode: "keep",
      flashFreq: "keep",
      eraseAll,
      compress: true,
      reportProgress(fileIndex, written, total) {
        const segLen = preparedSegments[fileIndex]?.data?.length || 0;
        const frac = Math.min(1, written / Math.max(1, total));
        writtenPerFile[fileIndex] = frac * segLen;
        const done = writtenPerFile.reduce((a, b) => a + b, 0);
        const pct = totalBytes > 0 ? Math.min(100, Math.round((done / totalBytes) * 100)) : 0;
        const segName = preparedSegments[fileIndex]?.name || `#${fileIndex + 1}`;
        if (onProgress) {
          onProgress(pct, `Запись ${segName} (${Math.round(frac * 100)}%)`);
        }
      },
    });

    if (onProgress) onProgress(100, "Перезапуск платы…");
    log("Прошивка записана, перезапуск платы…\n");
    try {
      await transport.setDTR(false);
      await transport.setRTS(true);
      await new Promise((r) => setTimeout(r, 100));
      await transport.setRTS(false);
    } catch {
      await loader.after("hard_reset");
    }
    if (activeTicket) {
      await reportManagedResult(activeTicket, true, `chip=${chip}`);
    }
    // Обновим бейдж остатка квоты
    fetchRoleStatus().then((st) => st && updateQuotaBadgesFromStatus(st)).catch(() => {});
    return { chip };
  } catch (err) {
    if (activeTicket) {
      await reportManagedResult(activeTicket, false, err?.message || String(err));
    }
    throw err;
  } finally {
    if (managedPlainBuf) {
      // Затираем образ прошивки в оперативной памяти сразу после записи во flash
      managedPlainBuf.fill(0);
      managedPlainBuf = null;
    }
    if (connected) {
      try {
        await Promise.race([
          transport.disconnect(),
          new Promise((r) => setTimeout(r, 2000)),
        ]);
      } catch {
        // игнорируем ошибку закрытия
      }
    }
  }
}

export async function eraseEsp32S3Flash(port, { onProgress = null, onLog = null } = {}) {
  if (!port) throw new Error("Порт не выбран.");

  const log = (text) => {
    if (onLog && text) onLog(String(text));
  };

  const terminal = {
    clean() {},
    writeLine(data) {
      log(data + "\n");
    },
    write(data) {
      log(data);
    },
  };

  const transport = new Transport(port, false);
  const loader = new ESPLoader({
    transport,
    baudrate: 115200,
    romBaudrate: 115200,
    terminal,
  });

  let connected = false;
  try {
    log("Подключение к загрузчику ESP32-S3…\n");
    if (onProgress) onProgress(10, "Подключение к загрузчику ESP32-S3…");
    const chip = await loader.main("default_reset");
    connected = true;
    log(`Обнаружен чип: ${chip}\n`);

    if (onProgress) onProgress(40, "Полная очистка flash…");
    log("Выполняется eraseFlash() (полная очистка flash)…\n");
    await loader.eraseFlash();

    if (onProgress) onProgress(100, "Flash полностью стёрта");
    log("Flash-память полностью очищена.\n");
    try {
      await transport.setDTR(false);
      await transport.setRTS(true);
      await new Promise((r) => setTimeout(r, 100));
      await transport.setRTS(false);
    } catch {
      await loader.after("hard_reset");
    }
    return { chip };
  } finally {
    if (connected) {
      try {
        await Promise.race([
          transport.disconnect(),
          new Promise((r) => setTimeout(r, 2000)),
        ]);
      } catch {
        // игнорируем ошибку закрытия
      }
    }
  }
}
