// Прошивка Heltec WiFi LoRa 32 V4 (ESP32-S3) прямо из браузера через локальный esptool-js.
// Работает полностью офлайн: vendor/esptool-js.bundle.js и firmware/*.bin лежат рядом со страницей.

import { ESPLoader, Transport } from "../vendor/esptool-js.bundle.js";

export const MANIFEST_URL = "./firmware/manifest.json";

export async function loadFirmwareManifest() {
  try {
    const resp = await fetch(MANIFEST_URL, { cache: "no-store" });
    if (!resp.ok) return null;
    const data = await resp.json();
    if (!data || typeof data !== "object") return null;
    return data;
  } catch {
    return null;
  }
}

export async function fetchFirmwareSegments(role, manifest) {
  const entry = manifest?.[role];
  if (!entry || typeof entry.path !== "string" || !entry.path) {
    throw new Error(`В manifest.json нет файла прошивки «${role}».`);
  }
  const url = `./firmware/${entry.path}`;
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Не удалось загрузить файл ${entry.path} (HTTP ${resp.status}).`);
  }
  const buf = new Uint8Array(await resp.arrayBuffer());
  if (typeof entry.size === "number" && buf.length !== entry.size) {
    throw new Error(`Размер файла ${entry.path} (${buf.length}) не совпадает с манифестом (${entry.size}).`);
  }
  const address = typeof entry.address === "string" ? parseInt(entry.address, 16) : (entry.address ?? 0);
  if (!Number.isInteger(address) || address < 0) {
    throw new Error(`Неверный адрес прошивки «${role}» в manifest.json.`);
  }
  return [{ address, data: buf, name: entry.path }];
}

export function totalSegmentBytes(segments) {
  return segments.reduce((sum, s) => sum + s.data.length, 0);
}

/**
 * Прошивает ESP32-S3 на переданном Web Serial порту (порт должен быть закрыт перед вызовом).
 * Использует baudrate = romBaudrate = 115200: на встроенном USB-Serial/JTAG скорость
 * передачи задаётся USB bulk, а пропуск смены скорости исключает переоткрытие порта.
 */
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

  const totalBytes = totalSegmentBytes(segments);
  const writtenPerFile = new Array(segments.length).fill(0);
  let connected = false;

  try {
    log("Подключение к загрузчику ESP32-S3…\n");
    const chip = await loader.main("default_reset");
    connected = true;
    log(`Обнаружен чип: ${chip}\n`);

    if (eraseAll) {
      log("Полная очистка flash…\n");
      if (onProgress) onProgress(0, "Очистка flash…");
    }

    await loader.writeFlash({
      fileArray: segments.map((s) => ({ address: s.address, data: s.data })),
      flashSize: "keep",
      flashMode: "keep",
      flashFreq: "keep",
      eraseAll,
      compress: true,
      reportProgress(fileIndex, written, total) {
        // При compress: true esptool-js передаёт сжатые written/total — масштабируем на исходный размер сегмента.
        const segLen = segments[fileIndex]?.data?.length || 0;
        const frac = Math.min(1, written / Math.max(1, total));
        writtenPerFile[fileIndex] = frac * segLen;
        const done = writtenPerFile.reduce((a, b) => a + b, 0);
        const pct = totalBytes > 0 ? Math.min(100, Math.round((done / totalBytes) * 100)) : 0;
        const segName = segments[fileIndex]?.name || `#${fileIndex + 1}`;
        if (onProgress) {
          onProgress(pct, `Запись ${segName} (${Math.round(frac * 100)}%)`);
        }
      },
    });

    if (onProgress) onProgress(100, "Перезапуск платы…");
    log("Прошивка записана, перезапуск платы…\n");
    // В esptool-js HardReset для USB-Serial/JTAG сбрасывает только RTS=false без предварительного
    // импульса RTS=true, поэтому ESP32-S3 остаётся в stub. Выполняем явный импульс DTR=0, RTS=1 -> RTS=0.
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

/**
 * Полностью стирает всю flash-память ESP32-S3 (включая загрузчик, прошивку, ключи, настройки и очередь).
 */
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
