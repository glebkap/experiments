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
  if (!entry || !Array.isArray(entry.files) || entry.files.length === 0) {
    throw new Error(`В manifest.json нет файлов прошивки «${role}».`);
  }
  const segments = [];
  for (const f of entry.files) {
    const url = `./firmware/${f.path}`;
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`Не удалось загрузить файл ${f.path} (HTTP ${resp.status}).`);
    }
    const buf = new Uint8Array(await resp.arrayBuffer());
    const address = typeof f.address === "string" ? parseInt(f.address, 16) : f.address;
    segments.push({ address, data: buf, name: f.path });
  }
  return segments;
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

  try {
    log("Подключение к загрузчику ESP32-S3…\n");
    const chip = await loader.main("default_reset");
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
        writtenPerFile[fileIndex] = written;
        const done = writtenPerFile.reduce((a, b) => a + b, 0);
        const pct = totalBytes > 0 ? Math.min(100, Math.round((done / totalBytes) * 100)) : 0;
        const segName = segments[fileIndex]?.name || `#${fileIndex + 1}`;
        if (onProgress) {
          onProgress(pct, `Запись ${segName} (${Math.round((written / Math.max(1, total)) * 100)}%)`);
        }
      },
    });

    if (onProgress) onProgress(100, "Перезапуск платы…");
    log("Прошивка записана, перезапуск платы…\n");
    await loader.after("hard_reset");
    return { chip };
  } finally {
    try {
      await transport.disconnect();
    } catch {
      // игнорируем ошибку закрытия
    }
  }
}
