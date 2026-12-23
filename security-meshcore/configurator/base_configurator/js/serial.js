// Web Serial клиент протокола настройки (docs/protocol.md, «Настройка по USB»).
// 115200 8N1, одна строка JSON на запрос и на ответ; строки без ключа "ok" пропускаются.
// DTR=true и RTS=true удерживаются поднятыми, чтобы USB-Serial/JTAG ESP32-S3 не сбрасывался.

export const BAUD = 115200;
export const DEFAULT_TIMEOUT_MS = 3000;
const MAX_RX_BUF = 8192;

export function parseReplyLine(line) {
  const s = line.trim();
  if (!s.startsWith("{")) return null;
  try {
    const obj = JSON.parse(s);
    if (obj && typeof obj === "object" && !Array.isArray(obj) && typeof obj.ok === "boolean") {
      return obj;
    }
  } catch {
    // не JSON (журнал загрузчика ROM и т.п.)
  }
  return null;
}

function replyMatchesCmd(cmd, reply) {
  if (!reply || reply.ok !== true) return true;
  switch (cmd) {
    case "info": return typeof reply.fw === "string";
    case "get": return typeof reply.cfg === "object" && reply.cfg !== null;
    case "state": return Array.isArray(reply.inputs) || typeof reply.batt_mv === "number";
    case "set": return typeof reply.dev_pub === "string";
    default: return true;
  }
}

export class DeviceSerial {
  constructor() {
    this.port = null;
    this.isOpen = false;
    this._reader = null;
    this._readLoopPromise = null;
    this._decoder = new TextDecoder("utf-8", { fatal: false });
    this._encoder = new TextEncoder();
    this._rxBuf = "";
    this._pending = null;
    this._queue = Promise.resolve();
    this._onDisconnect = null;
    this._boundDisconnect = () => this._handleExternalDisconnect(new Error("USB отключён"));
  }

  setOnDisconnect(fn) {
    this._onDisconnect = fn;
  }

  _handleExternalDisconnect(err) {
    if (!this.isOpen) return;
    const port = this.port;
    this.isOpen = false;
    this._rejectPending(err);
    if (port && typeof port.removeEventListener === "function") {
      try {
        port.removeEventListener("disconnect", this._boundDisconnect);
      } catch {
        // игнорируем
      }
    }
    if (this._onDisconnect) this._onDisconnect(err);
  }

  async open(port) {
    if (this.isOpen) await this.close();
    this.port = port;
    try {
      await port.open({ baudRate: BAUD });
    } catch (err) {
      if (err && err.name === "InvalidStateError") {
        try {
          await port.close();
        } catch {
          // игнорируем
        }
        await port.open({ baudRate: BAUD });
      } else {
        throw err;
      }
    }
    try {
      if (typeof port.setSignals === "function") {
        await port.setSignals({ dataTerminalReady: true, requestToSend: true });
      }
    } catch {
      // некоторые виртуальные порты не поддерживают setSignals
    }
    this.isOpen = true;
    this._rxBuf = "";
    this._decoder = new TextDecoder("utf-8", { fatal: false });
    if (typeof port.addEventListener === "function") {
      port.addEventListener("disconnect", this._boundDisconnect);
    }
    this._readLoopPromise = this._startReadLoop();
  }

  async _startReadLoop() {
    const port = this.port;
    if (!port || !port.readable) return;
    const reader = port.readable.getReader();
    this._reader = reader;
    let disconnectErr = null;
    try {
      while (this.isOpen) {
        const { value, done } = await reader.read();
        if (done) break;
        if (!value || value.length === 0) continue;
        this._rxBuf += this._decoder.decode(value, { stream: true });
        if (this._rxBuf.length > MAX_RX_BUF) {
          this._rxBuf = this._rxBuf.slice(-MAX_RX_BUF);
        }
        let nl;
        while ((nl = this._rxBuf.indexOf("\n")) >= 0) {
          const line = this._rxBuf.slice(0, nl);
          this._rxBuf = this._rxBuf.slice(nl + 1);
          const reply = parseReplyLine(line);
          if (reply !== null && this._pending && replyMatchesCmd(this._pending.cmd, reply)) {
            const p = this._pending;
            this._pending = null;
            clearTimeout(p.timer);
            p.resolve(reply);
          }
        }
      }
      if (this.isOpen) {
        disconnectErr = new Error("Поток USB закрыт");
      }
    } catch (err) {
      if (this.isOpen) disconnectErr = err;
    } finally {
      try {
        reader.releaseLock();
      } catch {
        // уже освобождён
      }
      if (this._reader === reader) this._reader = null;
      if (disconnectErr) {
        if (port) {
          try {
            await port.close();
          } catch {
            // порт мог быть уже закрыт
          }
        }
        this._handleExternalDisconnect(disconnectErr);
      }
    }
  }

  _rejectPending(err) {
    if (!this._pending) return;
    const p = this._pending;
    this._pending = null;
    clearTimeout(p.timer);
    p.reject(err);
  }

  _clearPending() {
    if (!this._pending) return;
    clearTimeout(this._pending.timer);
    this._pending = null;
  }

  async close() {
    const port = this.port;
    this.isOpen = false;
    this._rejectPending(new Error("Порт закрыт"));
    if (port && typeof port.removeEventListener === "function") {
      try {
        port.removeEventListener("disconnect", this._boundDisconnect);
      } catch {
        // игнорируем
      }
    }
    if (this._reader) {
      try {
        await this._reader.cancel();
      } catch {
        // игнорируем ошибку отмены
      }
    }
    if (this._readLoopPromise) {
      try {
        await this._readLoopPromise;
      } catch {
        // игнорируем
      }
      this._readLoopPromise = null;
    }
    if (port) {
      try {
        await port.close();
      } catch {
        // порт мог быть уже закрыт или отключён
      }
    }
    this._rxBuf = "";
  }

  request(obj, timeoutMs = DEFAULT_TIMEOUT_MS) {
    const run = async () => {
      if (!this.isOpen || !this.port || !this.port.writable) {
        throw new Error("Порт не открыт");
      }
      const line = JSON.stringify(obj) + "\n";
      const bytes = this._encoder.encode(line);

      // Сбросить накопившийся мусор и состояние UTF-8 декодера до ответа на новый запрос.
      this._rxBuf = "";
      this._decoder = new TextDecoder("utf-8", { fatal: false });

      const replyPromise = new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          if (this._pending && this._pending.timer === timer) {
            this._pending = null;
            reject(new Error("Нет ответа от прибора"));
          }
        }, timeoutMs);
        this._pending = { cmd: obj?.cmd || "", resolve, reject, timer };
      });
      replyPromise.catch(() => {}); // предотвращает unhandledRejection при ошибке writer.write

      const writer = this.port.writable.getWriter();
      try {
        await writer.write(bytes);
      } catch (err) {
        this._clearPending();
        throw err;
      } finally {
        writer.releaseLock();
      }

      return await replyPromise;
    };

    const next = this._queue.then(run, run);
    this._queue = next.catch(() => {});
    return next;
  }

  async hardReset() {
    if (!this.isOpen || !this.port) {
      throw new Error("Порт не открыт");
    }
    if (typeof this.port.setSignals !== "function") {
      throw new Error("Браузер или драйвер порта не поддерживает управление DTR/RTS для аппаратного сброса");
    }
    const port = this.port;
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const run = async () => {
      if (!this.isOpen || this.port !== port) {
        throw new Error("Порт не открыт");
      }
      // На встроенном USB-Serial/JTAG ESP32-S3 переход DTR=1,RTS=0 -> DTR=0,RTS=1 включает
      // DOWNLOAD-режим (IO0=LOW), а Windows usbser.sys меняет DTR и RTS раздельными запросами.
      // Поэтому строгий порядок без гонок: RTS=0 -> DTR=0 -> 50ms -> RTS=1 (150ms CHIP_RESET) ->
      // RTS=0 (выход в SPI_FAST_FLASH_BOOT) -> 50ms -> DTR=1 -> RTS=1 (рабочее состояние).
      await port.setSignals({ requestToSend: false });
      await sleep(10);
      await port.setSignals({ dataTerminalReady: false });
      await sleep(50);
      await port.setSignals({ requestToSend: true });
      await sleep(150);
      await port.setSignals({ requestToSend: false });
      await sleep(50);
      await port.setSignals({ dataTerminalReady: true });
      await sleep(10);
      await port.setSignals({ requestToSend: true });
      this._rxBuf = "";
      this._decoder = new TextDecoder("utf-8", { fatal: false });
    };
    const next = this._queue.then(run, run);
    this._queue = next.catch(() => {});
    return next;
  }

  async waitForInfo(timeoutMs = 15000, pollIntervalMs = 500) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (!this.isOpen) throw new Error("Порт закрыт");
      try {
        const r = await this.request({ cmd: "info" }, 1200);
        if (r && r.ok === true) return r;
      } catch {
        // прибор ещё перезапускается
      }
      const left = deadline - Date.now();
      if (left <= 0) break;
      await new Promise((r) => setTimeout(r, Math.min(pollIntervalMs, left)));
    }
    throw new Error("Прибор не ответил после перезапуска");
  }
}

export function webSerialSupported() {
  return typeof navigator !== "undefined" && "serial" in navigator;
}

export async function requestBoardPort({ allPorts = false } = {}) {
  if (!webSerialSupported()) {
    throw new Error("Web Serial не поддерживается в этом браузере. Откройте страницу в Chrome или Edge.");
  }
  const opts = allPorts ? {} : { filters: [{ usbVendorId: 0x303a }] };
  return await navigator.serial.requestPort(opts);
}
