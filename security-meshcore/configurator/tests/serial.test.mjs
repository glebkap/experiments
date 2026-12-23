import test from "node:test";
import assert from "node:assert/strict";

import { DeviceSerial, parseReplyLine } from "../object_configurator/js/serial.js";

function makeFakePort(onWrite) {
  let rxController = null;
  const readable = new ReadableStream({
    start(ctrl) {
      rxController = ctrl;
    },
    cancel() {
      rxController = null;
    },
  });
  const written = [];
  const signals = [];
  let opened = false;
  let closed = false;

  const writable = new WritableStream({
    write(chunk) {
      const text = new TextDecoder().decode(chunk);
      written.push(text);
      if (onWrite) onWrite(text, pushRx);
    },
  });

  function pushRx(str) {
    if (rxController) rxController.enqueue(new TextEncoder().encode(str));
  }

  return {
    readable,
    writable,
    written,
    signals,
    get opened() {
      return opened;
    },
    get closed() {
      return closed;
    },
    async open() {
      opened = true;
    },
    async setSignals(s) {
      signals.push(s);
    },
    async close() {
      closed = true;
      if (rxController) {
        try {
          rxController.close();
        } catch {
          // уже закрыт
        }
      }
    },
    pushRx,
    eofRx() {
      if (rxController) {
        rxController.close();
        rxController = null;
      }
    },
  };
}

test("parseReplyLine accepts JSON objects with ok key and ignores noise", () => {
  assert.deepEqual(parseReplyLine('{"ok":true,"fw":"object"}'), { ok: true, fw: "object" });
  assert.deepEqual(parseReplyLine('  {"ok":false,"err":"bad_net"}\r '), { ok: false, err: "bad_net" });
  assert.equal(parseReplyLine("ESP-ROM:esp32s3-20210327"), null);
  assert.equal(parseReplyLine('{"other":1}'), null);
  assert.equal(parseReplyLine("[1,2,3]"), null);
  assert.equal(parseReplyLine("{broken"), null);
});

test("DeviceSerial sets DTR/RTS high, skips ROM noise, handles split chunks, serializes requests", async () => {
  const port = makeFakePort((line, pushRx) => {
    const req = JSON.parse(line);
    if (req.cmd === "info") {
      // Шум загрузчика + разорванный на два чанка JSON-ответ
      pushRx("ESP-ROM:esp32s3-20210327\r\n");
      pushRx('{"ok":true,"fw":');
      setTimeout(() => pushRx('"object","ver":"0.1.0","provisioned":false}\n'), 10);
    } else if (req.cmd === "state") {
      setTimeout(() => pushRx('{"ok":true,"batt_mv":4200,"link":{"ready":true,"queued":0}}\n'), 5);
    }
  });

  const dev = new DeviceSerial();
  await dev.open(port);
  assert.equal(port.opened, true);
  assert.deepEqual(port.signals, [{ dataTerminalReady: true, requestToSend: true }]);

  // Два параллельных запроса выстраиваются в очередь и получают свои ответы.
  const [r1, r2] = await Promise.all([
    dev.request({ cmd: "info" }, 500),
    dev.request({ cmd: "state" }, 500),
  ]);
  assert.equal(r1.fw, "object");
  assert.equal(r2.batt_mv, 4200);
  assert.equal(port.written.length, 2);

  await dev.close();
  assert.equal(port.closed, true);
});

test("DeviceSerial times out cleanly when device is silent", async () => {
  const port = makeFakePort(() => {});
  const dev = new DeviceSerial();
  await dev.open(port);
  await assert.rejects(() => dev.request({ cmd: "info" }, 40), /Нет ответа/);
  await dev.close();
});

test("DeviceSerial handles clean stream EOF as disconnect and rejects stale reply type mismatch", async () => {
  let disconnected = false;
  const port = makeFakePort((line, pushRx) => {
    const req = JSON.parse(line);
    if (req.cmd === "set") {
      // Имитируем запоздалый ответ от прошлого state перед настоящим ответом на set.
      pushRx('{"ok":true,"inputs":["normal"],"batt_mv":4200}\n');
      setTimeout(() => pushRx('{"ok":true,"dev_pub":"' + "aa".repeat(32) + '"}\n'), 10);
    }
  });
  const dev = new DeviceSerial();
  dev.setOnDisconnect(() => {
    disconnected = true;
  });
  await dev.open(port);
  const r = await dev.request({ cmd: "set" }, 500);
  assert.equal(r.dev_pub, "aa".repeat(32));

  // Чистый EOF потока обязан закрыть порт и вызвать onDisconnect.
  port.eofRx();
  await new Promise((res) => setTimeout(res, 20));
  assert.equal(disconnected, true);
  assert.equal(dev.isOpen, false);
});

test("DeviceSerial.hardReset pulses RTS cleanly with DTR low and restores DTR/RTS high", async () => {
  const port = makeFakePort(() => {});
  const dev = new DeviceSerial();
  await dev.open(port);
  port.signals.length = 0;

  await dev.hardReset();

  assert.deepEqual(port.signals, [
    { requestToSend: false },
    { dataTerminalReady: false },
    { requestToSend: true },
    { requestToSend: false },
    { dataTerminalReady: true },
    { requestToSend: true },
  ]);
  await dev.close();
});

test("DeviceSerial.hardReset rejects when port is closed", async () => {
  const dev = new DeviceSerial();
  await assert.rejects(() => dev.hardReset(), /Порт не открыт/);
});
