import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  defaultCfg,
  parseStrictInt,
  validateCfg,
  validateBaseProvision,
  detectArmMode,
  applyArmMode,
  explainError,
  loopLabel,
} from "../object_configurator/js/cfg.js";

test("defaultCfg is valid", () => {
  const c = defaultCfg(123);
  assert.equal(c.object, 123);
  assert.equal(c.base_id, 1);
  assert.equal(c.inputs.length, 12);
  assert.deepEqual(validateCfg(c), { ok: true });
  assert.deepEqual(validateCfg({ ...c, base_id: 0 }), { ok: true });
  assert.deepEqual(validateCfg({ ...c, base_id: 255 }), { ok: true });
  assert.equal(validateCfg({ ...c, base_id: -1 }).ok, false);
  assert.equal(validateCfg({ ...c, base_id: 256 }).ok, false);
});

test("validateCfg rejects bad object, unsupported EOL contacts, duplicate arm_key, bad custom code", () => {
  let c = defaultCfg(0);
  assert.equal(validateCfg(c).ok, false);

  c = defaultCfg(10000);
  assert.equal(validateCfg(c).ok, false);

  // EOL / EOL2 отключены в конфигураторе (только NO / NC)
  c = defaultCfg(42);
  c.inputs[0].purpose = "burglary";
  c.inputs[0].contact = "eol";
  assert.equal(validateCfg(c).ok, false);

  c = defaultCfg(42);
  c.inputs[3].purpose = "burglary";
  c.inputs[3].contact = "eol2";
  assert.equal(validateCfg(c).ok, false);

  c = defaultCfg(42);
  c.inputs[3].purpose = "burglary";
  c.inputs[3].contact = "no";
  assert.equal(validateCfg(c).ok, true);

  // Custom requires code 100..999
  c = defaultCfg(42);
  c.inputs[0].purpose = "custom";
  c.inputs[0].code = 0;
  assert.equal(validateCfg(c).ok, false);
  c.inputs[0].code = 140;
  assert.equal(validateCfg(c).ok, true);

  // Two arm_key inputs in same partition rejected, in different partitions allowed
  c = defaultCfg(42);
  c.inputs[0].purpose = "arm_key";
  c.inputs[0].part = 1;
  c.inputs[2].purpose = "arm_key";
  c.inputs[2].part = 1;
  assert.equal(validateCfg(c).ok, false);
  c.inputs[2].part = 2;
  assert.equal(validateCfg(c).ok, true);
});

test("arm mode detection and application match protocol rules", () => {
  let c = defaultCfg(123);
  assert.equal(detectArmMode(c).mode, "always");

  c = applyArmMode(c, "high", 3);
  assert.equal(c.inputs[2].purpose, "arm_key");
  assert.equal(c.inputs[2].contact, "nc");
  assert.deepEqual(detectArmMode(c), { mode: "high", input: 3, part: 1 });

  c = applyArmMode(c, "low", 5);
  assert.equal(c.inputs[2].purpose, "off");
  assert.equal(c.inputs[4].purpose, "arm_key");
  assert.equal(c.inputs[4].contact, "no");
  assert.deepEqual(detectArmMode(c), { mode: "low", input: 5, part: 1 });

  c = applyArmMode(c, "always");
  assert.equal(c.inputs[4].purpose, "off");
  assert.equal(detectArmMode(c).mode, "always");
});

test("explainError and loopLabel produce clear Russian strings", () => {
  assert.match(explainError("queue_not_empty", { queued: 5 }), /5 недоставленных/);
  assert.match(explainError("not_empty"), /чистой плате/);
  assert.match(explainError("bad_cfg:object"), /object/);
  assert.equal(loopLabel("alarm"), "ТРЕВОГА");
  assert.equal(loopLabel("open"), "ОБРЫВ");
  assert.equal(loopLabel("short"), "КЗ");
});

test("validateCfg validates integer bounds even on disabled (off) inputs", () => {
  const c = defaultCfg(123);
  c.inputs[0].purpose = "off";
  c.inputs[0].part = 300;
  assert.equal(validateCfg(c).ok, false);
  c.inputs[0].part = 1;
  c.inputs[0].zone = NaN;
  assert.equal(validateCfg(c).ok, false);
  c.inputs[0].zone = 1;
  assert.equal(validateCfg(c).ok, true);
});

test("validateBaseProvision validates baseId (0..255), rr (0..99), line (0..9)", () => {
  assert.deepEqual(validateBaseProvision({ baseId: 0, rr: 0, line: 0 }), { ok: true });
  assert.deepEqual(validateBaseProvision({ baseId: 1, rr: 1, line: 1 }), { ok: true });
  assert.deepEqual(validateBaseProvision({ baseId: 255, rr: 99, line: 9 }), { ok: true });
  assert.equal(validateBaseProvision({ baseId: -1, rr: 1, line: 1 }).field, "base_id");
  assert.equal(validateBaseProvision({ baseId: 256, rr: 1, line: 1 }).field, "base_id");
  assert.equal(validateBaseProvision({ baseId: NaN, rr: 1, line: 1 }).field, "base_id");
  assert.equal(validateBaseProvision({ baseId: 1.5, rr: 1, line: 1 }).field, "base_id");
  assert.equal(validateBaseProvision({ baseId: 1, rr: 100, line: 1 }).field, "rr");
  assert.equal(validateBaseProvision({ baseId: 1, rr: 1, line: 10 }).field, "line");
  assert.match(explainError("bad_cfg:base_id"), /base_id/);
});

test("parseStrictInt rejects floats, scientific notation, and trailing garbage", () => {
  assert.equal(parseStrictInt("0"), 0);
  assert.equal(parseStrictInt(" 1 "), 1);
  assert.equal(parseStrictInt("-9"), -9);
  assert.equal(parseStrictInt("255"), 255);
  assert.equal(Number.isNaN(parseStrictInt("1.5")), true);
  assert.equal(Number.isNaN(parseStrictInt("1e2")), true);
  assert.equal(Number.isNaN(parseStrictInt("12abc")), true);
  assert.equal(Number.isNaN(parseStrictInt("")), true);
  assert.equal(Number.isNaN(parseStrictInt(" ")), true);
});

test("base_configurator and object_configurator are independent, have no download buttons, and support full flash erase & region", () => {
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const baseDir = path.join(dir, "..", "base_configurator");
  const objDir = path.join(dir, "..", "object_configurator");
  const baseHtml = fs.readFileSync(path.join(baseDir, "index.html"), "utf8");
  const objHtml = fs.readFileSync(path.join(objDir, "index.html"), "utf8");

  // Независимые файлы в обеих поддиректориях
  for (const d of [baseDir, objDir]) {
    for (const rel of [
      "index.html",
      "styles.css",
      "serve.py",
      "serve.ps1",
      "start.bat",
      "js/app.js",
      "js/cfg.js",
      "js/flasher.js",
      "js/netcode.js",
      "js/serial.js",
      "js/x25519.js",
      "vendor/esptool-js.bundle.js",
    ]) {
      assert.equal(fs.existsSync(path.join(d, rel)), true, `missing ${d}/${rel}`);
    }
    const html = fs.readFileSync(path.join(d, "index.html"), "utf8");
    // Нет ссылок на родительскую директорию и нет кнопок скачивания прошивки
    assert.doesNotMatch(html, /\.\.\//);
    assert.doesNotMatch(html, /\bdownload=/i);
    assert.doesNotMatch(html, /download-bin/i);
  }

  // Проверки базового конфигуратора (параметры сети из SMN1, мощность на лету до 30 дБм)
  assert.match(baseHtml, /id="base-id"[^>]*value="1"/);
  assert.match(baseHtml, /id="base-tx"/);
  assert.match(baseHtml, /id="nn-tx"/);
  assert.match(baseHtml, /38400 7E1/);
  assert.doesNotMatch(baseHtml, /115200 8N1/);
  assert.match(baseHtml, /id="base-flash-erase"/);
  assert.doesNotMatch(baseHtml, /id="base-flash-erase"[^>]*checked/);
  assert.match(baseHtml, /id="base-manual-addr"[^>]*value="0x0"/);
  assert.match(baseHtml, /id="nn-region"/);

  // Проверки объектового конфигуратора (ID базовой, мощность до 28 дБм, полная очистка flash, распиновка, без EOL)
  assert.match(objHtml, /id="cfg-base-id"[^>]*value="1"/);
  assert.match(objHtml, /id="cfg-tx"/);
  assert.doesNotMatch(objHtml, /\bEOL\b/);
  assert.match(objHtml, /id="obj-flash-erase"/);
  assert.doesNotMatch(objHtml, /id="obj-flash-erase"[^>]*checked/);
  assert.match(objHtml, /id="obj-manual-addr"[^>]*value="0x0"/);
  assert.match(objHtml, /id="btn-obj-erase-flash"/);
  assert.match(objHtml, /src="\.\/pinout\.svg"/);
  assert.equal(fs.existsSync(path.join(objDir, "pinout.svg")), true);

  // Если прошивки собраны (make all), проверяем валидность образов и манифестов
  const manifestPath = path.join(dir, "..", "firmware", "manifest.json");
  if (fs.existsSync(manifestPath)) {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    for (const [role, sub] of [
      ["base", baseDir],
      ["object", objDir],
    ]) {
      assert.equal(manifest[role].address, "0x0");
      assert.equal(manifest[role].path, `${role}.bin`);
      assert.equal("files" in manifest[role], false);
      for (const fwDir of [path.join(dir, "..", "firmware"), path.join(sub, "firmware")]) {
        const binPath = path.join(fwDir, manifest[role].path);
        assert.equal(fs.existsSync(binPath), true, `missing ${binPath}`);
        const buf = fs.readFileSync(binPath);
        assert.equal(buf.length, manifest[role].size);
        assert.equal(buf[0], 0xe9);
        assert.equal(buf.length < 0xc90000, true); // не перекрывает раздел smkv (0xc90000)
      }
    }
  }
});

test("object_configurator and base_configurator are properly split and cover all app.js IDs", () => {
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const objHtml = fs.readFileSync(path.join(dir, "..", "object_configurator", "index.html"), "utf8");
  const baseHtml = fs.readFileSync(path.join(dir, "..", "base_configurator", "index.html"), "utf8");
  const appJsObj = fs.readFileSync(path.join(dir, "..", "object_configurator", "js", "app.js"), "utf8");
  const appJsBase = fs.readFileSync(path.join(dir, "..", "base_configurator", "js", "app.js"), "utf8");
  assert.equal(appJsObj, appJsBase);

  const objIds = new Set([...objHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  const baseIds = new Set([...baseHtml.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));

  // Разделение интерфейсов: в объектном нет базы и создания сети, в базовом нет объектового.
  assert.equal(objIds.has("tab-object"), true);
  assert.equal(objIds.has("tab-base"), false);
  assert.equal(objIds.has("tab-newnet"), false);
  assert.equal(baseIds.has("tab-base"), true);
  assert.equal(baseIds.has("tab-newnet"), true);
  assert.equal(baseIds.has("tab-object"), false);

  const allHtmlIds = new Set([...objIds, ...baseIds]);
  const usedIds = new Set([...appJsObj.matchAll(/\$\("([^"]+)"\)/g)].map((m) => m[1]));
  const missing = [...usedIds].filter((id) => !allHtmlIds.has(id));
  assert.deepEqual(missing, []);
});
