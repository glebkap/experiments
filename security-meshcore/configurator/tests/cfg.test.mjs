import test from "node:test";
import assert from "node:assert/strict";

import {
  defaultCfg,
  validateCfg,
  detectArmMode,
  applyArmMode,
  explainError,
  loopLabel,
} from "../js/cfg.js";

test("defaultCfg is valid", () => {
  const c = defaultCfg(123);
  assert.equal(c.object, 123);
  assert.equal(c.inputs.length, 7);
  assert.deepEqual(validateCfg(c), { ok: true });
});

test("validateCfg rejects bad object, EOL on digital inputs 5-7, duplicate arm_key, bad custom code", () => {
  let c = defaultCfg(0);
  assert.equal(validateCfg(c).ok, false);

  c = defaultCfg(10000);
  assert.equal(validateCfg(c).ok, false);

  // EOL on input 5 (index 4) rejected when active
  c = defaultCfg(42);
  c.inputs[4].purpose = "burglary";
  c.inputs[4].contact = "eol";
  assert.equal(validateCfg(c).ok, false);

  // EOL2 on input 4 (index 3) allowed
  c = defaultCfg(42);
  c.inputs[3].purpose = "burglary";
  c.inputs[3].contact = "eol2";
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
