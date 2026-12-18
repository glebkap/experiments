import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { x25519, publicKey } from "../js/x25519.js";
import {
  crc16,
  formatNetcode,
  parseNetcode,
  formatSecret,
  parseSecret,
  secretMatchesNetcode,
  createNetwork,
  radioWarnings,
  formatNetSummary,
  fromHex,
  toHex,
} from "../js/netcode.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vectorsPath = path.resolve(__dirname, "../../tools/tests/vectors.json");
const vectors = JSON.parse(fs.readFileSync(vectorsPath, "utf8"));

test("x25519 matches RFC 7748 test vector", () => {
  const scalar = fromHex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
  const u = fromHex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
  const expected = "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552";
  assert.equal(toHex(x25519(scalar, u)), expected);
});

test("crc16 check value (123456789 -> 0x29B1)", () => {
  const bytes = new TextEncoder().encode("123456789");
  assert.equal(crc16(bytes), 0x29b1);
});

test("netcode & secret match shared C++/Python vectors.json", () => {
  for (const v of vectors.netcodes) {
    const formatted = formatNetcode({
      basePub: fromHex(v.base_pub),
      freqKhz: v.freq_khz,
      bwHz100: v.bw_hz100,
      sf: v.sf,
      cr: v.cr,
      txDbm: v.tx_dbm,
    });
    assert.equal(formatted, v.str);

    const parsed = parseNetcode(v.str);
    assert.equal(toHex(parsed.basePub), v.base_pub);
    assert.equal(parsed.freqKhz, v.freq_khz);
    assert.equal(parsed.bwHz100, v.bw_hz100);
    assert.equal(parsed.sf, v.sf);
    assert.equal(parsed.cr, v.cr);
    assert.equal(parsed.txDbm, v.tx_dbm);
  }

  for (const v of vectors.secrets) {
    const priv = fromHex(v.priv);
    assert.equal(toHex(publicKey(priv)), v.pub);
    assert.equal(formatSecret(priv), v.str);
    assert.equal(toHex(parseSecret(v.str)), v.priv);
  }
});

test("netcode accepts lowercase, dashes, leading/trailing spaces", () => {
  const s = vectors.netcodes[0].str;
  const messy = "  " + s.slice(0, 5).toLowerCase() + s.slice(5, 15).toLowerCase() + " - " + s.slice(15) + "\n";
  const parsed = parseNetcode(messy);
  assert.equal(parsed.freqKhz, 868950);
  assert.equal(parsed.txDbm, 14);
});

test("netcode and secret reject bad CRC, typos, whitespace inside, out-of-range fields", () => {
  const good = vectors.netcodes[0].str;
  const flipped = good.slice(0, -1) + (good.endsWith("A") ? "B" : "A");
  assert.throws(() => parseNetcode(flipped), /контрольная сумма/);
  assert.throws(() => parseNetcode("SMS1-" + good.slice(5)), /префикса/);
  assert.throws(() => parseNetcode(good.slice(0, 12) + "\t" + good.slice(12)), /пробельный/);
  assert.throws(() => parseSecret("SMS1-INVALID"), /дли|алфавит/);
  assert.throws(
    () =>
      formatNetcode({
        basePub: new Uint8Array(32),
        freqKhz: 100000,
        bwHz100: 1250,
        sf: 9,
        cr: 5,
        txDbm: 14,
      }),
    /частота/
  );
  assert.throws(
    () =>
      formatNetcode({
        basePub: new Uint8Array(32),
        freqKhz: 868950,
        bwHz100: 1000,
        sf: 9,
        cr: 5,
        txDbm: 14,
      }),
    /полоса/
  );
});

test("createNetwork & secretMatchesNetcode", () => {
  const net1 = createNetwork({ freqKhz: 868950, bwHz100: 1250, sf: 9, cr: 5, txDbm: 14 });
  const net2 = createNetwork({ freqKhz: 868950, bwHz100: 1250, sf: 9, cr: 5, txDbm: 14 });
  assert.equal(secretMatchesNetcode(net1.secret, net1.netcode), true);
  assert.equal(secretMatchesNetcode(net1.secret, net2.netcode), false);
  assert.match(formatNetSummary(parseNetcode(net1.netcode)), /868\.95 МГц.*125 кГц.*SF9.*14 дБм/);
});

test("radioWarnings flags frequency outside RF band and power > 14 / > 22 dBm", () => {
  assert.deepEqual(radioWarnings({ freqKhz: 868950, txDbm: 14 }), []);
  assert.equal(radioWarnings({ freqKhz: 869618, txDbm: 14 }).length, 1);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: 20 }).length, 1);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: 28 }).length, 2);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: -12 }).length, 1);
  assert.throws(() => createNetwork({ randomBytes: new Uint8Array(16) }), /32/);
  assert.throws(() => fromHex("zzzz"), /hex/);
});
