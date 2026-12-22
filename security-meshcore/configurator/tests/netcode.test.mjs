import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { x25519, publicKey } from "../base_configurator/js/x25519.js";
import {
  crc16,
  normalizeRegion,
  formatNetcode,
  parseNetcode,
  formatSecret,
  parseSecret,
  secretMatchesNetcode,
  createNetwork,
  radioWarnings,
  formatNetSummary,
  formatTxPowerLabel,
  TX_POWER_OPTIONS,
  fromHex,
  toHex,
} from "../base_configurator/js/netcode.js";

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
    const region = v.region || "";
    const pathHashSize = v.path_hash_size || 1;
    const formatted = formatNetcode({
      basePub: fromHex(v.base_pub),
      freqKhz: v.freq_khz,
      bwHz100: v.bw_hz100,
      sf: v.sf,
      cr: v.cr,
      txDbm: v.tx_dbm,
      region,
      pathHashSize,
    });
    assert.equal(formatted, v.str);

    const parsed = parseNetcode(v.str);
    assert.equal(toHex(parsed.basePub), v.base_pub);
    assert.equal(parsed.freqKhz, v.freq_khz);
    assert.equal(parsed.bwHz100, v.bw_hz100);
    assert.equal(parsed.sf, v.sf);
    assert.equal(parsed.cr, v.cr);
    assert.equal(parsed.txDbm, v.tx_dbm);
    assert.equal(parsed.pathHashSize, pathHashSize);
    assert.equal(parsed.region, region);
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

test("createNetwork & secretMatchesNetcode (with and without region)", () => {
  const net1 = createNetwork({ freqKhz: 868950, bwHz100: 1250, sf: 9, cr: 5, txDbm: 14 });
  const net2 = createNetwork({ freqKhz: 868856, bwHz100: 625, sf: 7, cr: 7, txDbm: 14, region: "msk-01", pathHashSize: 2 });
  assert.equal(secretMatchesNetcode(net1.secret, net1.netcode), true);
  assert.equal(secretMatchesNetcode(net1.secret, net2.netcode), false);
  assert.equal(secretMatchesNetcode(net2.secret, net2.netcode), true);
  const p1 = parseNetcode(net1.netcode);
  const p2 = parseNetcode(net2.netcode);
  assert.equal(p1.region, "");
  assert.equal(p1.pathHashSize, 1);
  assert.equal(p2.region, "#msk-01");
  assert.equal(p2.pathHashSize, 2);
  assert.match(formatNetSummary(p1), /868\.95 МГц.*125 кГц.*SF9.*14 дБм \(25 мВт\)$/);
  assert.match(formatNetSummary(p2), /868\.856 МГц.*62\.5 кГц.*SF7.*CR 4\/7.*14 дБм \(25 мВт\) · путь 2 Б · регион #msk-01/);
  assert.throws(
    () => createNetwork({ pathHashSize: 4 }),
    /размер хэша пути/
  );
  assert.equal(TX_POWER_OPTIONS.length, 38); // -9..28 дБм (максимум Heltec V4: 28 дБм / 631 мВт)
  assert.equal(formatTxPowerLabel(14), "14 дБм (25 мВт)");
  assert.equal(formatTxPowerLabel(20), "20 дБм (100 мВт)");
  assert.equal(formatTxPowerLabel(28), "28 дБм (631 мВт)");
  assert.equal(formatTxPowerLabel(0), "0 дБм (1 мВт)");
  assert.equal(formatTxPowerLabel(-9), "−9 дБм (0.13 мВт)");
  assert.equal(normalizeRegion("  "), "");
  assert.equal(normalizeRegion("test_1"), "#test_1");
  assert.throws(() => normalizeRegion("#"), /длина/);
  assert.throws(() => normalizeRegion("bad region"), /латиницу/);
  assert.throws(() => normalizeRegion("a".repeat(30)), /длина/);
});

test("radioWarnings flags frequency outside RF band and power > 14 / > 28 dBm", () => {
  assert.deepEqual(radioWarnings({ freqKhz: 868950, txDbm: 14 }), []);
  assert.equal(radioWarnings({ freqKhz: 869618, txDbm: 14 }).length, 1);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: 20 }).length, 1);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: 28 }).length, 1);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: 30 }).length, 2);
  assert.equal(radioWarnings({ freqKhz: 868950, txDbm: -12 }).length, 1);
  assert.throws(() => createNetwork({ randomBytes: new Uint8Array(16) }), /32/);
  assert.throws(() => fromHex("zzzz"), /hex/);
});
