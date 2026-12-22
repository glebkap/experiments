// Строки «код сети» (SMN1-…) и «секретный ключ сети» (SMS1-…).
// Полная совместимость с firmware/lib/proto/src/netcode.cpp и tools/smcfg.py.

import { publicKey } from "./x25519.js";

export const NET_PREFIX = "SMN1-";
export const SECRET_PREFIX = "SMS1-";
export const MAX_REGION_LEN = 30;
const NET_BIN_MIN = 43;
const NET_BIN_MAX = 41 + 1 + MAX_REGION_LEN + 2; // 74
const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

export const BW_OPTIONS = [
  { khz: 62.5, hz100: 625, label: "62.5 кГц" },
  { khz: 125, hz100: 1250, label: "125 кГц" },
  { khz: 250, hz100: 2500, label: "250 кГц" },
  { khz: 500, hz100: 5000, label: "500 кГц" },
];

const VALID_BW = new Set(BW_OPTIONS.map((o) => o.hz100));

export function crc16(bytes) {
  let crc = 0xffff;
  for (let i = 0; i < bytes.length; i++) {
    crc ^= bytes[i] << 8;
    for (let bit = 0; bit < 8; bit++) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

function encodeBase32(bytes) {
  let out = "";
  let acc = 0;
  let bits = 0;
  for (let i = 0; i < bytes.length; i++) {
    acc = (acc << 8) | bytes[i];
    bits += 8;
    while (bits >= 5) {
      bits -= 5;
      out += ALPHABET[(acc >> bits) & 31];
    }
  }
  if (bits > 0) {
    out += ALPHABET[(acc << (5 - bits)) & 31];
  }
  return out;
}

function isSpace(ch) {
  return ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || ch === "\v" || ch === "\f";
}

function asciiLower(s) {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    out += c >= 65 && c <= 90 ? String.fromCharCode(c + 32) : s[i];
  }
  return out;
}

export function normalizeRegion(region = "") {
  if (region == null) return "";
  if (typeof region !== "string") throw new Error("регион должен быть строкой");
  let s = region.trim();
  if (!s) return "";
  if (!s.startsWith("#")) s = "#" + s;
  if (s.length < 2 || s.length > MAX_REGION_LEN) {
    throw new Error(`длина региона с '#' вне 2…${MAX_REGION_LEN} символов`);
  }
  if (!/^#[A-Za-z0-9_-]+$/.test(s)) {
    throw new Error("регион допускает только латиницу, цифры, '-' и '_'");
  }
  return s;
}

function decodeBase32PrefixedRange(str, prefix, minBytes, maxBytes) {
  if (typeof str !== "string") throw new Error("ожидается строка");
  let start = 0;
  while (start < str.length && isSpace(str[start])) start++;
  const s = str.slice(start);
  if (s.length < prefix.length || asciiLower(s.slice(0, prefix.length)) !== prefix.toLowerCase()) {
    throw new Error(`нет префикса ${prefix}`);
  }
  const body = s.slice(prefix.length);
  const out = [];
  let acc = 0;
  let bits = 0;
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch === "-" || ch === " ") continue;
    if (isSpace(ch)) {
      for (let j = i + 1; j < body.length; j++) {
        if (!isSpace(body[j])) throw new Error("пробельный символ внутри строки");
      }
      break;
    }
    const code = ch.charCodeAt(0);
    if (code > 127) throw new Error("символ вне алфавита");
    const upper = code >= 97 && code <= 122 ? String.fromCharCode(code - 32) : ch;
    const v = ALPHABET.indexOf(upper);
    if (v < 0) throw new Error("символ вне алфавита");
    acc = (acc << 5) | v;
    bits += 5;
    if (bits >= 8) {
      if (out.length >= maxBytes) throw new Error("строка длиннее нужного");
      bits -= 8;
      out.push((acc >> bits) & 0xff);
      acc &= (1 << bits) - 1;
    }
  }
  if (out.length < minBytes || out.length > maxBytes || bits >= 5 || acc !== 0) {
    throw new Error("неверная длина строки");
  }
  return new Uint8Array(out);
}

function decodeBase32Prefixed(str, prefix, wantBytes) {
  return decodeBase32PrefixedRange(str, prefix, wantBytes, wantBytes);
}

function checkFields({ freqKhz, bwHz100, sf, cr, txDbm, region = "", pathHashSize = 1 }) {
  if (!Number.isInteger(freqKhz) || freqKhz < 150000 || freqKhz > 960000) {
    throw new Error("частота вне 150000…960000 кГц");
  }
  if (!Number.isInteger(bwHz100) || !VALID_BW.has(bwHz100)) {
    throw new Error("полоса не 62.5/125/250/500 кГц");
  }
  if (!Number.isInteger(sf) || sf < 5 || sf > 12) {
    throw new Error("SF вне 5…12");
  }
  if (!Number.isInteger(cr) || cr < 5 || cr > 8) {
    throw new Error("CR вне 5…8");
  }
  if (!Number.isInteger(txDbm) || txDbm < -128 || txDbm > 127) {
    throw new Error("мощность вне -128…127 дБм");
  }
  if (!Number.isInteger(pathHashSize) || pathHashSize < 1 || pathHashSize > 3) {
    throw new Error("размер хэша пути вне 1…3 байт");
  }
  return normalizeRegion(region);
}

export function formatNetcode({ basePub, freqKhz, bwHz100, sf, cr, txDbm, region = "", pathHashSize = 1 }) {
  if (!(basePub instanceof Uint8Array) || basePub.length !== 32) {
    throw new Error("basePub — 32 байта");
  }
  const reg = checkFields({ freqKhz, bwHz100, sf, cr, txDbm, region, pathHashSize });
  const regBytes = reg ? new TextEncoder().encode(reg) : new Uint8Array(0);
  const totalLen = regBytes.length > 0 ? 41 + 1 + regBytes.length + 2 : NET_BIN_MIN;
  const b = new Uint8Array(totalLen);
  b.set(basePub, 0);
  const dv = new DataView(b.buffer);
  dv.setUint32(32, freqKhz, true);
  dv.setUint16(36, bwHz100, true);
  b[38] = sf;
  b[39] = (cr & 0x0f) | ((pathHashSize - 1) << 6);
  dv.setInt8(40, txDbm);
  let crcOff = 41;
  if (regBytes.length > 0) {
    b[41] = regBytes.length;
    b.set(regBytes, 42);
    crcOff = 42 + regBytes.length;
  }
  dv.setUint16(crcOff, crc16(b.subarray(0, crcOff)), true);
  return NET_PREFIX + encodeBase32(b);
}

export function parseNetcode(str) {
  const b = decodeBase32PrefixedRange(str, NET_PREFIX, NET_BIN_MIN, NET_BIN_MAX);
  const dv = new DataView(b.buffer);
  let crcOff = 41;
  let region = "";
  if (b.length !== NET_BIN_MIN) {
    if (b.length < 46) throw new Error("неверная длина кода сети");
    const rlen = b[41];
    if (rlen < 2 || rlen > MAX_REGION_LEN || b.length !== 44 + rlen) {
      throw new Error("неверная длина региона в коде сети");
    }
    region = new TextDecoder("ascii", { fatal: true }).decode(b.subarray(42, 42 + rlen));
    if (!region.startsWith("#") || normalizeRegion(region) !== region) {
      throw new Error("неверный регион в коде сети");
    }
    crcOff = 42 + rlen;
  }
  const wantCrc = dv.getUint16(crcOff, true);
  if (crc16(b.subarray(0, crcOff)) !== wantCrc) {
    throw new Error("неверная контрольная сумма кода сети");
  }
  if ((b[39] & 0x30) !== 0) {
    throw new Error("неверные зарезервированные биты CR/хэша пути");
  }
  const phMode = (b[39] >> 6) & 0x03;
  if (phMode > 2) {
    throw new Error("неверный размер хэша пути в коде сети");
  }
  const parsed = {
    basePub: b.slice(0, 32),
    freqKhz: dv.getUint32(32, true),
    bwHz100: dv.getUint16(36, true),
    sf: b[38],
    cr: b[39] & 0x0f,
    txDbm: dv.getInt8(40),
    pathHashSize: phMode + 1,
    region,
  };
  checkFields(parsed);
  return parsed;
}

export function formatSecret(priv) {
  if (!(priv instanceof Uint8Array) || priv.length !== 32) {
    throw new Error("закрытый ключ — 32 байта");
  }
  const b = new Uint8Array(34);
  b.set(priv, 0);
  new DataView(b.buffer).setUint16(32, crc16(priv), true);
  return SECRET_PREFIX + encodeBase32(b);
}

export function parseSecret(str) {
  const b = decodeBase32Prefixed(str, SECRET_PREFIX, 34);
  const wantCrc = new DataView(b.buffer).getUint16(32, true);
  if (crc16(b.subarray(0, 32)) !== wantCrc) {
    throw new Error("неверная контрольная сумма секретного ключа");
  }
  return b.slice(0, 32);
}

export function bytesEqual(a, b) {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

export function secretMatchesNetcode(secretStr, netcodeStr) {
  const priv = parseSecret(secretStr);
  const net = parseNetcode(netcodeStr);
  return bytesEqual(publicKey(priv), net.basePub);
}

export function createNetwork({
  freqKhz = 868950,
  bwHz100 = 1250,
  sf = 9,
  cr = 5,
  txDbm = 14,
  region = "",
  pathHashSize = 1,
  randomBytes = null,
} = {}) {
  const priv = new Uint8Array(32);
  if (randomBytes) {
    if (randomBytes.length !== 32) {
      throw new Error("randomBytes должен содержать ровно 32 байта");
    }
    priv.set(randomBytes);
  } else {
    globalThis.crypto.getRandomValues(priv);
  }
  const basePub = publicKey(priv);
  const netcode = formatNetcode({ basePub, freqKhz, bwHz100, sf, cr, txDbm, region, pathHashSize });
  const secret = formatSecret(priv);
  return { secret, netcode, basePub };
}

export function radioWarnings({ freqKhz, txDbm }) {
  const warnings = [];
  if (freqKhz < 868700 || freqKhz > 869200) {
    warnings.push(
      `Частота ${(freqKhz / 1000).toFixed(3)} МГц вне разрешённой безлицензионной полосы РФ 868.7–869.2 МГц (ГКРЧ 07-20-03-001 прил. 11).`
    );
  }
  if (txDbm > 14) {
    warnings.push(
      `Мощность ${formatTxPowerLabel(txDbm)} выше безлицензионного предела РФ 14 дБм (25 мВт). На Heltec V4 внешний усилитель (PA) работает до ~28 дБм (631 мВт).`
    );
  }
  if (txDbm < -9) {
    warnings.push(
      `Мощность ${txDbm} дБм ниже минимальной для SX1262 (−9 дБм); прошивка ограничит её значением −9 дБм.`
    );
  }
  if (txDbm > 28) {
    warnings.push(
      `Выходной усилитель Heltec V4 ограничивает реальную мощность на антенне уровнем ~28±1 дБм (~630–800 мВт); вход SX1262 зажимается на 22 дБм.`
    );
  }
  return warnings;
}

export const TX_POWER_MIN_DBM = -9;
export const TX_POWER_MAX_DBM = 28;

export function dbmToMw(dbm) {
  return Math.pow(10, dbm / 10);
}

export function formatTxPowerLabel(dbm) {
  const mw = dbmToMw(dbm);
  let mwStr;
  if (mw >= 10) {
    mwStr = String(Math.round(mw));
  } else if (mw >= 1) {
    mwStr = mw.toFixed(1).replace(/\.0$/, "");
  } else {
    mwStr = mw.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  }
  const sign = dbm < 0 ? "−" : "";
  return `${sign}${Math.abs(dbm)} дБм (${mwStr} мВт)`;
}

export const TX_POWER_OPTIONS = Array.from(
  { length: TX_POWER_MAX_DBM - TX_POWER_MIN_DBM + 1 },
  (_, i) => {
    const dbm = TX_POWER_MIN_DBM + i;
    return { dbm, label: formatTxPowerLabel(dbm) };
  }
);

export function formatNetSummary(net) {
  const mhz = (net.freqKhz / 1000).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  const bw = (net.bwHz100 / 10).toString();
  const ph = net.pathHashSize && net.pathHashSize > 1 ? ` · путь ${net.pathHashSize} Б` : "";
  const reg = net.region ? ` · регион ${net.region}` : "";
  return `${mhz} МГц · BW ${bw} кГц · SF${net.sf} · CR 4/${net.cr} · ${formatTxPowerLabel(net.txDbm)}${ph}${reg}`;
}

export function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function fromHex(hex) {
  if (typeof hex !== "string" || hex.length % 2 !== 0 || !/^[0-9a-fA-F]*$/.test(hex)) {
    throw new Error("неверная hex-строка");
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
