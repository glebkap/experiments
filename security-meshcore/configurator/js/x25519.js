// X25519 (RFC 7748) на BigInt — без внешних зависимостей и ограничений WebCrypto.
// Используется только в браузере при создании сети и проверке пары ключей базового.

const P = (1n << 255n) - 19n;
const A24 = 121665n;

function mod(x) {
  const r = x % P;
  return r >= 0n ? r : r + P;
}

function powMod(base, exp) {
  let result = 1n;
  let b = mod(base);
  let e = exp;
  while (e > 0n) {
    if (e & 1n) result = (result * b) % P;
    b = (b * b) % P;
    e >>= 1n;
  }
  return result;
}

function decodeLE(bytes) {
  let n = 0n;
  for (let i = bytes.length - 1; i >= 0; i--) {
    n = (n << 8n) | BigInt(bytes[i]);
  }
  return n;
}

function encodeLE(n) {
  const out = new Uint8Array(32);
  let v = mod(n);
  for (let i = 0; i < 32; i++) {
    out[i] = Number(v & 0xffn);
    v >>= 8n;
  }
  return out;
}

function clampScalar(priv) {
  const s = Uint8Array.from(priv);
  s[0] &= 248;
  s[31] &= 127;
  s[31] |= 64;
  return decodeLE(s);
}

export function x25519(priv, uBytes) {
  if (!(priv instanceof Uint8Array) || priv.length !== 32) {
    throw new Error("закрытый ключ — 32 байта");
  }
  if (!(uBytes instanceof Uint8Array) || uBytes.length !== 32) {
    throw new Error("координата u — 32 байта");
  }
  const k = clampScalar(priv);
  const uMasked = Uint8Array.from(uBytes);
  uMasked[31] &= 127;
  const x1 = mod(decodeLE(uMasked));

  let x2 = 1n;
  let z2 = 0n;
  let x3 = x1;
  let z3 = 1n;
  let swap = 0n;

  for (let t = 254; t >= 0; t--) {
    const kt = (k >> BigInt(t)) & 1n;
    swap ^= kt;
    if (swap) {
      [x2, x3] = [x3, x2];
      [z2, z3] = [z3, z2];
    }
    swap = kt;

    const A = mod(x2 + z2);
    const AA = mod(A * A);
    const B = mod(x2 - z2);
    const BB = mod(B * B);
    const E = mod(AA - BB);
    const C = mod(x3 + z3);
    const D = mod(x3 - z3);
    const DA = mod(D * A);
    const CB = mod(C * B);
    x3 = mod((DA + CB) * (DA + CB));
    z3 = mod(x1 * mod((DA - CB) * (DA - CB)));
    x2 = mod(AA * BB);
    z2 = mod(E * mod(AA + mod(A24 * E)));
  }

  if (swap) {
    [x2, x3] = [x3, x2];
    [z2, z3] = [z3, z2];
  }

  const invZ2 = powMod(z2, P - 2n);
  return encodeLE(x2 * invZ2);
}

const BASEPOINT = new Uint8Array(32);
BASEPOINT[0] = 9;

export function publicKey(priv) {
  return x25519(priv, BASEPOINT);
}
