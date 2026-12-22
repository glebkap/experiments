#!/usr/bin/env python3
"""Создание сети и настройка приборов по USB (протокол — docs/protocol.md, «Настройка по USB»).

  smcfg.py newnet --freq-khz 868950 --bw 125 --sf 9 --cr 5 --tx 14 [--region "#msk"] [--path-hash-size 1|2|3]
  smcfg.py info PORT
  smcfg.py provision-base PORT --secret SMS1-… --net SMN1-… --rr 1 --line 1 [--base-id 1]
  smcfg.py set-object PORT --net SMN1-… --object N [--config файл.json]
                        [--arm-input N --arm-level high|low] [--drop-queue]
  smcfg.py get PORT
  smcfg.py state PORT [--watch]
  smcfg.py erase PORT

Коды выхода: 0 — успех, 1 — отказ (ответ с "ok": false или неверные аргументы), 2 — нет ответа.
Секретный ключ сети печатает только newnet.
"""
import argparse
import base64
import json
import secrets
import sys
import time
import warnings

with warnings.catch_warnings():
    # cryptography предупреждает об устаревшем Python 3.8 (стенд)
    warnings.simplefilter("ignore")
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

import serial

BAUD = 115200
REPLY_TIMEOUT_S = 3.0
MAX_REQ_BYTES = 3072
MAX_RX_BUF = 65536
INPUT_COUNT = 12
LEGACY_INPUT_COUNT = 7
LEGACY_INPUT_COUNT_V4 = 14

NET_PREFIX = "SMN1-"
SECRET_PREFIX = "SMS1-"
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_SPACE = " \t\n\r\v\f"
BW_KHZ = {62.5: 625, 125.0: 1250, 250.0: 2500, 500.0: 5000}


# --- строки «код сети» и «секретный ключ сети» (как firmware/lib/proto/src/netcode.cpp) ---

def _crc16(data):
    """CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _encode(prefix, data):
    return prefix + base64.b32encode(bytes(data)).decode("ascii").rstrip("=")


def _ascii_lower(ch):
    return chr(ord(ch) + 32) if "A" <= ch <= "Z" else ch


MAX_REGION_LEN = 30
_NET_BIN_MIN = 43
_NET_BIN_MAX = 41 + 1 + MAX_REGION_LEN + 2   # 74


def normalize_region(region):
    """Нормализует имя региона MeshCore: '' (не задан) или '#<имя>' (2..30 символов [A-Za-z0-9_-])."""
    if region is None:
        return ""
    if not isinstance(region, str):
        raise ValueError("регион должен быть строкой")
    s = region.strip()
    if not s:
        return ""
    if not s.startswith("#"):
        s = "#" + s
    if not (2 <= len(s) <= MAX_REGION_LEN):
        raise ValueError("длина региона с '#' вне 2…%d символов" % MAX_REGION_LEN)
    for ch in s[1:]:
        if not (ch.isascii() and (ch.isalnum() or ch in "-_")):
            raise ValueError("регион допускает только латиницу, цифры, '-' и '_'")
    return s


def _decode_range(s, prefix, min_want, max_want):
    """<prefix><base32> -> [min_want..max_want] байт; ValueError при любой ошибке."""
    if not isinstance(s, str):
        raise ValueError("не строка")
    s = s.lstrip(_SPACE)
    head = s[:len(prefix)]
    if len(head) != len(prefix) or "".join(_ascii_lower(c) for c in head) != prefix.lower():
        raise ValueError("нет префикса " + prefix)
    body = s[len(prefix):]
    out = bytearray()
    acc = bits = 0
    for i, ch in enumerate(body):
        if ch in "- ":
            continue
        if ch in _SPACE:   # прочие пробельные — только в конце строки
            if any(c not in _SPACE for c in body[i:]):
                raise ValueError("пробельный символ внутри строки")
            break
        v = _ALPHABET.find(ch.upper()) if ch.isascii() else -1
        if v < 0:
            raise ValueError("символ вне алфавита")
        acc = (acc << 5) | v
        bits += 5
        if bits >= 8:
            if len(out) >= max_want:
                raise ValueError("строка длиннее нужного")
            out.append(acc >> (bits - 8))
            bits -= 8
            acc &= (1 << bits) - 1
    if not (min_want <= len(out) <= max_want) or bits >= 5 or acc != 0:
        raise ValueError("неверная длина строки")
    return bytes(out)


def _decode(s, prefix, want):
    """<prefix><base32> -> ровно want байт; ValueError при любой ошибке."""
    return _decode_range(s, prefix, want, want)


def _check_fields(freq_khz, bw_hz100, sf, cr, tx_dbm, region="", path_hash_size=1):
    if not 150000 <= freq_khz <= 960000:
        raise ValueError("частота вне 150000…960000 кГц")
    if bw_hz100 not in (625, 1250, 2500, 5000):
        raise ValueError("полоса не 62.5/125/250/500 кГц")
    if not 5 <= sf <= 12:
        raise ValueError("SF вне 5…12")
    if not 5 <= cr <= 8:
        raise ValueError("CR вне 5…8")
    if not -128 <= tx_dbm <= 127:
        raise ValueError("мощность вне -128…127 дБм")
    if path_hash_size not in (1, 2, 3):
        raise ValueError("размер хэша пути вне 1…3 байт")
    return normalize_region(region)


def format_netcode(base_pub, freq_khz, bw_hz100, sf, cr, tx_dbm, region="", path_hash_size=1):
    """Код сети SMN1-…; ValueError, если поля вне границ."""
    if len(base_pub) != 32:
        raise ValueError("base_pub — 32 байта")
    reg = _check_fields(freq_khz, bw_hz100, sf, cr, tx_dbm, region, path_hash_size)
    cr_byte = (cr & 0x0F) | ((path_hash_size - 1) << 6)
    b = bytes(base_pub) + freq_khz.to_bytes(4, "little") + bw_hz100.to_bytes(2, "little") + \
        bytes([sf, cr_byte, tx_dbm & 0xFF])
    if reg:
        rb = reg.encode("ascii")
        b += bytes([len(rb)]) + rb
    return _encode(NET_PREFIX, b + _crc16(b).to_bytes(2, "little"))


def parse_netcode(s):
    """SMN1-… -> dict(base_pub, freq_khz, bw_hz100, sf, cr, tx_dbm, path_hash_size, region); ValueError при ошибке."""
    b = _decode_range(s, NET_PREFIX, _NET_BIN_MIN, _NET_BIN_MAX)
    if len(b) == _NET_BIN_MIN:
        crc_off = 41
        region = ""
    else:
        if len(b) < 46:
            raise ValueError("неверная длина кода сети")
        rlen = b[41]
        if not (2 <= rlen <= MAX_REGION_LEN) or len(b) != 44 + rlen:
            raise ValueError("неверная длина региона в коде сети")
        try:
            region = b[42:42 + rlen].decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("неверная кодировка региона в коде сети")
        if not region.startswith("#") or normalize_region(region) != region:
            raise ValueError("неверный регион в коде сети")
        crc_off = 42 + rlen
    if _crc16(b[:crc_off]) != int.from_bytes(b[crc_off:crc_off + 2], "little"):
        raise ValueError("неверная контрольная сумма кода сети")
    if (b[39] & 0x30) != 0:
        raise ValueError("неверные зарезервированные биты CR/хэша пути")
    ph_mode = (b[39] >> 6) & 0x03
    if ph_mode > 2:
        raise ValueError("неверный размер хэша пути в коде сети")
    cr = b[39] & 0x0F
    ph_size = ph_mode + 1
    tx = b[40] - 256 if b[40] >= 128 else b[40]
    r = {"base_pub": b[:32], "freq_khz": int.from_bytes(b[32:36], "little"),
         "bw_hz100": int.from_bytes(b[36:38], "little"), "sf": b[38], "cr": cr,
         "tx_dbm": tx, "path_hash_size": ph_size, "region": region}
    _check_fields(r["freq_khz"], r["bw_hz100"], r["sf"], r["cr"], r["tx_dbm"],
                  r["region"], r["path_hash_size"])
    return r


def format_secret(priv):
    if len(priv) != 32:
        raise ValueError("закрытый ключ — 32 байта")
    return _encode(SECRET_PREFIX, bytes(priv) + _crc16(priv).to_bytes(2, "little"))


def parse_secret(s):
    """SMS1-… -> 32 байта закрытого ключа; ValueError при ошибке (секрет в сообщение не попадает)."""
    b = _decode(s, SECRET_PREFIX, 34)
    if _crc16(b[:32]) != int.from_bytes(b[32:], "little"):
        raise ValueError("неверная контрольная сумма секретного ключа")
    return b[:32]


def public_key(priv):
    """Открытый ключ X25519 по закрытому."""
    return X25519PrivateKey.from_private_bytes(bytes(priv)).public_key().public_bytes_raw()


# --- настройки прибора ---

def default_cfg(obj, base_id=1):
    """cfg по умолчанию (§6 проекта): все 12 свободных входов Heltec V4 выключены."""
    return {
        "object": obj, "base_id": base_id, "test_min": 30, "retries": 4, "batt_mv": 3500, "screen_s": 60,
        "inputs": [{"purpose": "off", "contact": "nc", "zone": i + 1, "part": 1, "debounce_ms": 300,
                    "restore": True, "min_s": 30, "code": 0} for i in range(INPUT_COUNT)],
    }


# --- порт ---

def _open(port):
    s = serial.Serial()
    s.port = port
    s.baudrate = BAUD   # 8N1 по умолчанию
    s.timeout = 0.1
    s.write_timeout = REPLY_TIMEOUT_S
    try:
        # DTR и RTS остаются поднятыми, как их поднимает драйвер при открытии: у ESP32-S3
        # (USB-Serial/JTAG) состояние RTS=1, DTR=0 сбрасывает плату, а сброс DTR раньше
        # RTS проходит через него. При закрытии драйвер опускает обе линии разом.
        s.dtr = True
        s.rts = True
    except (serial.SerialException, OSError, ValueError):
        pass
    s.open()
    return s


def _reply_of(line):
    try:
        r = json.loads(line.decode("utf-8", "replace"))
    except ValueError:
        return None
    return r if isinstance(r, dict) and isinstance(r.get("ok"), bool) else None


def _request_on(s, obj, timeout=REPLY_TIMEOUT_S):
    payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    if len(payload) - 1 > MAX_REQ_BYTES:
        raise ValueError("запрос длиннее %d байт" % MAX_REQ_BYTES)
    s.reset_input_buffer()
    s.write(payload)
    s.flush()
    deadline = time.monotonic() + timeout
    buf = b""
    while time.monotonic() < deadline:
        buf += s.read(s.in_waiting or 1)
        if len(buf) > MAX_RX_BUF:
            buf = buf[-MAX_RX_BUF:]
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            r = _reply_of(line)
            if r is not None:
                return r
    return None


def request(port, obj, timeout=REPLY_TIMEOUT_S):
    """Отправляет obj одной строкой JSON; ответ (dict) или None, если ответа нет за timeout.

    Строки, не являющиеся ответом (журнал прошивки), пропускаются.
    """
    s = _open(port)
    try:
        return _request_on(s, obj, timeout=timeout)
    finally:
        s.close()


def _print_reply(port, r, explain=None):
    if r is None:
        print("нет ответа от %s" % port, file=sys.stderr)
        return 2
    if r.get("ok") is not True:
        print("ошибка: %s" % r.get("err", "?"), file=sys.stderr)
        hint = explain(r) if explain is not None else None
        if hint:
            print(hint, file=sys.stderr)
        return 1
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


def _run(port, obj, explain=None):
    """Запрос и вывод ответа; код выхода. explain(ответ) — пояснение к отказу или None."""
    try:
        r = request(port, obj)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    except (serial.SerialException, OSError) as e:
        print("порт %s: %s" % (port, e), file=sys.stderr)
        return 2
    return _print_reply(port, r, explain)


def _fail(msg):
    print(msg, file=sys.stderr)
    return 1


# --- подкоманды ---

def cmd_newnet(a):
    bw = BW_KHZ.get(a.bw)
    if bw is None:
        return _fail("--bw: 62.5, 125, 250 или 500")
    priv = secrets.token_bytes(32)
    try:
        net = format_netcode(public_key(priv), a.freq_khz, bw, a.sf, a.cr, a.tx,
                             region=a.region, path_hash_size=a.path_hash_size)
    except ValueError as e:
        return _fail(str(e))
    print("Секретный ключ сети (только для provision-base, хранить в тайне): " + format_secret(priv))
    print("Код сети: " + net)
    return 0


def _load_secret_arg(a):
    if getattr(a, "secret_file", None):
        if a.secret is not None:
            raise ValueError("задайте либо --secret, либо --secret-file")
        try:
            with open(a.secret_file, encoding="utf-8") as f:
                return f.read().strip()
        except OSError as e:
            raise ValueError(f"{a.secret_file}: {e}")
    if a.secret == "-":
        return sys.stdin.readline().strip()
    if not a.secret:
        raise ValueError("требуется --secret или --secret-file")
    return a.secret


def cmd_provision_base(a):
    if not 0 <= a.rr <= 99:
        return _fail("--rr: номер приёмника 0…99")
    if not 0 <= a.line <= 9:
        return _fail("--line: номер линии 0…9")
    if not 0 <= a.base_id <= 255:
        return _fail("--base-id: ID базовой 0…255")
    try:
        secret_str = _load_secret_arg(a)
    except ValueError as e:
        return _fail(str(e))
    try:
        priv = parse_secret(secret_str)
    except ValueError:
        return _fail("неверный секретный ключ сети")
    try:
        net = parse_netcode(a.net)
    except ValueError as e:
        return _fail("неверный код сети: %s" % e)
    if public_key(priv) != net["base_pub"]:
        return _fail("секретный ключ и код сети относятся к разным сетям")
    req = {"cmd": "provision", "secret": secret_str, "net": a.net, "rr": a.rr, "line": a.line,
           "base_id": a.base_id}
    return _run(a.port, req, _explain_provision)


def _explain_provision(r):
    if r.get("err") != "not_empty":
        return None
    return ("Во flash базового прибора есть очередь событий от прежней настройки; настройка не "
            "выполнена, ничего не записано.\n"
            "Базовый настраивается только на чистой плате: сначала сотрите её "
            "(esptool erase_flash, затем прошивка) — эта очередь будет потеряна, — и повторите.")


def _apply_arm_key(cfg, n, level):
    """Вход n (1…12) — ключ взятия/снятия: high — контакт nc, low — no. Текст отказа или None."""
    ins = cfg.get("inputs")
    if not isinstance(ins, list) or len(ins) not in (LEGACY_INPUT_COUNT, INPUT_COUNT, LEGACY_INPUT_COUNT_V4) or not all(isinstance(x, dict) for x in ins):
        return "cfg: inputs должен быть списком из %d (или %d) объектов" % (INPUT_COUNT, LEGACY_INPUT_COUNT)
    if n > len(ins):
        return "--arm-input: номер входа %d превышает число входов в конфиге (%d)" % (n, len(ins))
    x = ins[n - 1]
    x["purpose"] = "arm_key"
    x["contact"] = "nc" if level == "high" else "no"
    seen = set()
    for y in ins:
        if y.get("purpose") != "arm_key":
            continue
        p = y.get("part")
        if type(p) is not int or not 0 <= p <= 99:
            return "cfg: у входа-ключа неверный раздел (part 0…99)"
        if p in seen:
            return "в разделе %s больше одного входа-ключа взятия/снятия" % p
        seen.add(p)
    return None


def cmd_set_object(a):
    if not 1 <= a.object <= 9999:
        return _fail("--object: номер объекта 1…9999")
    if a.base_id is not None and not 0 <= a.base_id <= 255:
        return _fail("--base-id: ID базовой 0…255")
    if (a.arm_input is None) != (a.arm_level is None):
        return _fail("--arm-input и --arm-level задаются только вместе")
    if a.arm_input is not None and not 1 <= a.arm_input <= INPUT_COUNT:
        return _fail("--arm-input: номер входа 1…%d" % INPUT_COUNT)
    try:
        parse_netcode(a.net)
    except ValueError as e:
        return _fail("неверный код сети: %s" % e)
    if a.config is None:
        cfg = default_cfg(a.object, base_id=1 if a.base_id is None else a.base_id)
    else:
        try:
            with open(a.config, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            return _fail("%s: %s" % (a.config, e))
        if not isinstance(cfg, dict):
            return _fail("%s: ожидается объект cfg" % a.config)
        cfg["object"] = a.object
        if a.base_id is not None:
            cfg["base_id"] = a.base_id
    if a.arm_input is not None:
        err = _apply_arm_key(cfg, a.arm_input, a.arm_level)
        if err:
            return _fail(err)
    req = {"cmd": "set", "net": a.net, "cfg": cfg}
    if a.drop_queue:
        req["queue"] = "drop"
    return _run(a.port, req, _explain_set)


def _explain_set(r):
    if r.get("err") != "queue_not_empty":
        return None
    return ("В очереди прибора %s недоставленных событий, поднятых от прежнего номера объекта или "
            "прежней сети; под новыми настройками они не уйдут.\n"
            "Варианты:\n"
            "  1) дождаться доставки: smcfg.py state PORT, пока link.queued не станет 0, и повторить;\n"
            "  2) повторить с --drop-queue: эти события будут удалены и до ЦО не дойдут."
            % r.get("queued", "?"))


def cmd_state(a):
    if not a.watch:
        return _run(a.port, {"cmd": "state"})
    try:
        s = _open(a.port)
    except (serial.SerialException, OSError) as e:
        print("порт %s: %s" % (a.port, e), file=sys.stderr)
        return 2
    try:
        while True:
            try:
                r = _request_on(s, {"cmd": "state"})
            except (serial.SerialException, OSError) as e:
                print("порт %s: %s" % (a.port, e), file=sys.stderr)
                return 2
            rc = _print_reply(a.port, r)
            if rc == 1:
                return 1
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        s.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="smcfg.py", description="Создание сети и настройка приборов по USB.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("newnet", help="новая сеть: секретный ключ и код сети")
    s.add_argument("--freq-khz", type=int, default=868950)
    s.add_argument("--bw", type=float, default=125.0, help="кГц: 62.5, 125, 250, 500")
    s.add_argument("--sf", type=int, default=9)
    s.add_argument("--cr", type=int, default=5)
    s.add_argument("--tx", type=int, default=14, help="мощность, дБм")
    s.add_argument("--path-hash-size", type=int, choices=[1, 2, 3], default=1,
                   help="размер хэша пути MeshCore, байт: 1 (стандарт), 2 или 3 (по умолчанию 1)")
    s.add_argument("--region", default="", help="регион/scope MeshCore (напр. #msk; по умолчанию не задан)")
    s.set_defaults(fn=cmd_newnet)

    s = sub.add_parser("info", help="вид прошивки, версия, настроен ли прибор")
    s.add_argument("port")
    s.set_defaults(fn=lambda a: _run(a.port, {"cmd": "info"}))

    s = sub.add_parser("provision-base", help="настроить базовый прибор (однократно)")
    s.add_argument("port")
    s.add_argument("--secret", help="секретный ключ SMS1-… или '-' для чтения из stdin")
    s.add_argument("--secret-file", help="путь к файлу с секретным ключом SMS1-…")
    s.add_argument("--net", required=True)
    s.add_argument("--rr", type=int, default=1, help="номер приёмника Sur-Gard, 0…99")
    s.add_argument("--line", type=int, default=1, help="номер линии Sur-Gard, 0…9")
    s.add_argument("--base-id", type=int, default=1, help="ID базовой станции в сети, 0…255 (по умолчанию 1)")
    s.set_defaults(fn=cmd_provision_base)

    s = sub.add_parser("set-object", help="записать настройки объектового прибора")
    s.add_argument("port")
    s.add_argument("--net", required=True)
    s.add_argument("--object", type=int, required=True, help="номер объекта 1…9999")
    s.add_argument("--base-id", type=int, default=None, help="ID целевой базовой станции, 0…255 (по умолчанию 1)")
    s.add_argument("--config", help="JSON-файл в форме cfg")
    s.add_argument("--arm-input", type=int, help="вход-ключ взятия/снятия, 1…12 (только вместе с --arm-level)")
    s.add_argument("--arm-level", choices=["high", "low"],
                   help="high — на охране при разомкнутом контакте (высокий уровень), low — при замкнутом "
                        "на GND; без ключей — как в файле настроек, по умолчанию всегда под охраной")
    s.add_argument("--drop-queue", action="store_true",
                   help="при смене номера объекта или сети удалить недоставленные события")
    s.set_defaults(fn=cmd_set_object)

    s = sub.add_parser("get", help="прочитать настройки объектового прибора")
    s.add_argument("port")
    s.set_defaults(fn=lambda a: _run(a.port, {"cmd": "get"}))

    s = sub.add_parser("state", help="состояние входов, связи и радио")
    s.add_argument("port")
    s.add_argument("--watch", action="store_true", help="повторять каждую секунду до Ctrl-C")
    s.set_defaults(fn=cmd_state)

    s = sub.add_parser("erase", help="стереть ключ, настройки и очередь")
    s.add_argument("port")
    s.set_defaults(fn=lambda a: _run(a.port, {"cmd": "erase"}))

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
