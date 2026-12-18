#!/usr/bin/env python3
"""Имитатор ЦО: принимает строки Sur-Gard от базового прибора, печатает их и отвечает ACK/NAK.

  sc_sim.py PORT [--rtscts] [--drop-ack N] [--nak N] [--silent-for SEC] [--duration SEC] [--json]

Порт: 38400, 7 бит, чётность even, 1 стоп-бит. Строка заканчивается 0x14.
Ответ: 0x06 на событие и на контроль связи, ничего на негодную строку.
--drop-ack N — не отвечать на каждое N-е событие; --nak N — отвечать 0x15 на каждое N-е
(если совпали, побеждает --drop-ack); --silent-for SEC — первые SEC секунд ничего не отвечать.
Коды выхода: 0 — штатное завершение (--duration или Ctrl-C), 2 — порт не открылся.
"""
import argparse
import json
import math
import re
import sys
import time

import serial

BAUD = 38400
TERM = 0x14
ACK = b"\x06"
NAK = b"\x15"
MAX_LINE = 64  # без терминатора длиннее — одна негодная строка

_EVENT = re.compile(rb"5(\d{2})(\d) 18(\d{4})([ER])(\d{3})(\d{2})(\d{3})")
_HEARTBEAT = re.compile(rb"1(\d{2})(\d) {11}@ {4}")


def parse_line(data):
    """Разбирает строку Sur-Gard (с 0x14 на конце или без). Не бросает исключений."""
    data = bytes(data)
    if data.endswith(bytes([TERM])):
        data = data[:-1]
    m = _EVENT.fullmatch(data)
    if m:
        return {
            "kind": "event",
            "rr": int(m.group(1)),
            "line": int(m.group(2)),
            "object": int(m.group(3)),
            "qual": m.group(4).decode(),
            "code": int(m.group(5)),
            "part": int(m.group(6)),
            "zone": int(m.group(7)),
        }
    m = _HEARTBEAT.fullmatch(data)
    if m:
        return {"kind": "heartbeat", "rr": int(m.group(1)), "line": int(m.group(2))}
    return {"kind": "bad", "raw": data.hex()}


def _report(msg, t, reply, as_json):
    if as_json:
        out = dict(msg)
        out["t"] = round(t, 3)
        out["reply"] = reply
        print(json.dumps(out), flush=True)
        return
    parts = ["%.3f" % t, msg["kind"]]
    if msg["kind"] == "event":
        parts += [str(msg["object"]), msg["qual"], str(msg["code"]), str(msg["part"]), str(msg["zone"])]
    if msg["kind"] == "bad":
        parts.append(msg["raw"])
    parts.append(reply)
    print(" ".join(parts), flush=True)


def _decide(msg, events, args, silent):
    """Ответ на разобранную строку: (байты или None, имя ответа)."""
    if msg["kind"] == "bad" or silent:
        return None, "none"
    if msg["kind"] == "event":
        if args.drop_ack and events % args.drop_ack == 0:
            return None, "none"
        if args.nak and events % args.nak == 0:
            return NAK, "nak"
    return ACK, "ack"


def run(ser, args):
    start = time.monotonic()
    end = start + args.duration if args.duration is not None else None
    buf = bytearray()
    skipping = False  # хвост слишком длинной строки: пропуск до ближайшего 0x14
    events = 0

    def handle(raw):
        nonlocal events
        msg = parse_line(raw)
        if msg["kind"] == "event":
            events += 1
        t = time.monotonic() - start
        data, name = _decide(msg, events, args, t < args.silent_for)
        if data:
            ser.write(data)
            ser.flush()
        _report(msg, t, name, args.json)

    while end is None or time.monotonic() < end:
        chunk = ser.read(ser.in_waiting or 1)
        for b in chunk:
            if skipping:
                skipping = b != TERM
            elif b == TERM:
                handle(bytes(buf))
                buf = bytearray()
            else:
                buf.append(b)
                if len(buf) > MAX_LINE:
                    handle(bytes(buf))
                    buf = bytearray()
                    skipping = True


def _non_negative(text):
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("не может быть отрицательным")
    return n


def _non_negative_float(text):
    x = float(text)
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError("ожидается конечное число >= 0")
    return x


def main(argv=None):
    p = argparse.ArgumentParser(prog="sc_sim.py", description="Имитатор ЦО (приёмник Sur-Gard).")
    p.add_argument("port")
    p.add_argument("--rtscts", action="store_true", help="аппаратное управление потоком")
    p.add_argument("--drop-ack", type=_non_negative, default=0, metavar="N", help="не отвечать на каждое N-е событие")
    p.add_argument("--nak", type=_non_negative, default=0, metavar="N", help="отвечать 0x15 на каждое N-е событие")
    p.add_argument("--silent-for", type=_non_negative_float, default=0.0, metavar="SEC", help="молчать первые SEC секунд")
    p.add_argument("--duration", type=_non_negative_float, default=None, metavar="SEC", help="завершиться через SEC секунд")
    p.add_argument("--json", action="store_true", help="по объекту JSON на строку")
    args = p.parse_args(argv)

    try:
        ser = serial.Serial(
            args.port, BAUD, bytesize=serial.SEVENBITS, parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_ONE, timeout=0.05, write_timeout=1.0, rtscts=args.rtscts)
    except (serial.SerialException, OSError, ValueError) as e:
        print("не удалось открыть порт %s: %s" % (args.port, e), file=sys.stderr)
        return 2
    try:
        run(ser, args)
    except KeyboardInterrupt:
        pass
    except (serial.SerialException, OSError) as e:
        print("ошибка порта %s: %s" % (args.port, e), file=sys.stderr)
        return 2
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
