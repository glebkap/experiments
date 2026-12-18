"""Тесты tools/sc_sim.py. Порт ЦО — пара pty, ведущая сторона играет базовый прибор."""
import json
import os
import select
import sys
import threading
import time
import tty

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import sc_sim  # noqa: E402

EVENT = b"5011 180123E13001003\x14"
HEARTBEAT = b"1011" + b" " * 11 + b"@" + b" " * 4 + b"\x14"


def test_parse_cid():
    r = sc_sim.parse_line(b"5011 180123E13001003")
    assert r["kind"] == "event"
    assert (r["rr"], r["line"], r["object"]) == (1, 1, 123)
    assert (r["qual"], r["code"], r["part"], r["zone"]) == ("E", 130, 1, 3)
    assert sc_sim.parse_line(EVENT) == r


def test_parse_heartbeat():
    r = sc_sim.parse_line(HEARTBEAT)
    assert r == {"kind": "heartbeat", "rr": 1, "line": 1}


def test_parse_bad_line():
    for raw in (b"", b"\x00\xff", b"5011 180123X13001003", b"5011 180123E1300100", HEARTBEAT[:-2],
                EVENT[:-1] + b"\n", HEARTBEAT[:-1] + b"\n"):
        r = sc_sim.parse_line(raw)
        assert r["kind"] == "bad"
        assert r["raw"] == raw.hex()


def run_sim(capsys, lines, extra, duration=1.0):
    """Запускает имитатор на ведомой стороне pty, шлёт lines, возвращает (ответы, записи JSON)."""
    master, slave = os.openpty()
    tty.setraw(slave)
    port = os.ttyname(slave)
    result = {}

    def target():
        result["rc"] = sc_sim.main([port, "--duration", str(duration), "--json"] + extra)

    th = threading.Thread(target=target)
    th.start()
    time.sleep(0.3)
    replies = b""
    for line in lines:
        if isinstance(line, float):  # пауза
            time.sleep(line)
            continue
        os.write(master, line)
        time.sleep(0.15)
        while select.select([master], [], [], 0)[0]:
            replies += os.read(master, 64)
    th.join()
    os.close(master)
    os.close(slave)
    assert result["rc"] == 0
    out = capsys.readouterr().out
    return replies, [json.loads(s) for s in out.splitlines()]


def test_acks_events_over_pty(capsys):
    replies, recs = run_sim(capsys, [EVENT, HEARTBEAT, b"junk\x14"], [])
    assert replies == b"\x06\x06"
    assert [r["kind"] for r in recs] == ["event", "heartbeat", "bad"]
    assert [r["reply"] for r in recs] == ["ack", "ack", "none"]
    assert recs[0]["object"] == 123


def test_drop_ack_every_second(capsys):
    replies, recs = run_sim(capsys, [EVENT] * 4, ["--drop-ack", "2"])
    assert replies == b"\x06\x06"
    assert [r["reply"] for r in recs] == ["ack", "none", "ack", "none"]


def test_nak(capsys):
    replies, recs = run_sim(capsys, [EVENT] * 3, ["--nak", "2"])
    assert replies == b"\x06\x15\x06"
    assert [r["reply"] for r in recs] == ["ack", "nak", "ack"]


def test_silent_for(capsys):
    replies, recs = run_sim(capsys, [EVENT, EVENT, 0.6, EVENT], ["--silent-for", "0.6"], duration=1.6)
    assert replies == b"\x06"
    assert [r["reply"] for r in recs] == ["none", "none", "ack"]


def test_overlong_line_is_one_bad(capsys):
    replies, recs = run_sim(capsys, [b"A" * 200 + b"\x14", EVENT], [])
    assert [r["kind"] for r in recs] == ["bad", "event"]
    assert [r["reply"] for r in recs] == ["none", "ack"]
    assert replies == b"\x06"


def test_negative_counts_rejected():
    for opt in ("--drop-ack", "--nak", "--duration", "--silent-for"):
        with pytest.raises(SystemExit):
            sc_sim.main(["/dev/null", opt, "-1"])
    with pytest.raises(SystemExit):
        sc_sim.main(["/dev/null", "--duration", "nan"])


def test_port_open_failure(capsys):
    assert sc_sim.main(["/dev/nonexistent-sc-sim", "--duration", "0.1"]) == 2
    assert "не удалось открыть порт" in capsys.readouterr().err
