"""Тесты tools/smcfg.py. Порт прибора — пара pty с заглушкой-ответчиком."""
import json
import os
import sys
import threading
import tty

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import smcfg  # noqa: E402  (первым: глушит предупреждение cryptography о Python 3.8)
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey  # noqa: E402

B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"


class FakeDevice(object):
    """Читает строки-запросы с ведущей стороны pty и отвечает заданными ответами."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.master, self._slave = os.openpty()
        tty.setraw(self._slave)
        self.port = os.ttyname(self._slave)
        self._thread = threading.Thread(target=self._run)
        self._thread.daemon = True
        self._thread.start()

    def _run(self):
        buf = b""
        while True:
            try:
                chunk = os.read(self.master, 4096)
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.requests.append(json.loads(line.decode()))
                if self.replies:
                    os.write(self.master, (json.dumps(self.replies.pop(0)) + "\n").encode())

    def close(self):
        os.close(self.master)
        os.close(self._slave)


@pytest.fixture
def device():
    made = []

    def make(*replies):
        d = FakeDevice(replies)
        made.append(d)
        return d

    yield make
    for d in made:
        d.close()


def load_vectors():
    with open(os.path.join(HERE, "vectors.json")) as f:
        return json.load(f)


def pub_of(priv):
    return X25519PrivateKey.from_private_bytes(priv).public_key().public_bytes_raw()


def make_net(priv):
    return smcfg.format_netcode(pub_of(priv), 868950, 1250, 9, 5, 14)


def test_newnet_strings_parse_back(capsys):
    rc = smcfg.main(["newnet", "--freq-khz", "868950", "--bw", "62.5", "--sf", "9", "--cr", "5",
                     "--tx", "-3"])
    assert rc == 0
    words = capsys.readouterr().out.split()
    secret = [w for w in words if w.startswith("SMS1-")]
    net = [w for w in words if w.startswith("SMN1-")]
    assert len(secret) == 1 and len(net) == 1
    priv = smcfg.parse_secret(secret[0])
    n = smcfg.parse_netcode(net[0])
    assert n["base_pub"] == pub_of(priv)
    assert (n["freq_khz"], n["bw_hz100"], n["sf"], n["cr"], n["tx_dbm"], n["region"]) == (
        868950, 625, 9, 5, -3, ""
    )


def test_newnet_with_region_parses_back(capsys):
    rc = smcfg.main(["newnet", "--freq-khz", "868856", "--bw", "62.5", "--sf", "7", "--cr", "7",
                     "--tx", "14", "--path-hash-size", "2", "--region", "msk-1"])
    assert rc == 0
    words = capsys.readouterr().out.split()
    net = [w for w in words if w.startswith("SMN1-")]
    assert len(net) == 1
    n = smcfg.parse_netcode(net[0])
    assert n["freq_khz"] == 868856
    assert n["bw_hz100"] == 625
    assert n["sf"] == 7
    assert n["cr"] == 7
    assert n["path_hash_size"] == 2
    assert n["region"] == "#msk-1"
    assert smcfg.main(["newnet", "--region", "bad region!"]) == 1


def test_netcode_matches_cpp_vectors():
    v = load_vectors()
    assert len(v["netcodes"]) >= 3 and len(v["secrets"]) >= 2
    for e in v["netcodes"]:
        pub = bytes.fromhex(e["base_pub"])
        reg = e.get("region", "")
        ph = e.get("path_hash_size", 1)
        s = smcfg.format_netcode(pub, e["freq_khz"], e["bw_hz100"], e["sf"], e["cr"], e["tx_dbm"],
                                 region=reg, path_hash_size=ph)
        assert s == e["str"]
        n = smcfg.parse_netcode(e["str"])
        assert n == {"base_pub": pub, "freq_khz": e["freq_khz"], "bw_hz100": e["bw_hz100"],
                     "sf": e["sf"], "cr": e["cr"], "tx_dbm": e["tx_dbm"],
                     "path_hash_size": ph, "region": reg}
        # те же правила разбора, что у C++: регистр, пробелы и «-» внутри, опечатка
        assert smcfg.parse_netcode(" " + e["str"][:20].lower() + "- " + e["str"][20:] + "\n") == n
        bad = e["str"][:30] + ("B" if e["str"][30] == "A" else "A") + e["str"][31:]
        with pytest.raises(ValueError):
            smcfg.parse_netcode(bad)
    for e in v["secrets"]:
        priv = bytes.fromhex(e["priv"])
        s = e["str"]
        assert smcfg.format_secret(priv) == s
        assert smcfg.parse_secret(s) == priv
        assert pub_of(priv).hex() == e["pub"]
        low = B32[B32.index(s[-1]) | 1]   # ненулевой неиспользуемый бит, CRC та же
        assert low != s[-1]
        with pytest.raises(ValueError):
            smcfg.parse_secret(s[:-1] + low)
        with pytest.raises(ValueError):
            smcfg.parse_secret(s[:20] + "\t" + s[20:])
    with pytest.raises(ValueError):
        smcfg.parse_secret(v["netcodes"][0]["str"])


def test_set_object_sends_expected_json(device, capsys):
    net = make_net(b"\x01" * 32)
    d = device({"ok": True, "dev_pub": "ab" * 32})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "42"])
    assert rc == 0
    assert d.requests == [{"cmd": "set", "net": net, "cfg": smcfg.default_cfg(42)}]
    cfg = d.requests[0]["cfg"]
    assert (cfg["object"], cfg["base_id"], cfg["test_min"], cfg["retries"], cfg["batt_mv"], cfg["screen_s"]) == \
        (42, 1, 30, 4, 3500, 60)
    assert cfg["inputs"] == [{"purpose": "off", "contact": "nc", "zone": i + 1, "part": 1,
                              "debounce_ms": 300, "restore": True, "min_s": 30, "code": 0}
                             for i in range(14)]
    assert json.loads(capsys.readouterr().out) == {"ok": True, "dev_pub": "ab" * 32}

    d2 = device({"ok": True})
    assert smcfg.main(["set-object", d2.port, "--net", net, "--object", "42", "--base-id", "7"]) == 0
    assert d2.requests[0]["cfg"]["base_id"] == 7
    assert smcfg.main(["set-object", d2.port, "--net", net, "--object", "42", "--base-id", "256"]) == 1
    assert smcfg.main(["set-object", d2.port, "--net", net, "--object", "42", "--base-id", "-1"]) == 1


def test_set_object_with_config_file(device, tmp_path):
    cfg = smcfg.default_cfg(7)
    cfg["inputs"][0]["purpose"] = "fire"
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    net = make_net(b"\x02" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "8", "--config", str(path)])
    assert rc == 0
    cfg["object"] = 8
    assert d.requests == [{"cmd": "set", "net": net, "cfg": cfg}]


def _set_object_cfg(d):
    assert len(d.requests) == 1
    return d.requests[0]["cfg"]


def test_set_object_arm_high_sets_key_nc(device):
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "5",
                     "--arm-input", "3", "--arm-level", "high"])
    assert rc == 0
    ins = _set_object_cfg(d)["inputs"]
    assert (ins[2]["purpose"], ins[2]["contact"], ins[2]["zone"], ins[2]["part"]) == ("arm_key", "nc", 3, 1)
    assert [x["purpose"] for i, x in enumerate(ins) if i != 2] == ["off"] * (smcfg.INPUT_COUNT - 1)


def test_set_object_arm_low_sets_key_no(device):
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "5",
                     "--arm-input", "3", "--arm-level", "low"])
    assert rc == 0
    ins = _set_object_cfg(d)["inputs"]
    assert (ins[2]["purpose"], ins[2]["contact"]) == ("arm_key", "no")


def test_set_object_arm_applies_over_config_file(device, tmp_path):
    cfg = smcfg.default_cfg(7)
    cfg["inputs"][2].update({"purpose": "burglary", "zone": 77, "part": 2})
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "8", "--config", str(path),
                     "--arm-input", "3", "--arm-level", "high"])
    assert rc == 0
    x = _set_object_cfg(d)["inputs"][2]
    assert (x["purpose"], x["contact"], x["zone"], x["part"]) == ("arm_key", "nc", 77, 2)


@pytest.mark.parametrize("extra", [["--arm-input", "3"], ["--arm-level", "high"]])
def test_set_object_arm_flags_need_each_other(device, capsys, extra):
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "5"] + extra)
    assert rc != 0
    assert d.requests == []
    assert "--arm-input" in capsys.readouterr().err


def test_set_object_arm_conflicts_with_other_key_in_partition(device, tmp_path, capsys):
    cfg = smcfg.default_cfg(7)
    cfg["inputs"][0]["purpose"] = "arm_key"
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "8", "--config", str(path),
                     "--arm-input", "3", "--arm-level", "high"])
    assert rc != 0
    assert d.requests == []
    assert "ключ" in capsys.readouterr().err


@pytest.mark.parametrize("n", ["0", "15"])
def test_set_object_arm_input_out_of_range(device, capsys, n):
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "5",
                     "--arm-input", n, "--arm-level", "high"])
    assert rc != 0
    assert d.requests == []
    assert "1" in capsys.readouterr().err


def test_set_object_arm_bad_inputs_shape_in_config(device, tmp_path, capsys):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"inputs": [1, 2]}))
    net = make_net(b"\x06" * 32)
    d = device({"ok": True})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "8", "--config", str(path),
                     "--arm-input", "3", "--arm-level", "high"])
    assert rc != 0
    assert d.requests == []
    assert "inputs" in capsys.readouterr().err


def test_info_sends_info_and_prints_reply(device, capsys):
    reply = {"ok": True, "fw": "object", "ver": "0.1.0", "provisioned": False}
    d = device(reply)
    assert smcfg.main(["info", d.port]) == 0
    assert d.requests == [{"cmd": "info"}]
    assert json.loads(capsys.readouterr().out) == reply


def test_error_reply_exits_nonzero_and_prints_err(device, capsys):
    d = device({"ok": False, "err": "bad_cfg:object"})
    rc = smcfg.main(["get", d.port])
    assert rc == 1
    assert d.requests == [{"cmd": "get"}]
    assert "bad_cfg:object" in capsys.readouterr().err


def test_no_reply_exits_2(device, capsys):
    d = device()
    assert smcfg.main(["erase", d.port]) == 2
    assert d.requests == [{"cmd": "erase"}]
    assert capsys.readouterr().err


def test_provision_base_checks_pair_locally(device, capsys):
    priv = b"\x03" * 32
    secret = smcfg.format_secret(priv)
    d = device({"ok": True})
    rc = smcfg.main(["provision-base", d.port, "--secret", secret, "--net", make_net(b"\x04" * 32),
                     "--rr", "1", "--line", "1"])
    assert rc == 1
    assert d.requests == []
    rc = smcfg.main(["provision-base", d.port, "--secret", secret, "--net", make_net(priv),
                     "--rr", "2", "--line", "3"])
    assert rc == 0
    assert d.requests == [{"cmd": "provision", "secret": secret, "net": make_net(priv),
                           "rr": 2, "line": 3, "base_id": 1}]
    out = capsys.readouterr()
    assert secret[5:] not in out.out and secret[5:] not in out.err


def test_provision_base_not_empty_explains(device, capsys):
    priv = b"\x06" * 32
    secret = smcfg.format_secret(priv)
    d = device({"ok": False, "err": "not_empty"})
    rc = smcfg.main(["provision-base", d.port, "--secret", secret, "--net", make_net(priv),
                     "--rr", "1", "--line", "1"])
    assert rc != 0
    assert d.requests == [{"cmd": "provision", "secret": secret, "net": make_net(priv),
                           "rr": 1, "line": 1, "base_id": 1}]
    err = capsys.readouterr().err
    assert "not_empty" in err
    assert "очередь" in err
    assert "erase_flash" in err
    assert secret[5:] not in err


def test_set_object_drop_queue_sends_field(device):
    net = make_net(b"\x05" * 32)
    d = device({"ok": True, "dev_pub": "ab" * 32})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "456", "--drop-queue"])
    assert rc == 0
    assert d.requests == [{"cmd": "set", "net": net, "cfg": smcfg.default_cfg(456), "queue": "drop"}]


def test_set_object_queue_not_empty_explains(device, capsys):
    net = make_net(b"\x05" * 32)
    d = device({"ok": False, "err": "queue_not_empty", "queued": 3})
    rc = smcfg.main(["set-object", d.port, "--net", net, "--object", "456"])
    assert rc != 0
    assert d.requests == [{"cmd": "set", "net": net, "cfg": smcfg.default_cfg(456)}]
    err = capsys.readouterr().err
    assert "3" in err
    assert "--drop-queue" in err
    assert "link.queued" in err


def test_provision_base_secret_file_and_local_rr_line_validation(device, tmp_path, capsys):
    priv = b"\x07" * 32
    secret = smcfg.format_secret(priv)
    sf = tmp_path / "secret.txt"
    sf.write_text(secret + "\n", encoding="utf-8")
    d = device({"ok": True}, {"ok": True}, {"ok": True}, {"ok": True})
    # Неверные rr/line/base-id отклоняются до обращения к порту.
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "100", "--line", "1"]) == 1
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "1", "--line", "10"]) == 1
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "1", "--line", "1", "--base-id", "256"]) == 1
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "1", "--line", "1", "--base-id", "-1"]) == 1
    assert d.requests == []
    # Чтение секрета из файла работает штатно (по умолчанию base_id=1; 0..255 передаются явно).
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "5", "--line", "2"]) == 0
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "5", "--line", "2", "--base-id", "0"]) == 0
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "5", "--line", "2", "--base-id", "42"]) == 0
    assert smcfg.main(["provision-base", d.port, "--secret-file", str(sf), "--net", make_net(priv),
                       "--rr", "5", "--line", "2", "--base-id", "255"]) == 0
    assert d.requests == [
        {"cmd": "provision", "secret": secret, "net": make_net(priv), "rr": 5, "line": 2, "base_id": 1},
        {"cmd": "provision", "secret": secret, "net": make_net(priv), "rr": 5, "line": 2, "base_id": 0},
        {"cmd": "provision", "secret": secret, "net": make_net(priv), "rr": 5, "line": 2, "base_id": 42},
        {"cmd": "provision", "secret": secret, "net": make_net(priv), "rr": 5, "line": 2, "base_id": 255},
    ]


def test_set_object_rejects_bad_object_locally_and_reply_of_requires_bool_ok(device, capsys):
    net = make_net(b"\x08" * 32)
    d = device({"ok": True})
    assert smcfg.main(["set-object", d.port, "--net", net, "--object", "0"]) == 1
    assert smcfg.main(["set-object", d.port, "--net", net, "--object", "10000"]) == 1
    assert d.requests == []
    assert smcfg._reply_of(b'{"ok":"yes"}') is None
    assert smcfg._reply_of(b'{"ok":1}') is None
    assert smcfg._reply_of(b'{"ok":true}') == {"ok": True}
