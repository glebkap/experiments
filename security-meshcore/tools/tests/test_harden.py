"""Тесты tools/harden.py (разбор eFuse, dry-run и формирование команд без обращения к плате)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import harden  # noqa: E402


def test_parse_efuse_json_clean_board():
    sample = json.dumps({
        "SPI_BOOT_CRYPT_CNT": {"raw_value": "0x0", "value": "Disable"},
        "DIS_DOWNLOAD_MODE": {"raw_value": "0x0", "value": False},
        "SECURE_BOOT_EN": {"raw_value": "0x0", "value": False},
        "KEY_PURPOSE_0": {"value": "USER"},
        "KEY_PURPOSE_1": {"value": "USER"},
        "BLOCK_KEY0": {"value": "00 " * 32},
        "BLOCK_KEY1": {"value": "00 " * 32},
    })
    st = harden.parse_efuse_summary(sample)
    assert st["flash_enc_enabled"] is False
    assert st["hmac_up_blocks"] == []
    assert "BLOCK_KEY0" in st["free_key_blocks"]
    assert "BLOCK_KEY1" in st["free_key_blocks"]
    assert st["dis_download_mode"] is False


def test_parse_efuse_json_hardened_board():
    sample = json.dumps({
        "SPI_BOOT_CRYPT_CNT": {"value": 1},
        "DIS_DOWNLOAD_MODE": {"value": 1},
        "SECURE_BOOT_EN": {"value": 1},
        "KEY_PURPOSE_0": {"value": "HMAC_UP"},
        "KEY_PURPOSE_1": {"value": "XTS_AES_256_KEY_1"},
        "KEY_PURPOSE_2": {"value": "USER"},
        "BLOCK_KEY0": {"value": "?? " * 32},
        "BLOCK_KEY2": {"value": "00 " * 32},
    })
    st = harden.parse_efuse_summary(sample)
    assert st["flash_enc_enabled"] is True
    assert st["hmac_up_blocks"] == ["BLOCK_KEY0"]
    assert st["free_key_blocks"] == ["BLOCK_KEY2"]
    assert st["dis_download_mode"] is True
    assert st["secure_boot_en"] is True


def test_parse_efuse_text_fallback():
    txt = """
SPI_BOOT_CRYPT_CNT (BLOCK0)           Enables flash encryption when 1 or 3 bits are set = Enable R/W (0b001)
DIS_DOWNLOAD_MODE (BLOCK0)            Disables download mode = True R/W (0b1)
KEY_PURPOSE_0 (BLOCK0)                Purpose of KEY0 = HMAC_UP R/W (8)
KEY_PURPOSE_1 (BLOCK0)                Purpose of KEY1 = USER R/W (0)
"""
    st = harden.parse_efuse_summary(txt)
    assert st["flash_enc_enabled"] is True
    assert st["hmac_up_blocks"] == ["BLOCK_KEY0"]
    assert st["free_key_blocks"] == ["BLOCK_KEY1"]
    assert st["dis_download_mode"] is True


def test_build_burn_kv_command_and_validation():
    cmd = harden.build_burn_kv_command("/dev/ttyACM0", "BLOCK_KEY0", "/tmp/k.bin", ["espefuse.py"])
    assert cmd == ["espefuse.py", "--chip", "esp32s3", "--port", "/dev/ttyACM0",
                   "burn_key", "BLOCK_KEY0", "/tmp/k.bin", "HMAC_UP"]
    with pytest.raises(ValueError):
        harden.build_burn_kv_command("/dev/ttyACM0", "BLOCK_KEY9", "/tmp/k.bin", ["espefuse.py"])


def test_burn_kv_key_dry_run_does_not_invoke_subprocess(capsys, monkeypatch):
    called = []
    monkeypatch.setattr(harden.subprocess, "run", lambda *a, **kw: called.append(a))
    rc = harden.main(["burn-kv-key", "/dev/ttyACM0", "--block", "BLOCK_KEY0"])
    assert rc == 0
    assert called == []
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "HMAC_UP" in out
    assert "BLOCK_KEY0" in out


def test_flash_enc_plan(capsys):
    rc = harden.main(["flash-enc-plan", "--mode", "release"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CONFIG_SECURE_FLASH_ENCRYPTION_MODE_RELEASE" in out
