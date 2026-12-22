"""Автотесты для deploy/backend/app.py (квоты, учёт chip_id, AES-GCM тикеты, персистентность, админка)."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as backend  # noqa: E402


def _make_fw_dir(tmp_path: Path) -> tuple[Path, bytes, bytes]:
    fw_dir = tmp_path / "firmware"
    fw_dir.mkdir()
    base_bytes = b"BASE_FIRMWARE_IMAGE_" + bytes(range(256)) * 4
    obj_bytes = b"OBJECT_FIRMWARE_IMAGE_" + bytes(reversed(range(256))) * 5
    (fw_dir / "base.bin").write_bytes(base_bytes)
    (fw_dir / "object.bin").write_bytes(obj_bytes)
    manifest = {
        "version": "0.1.4",
        "base": {
            "path": "base.bin",
            "version": "0.1.4",
            "address": "0x0",
            "size": len(base_bytes),
            "sha256": hashlib.sha256(base_bytes).hexdigest(),
        },
        "object": {
            "path": "object.bin",
            "version": "0.1.4",
            "address": "0x0",
            "size": len(obj_bytes),
            "sha256": hashlib.sha256(obj_bytes).hexdigest(),
        },
    }
    (fw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return fw_dir, base_bytes, obj_bytes


class LiveBackend:
    def __init__(self, db_path: Path, fw_dir: Path, **store_kwargs) -> None:
        self.store = backend.FlashStore(db_path=db_path, firmware_dir=fw_dir, **store_kwargs)
        self.srv = backend.FlashHTTPServer(("127.0.0.1", 0), self.store)
        self.port = self.srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=3)

    def req(
        self,
        method: str,
        path: str,
        *,
        scope: str | None = None,
        user: str = "tester",
        client_hdr: bool = True,
        json_body: dict | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers: dict[str, str] = {}
        if scope is not None:
            headers["X-App-Scope"] = scope
        if user:
            headers["X-Remote-User"] = user
        if client_hdr:
            headers["X-SM-Client"] = backend.REQUIRED_CLIENT_HEADER
        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        r = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers.items()), e.read()


def test_chip_id_dedup_separate_limits_and_aes_gcm(tmp_path: Path) -> None:
    fw_dir, base_bytes, obj_bytes = _make_fw_dir(tmp_path)
    db_path = tmp_path / "state.sqlite3"
    srv = LiveBackend(db_path, fw_dir, default_base_limit=1, default_object_limit=2)
    try:
        # 1. Без X-SM-Client запрос отклоняется (защита от прямых ссылок)
        st, _, _ = srv.req(
            "POST",
            "/api/flash/start",
            scope="base",
            client_hdr=False,
            json_body={"chip": "ESP32-S3", "chip_id": "aa:bb:cc:dd:ee:01"},
        )
        assert st == 403

        # 2. Первая прошивка базовой платы aa:bb:cc:dd:ee:01 списывает 1 слот из 1
        # Используем реальную строку чипа из esptool-js со скобками
        st, _, raw = srv.req(
            "POST",
            "/api/flash/start",
            scope="base",
            json_body={
                "chip": "ESP32-S3 (QFN56) (revision v0.2)",
                "chip_id": "AA:BB:CC:DD:EE:01",
                "erase_all": False,
            },
        )
        assert st == 200
        start = json.loads(raw)
        assert start["is_reflash"] is False
        assert start["quota"]["used"] == 1
        assert start["quota"]["remaining"] == 0
        assert start["quota"]["exhausted"] is True

        # 3. Получаем зашифрованный образ и расшифровываем AES-256-GCM с AAD=role:ticket
        st, hdrs, ct = srv.req(
            "POST",
            "/api/flash/payload",
            scope="base",
            json_body={"ticket": start["ticket"]},
        )
        assert st == 200
        assert "no-store" in hdrs.get("Cache-Control", "")
        key = base64.b64decode(start["key_b64"])
        nonce = base64.b64decode(start["nonce_b64"])
        plain = AESGCM(key).decrypt(nonce, ct, f"base:{start['ticket']}".encode("utf-8"))
        assert plain == base_bytes

        # 4. Повторное использование тикета запрещено (410 Gone)
        st, _, _ = srv.req(
            "POST",
            "/api/flash/payload",
            scope="base",
            json_body={"ticket": start["ticket"]},
        )
        assert st == 410

        # 5. Новая базовая плата при исчерпанном лимите -> 429
        st, _, raw = srv.req(
            "POST",
            "/api/flash/start",
            scope="base",
            json_body={"chip": "ESP32-S3", "chip_id": "aa:bb:cc:dd:ee:02"},
        )
        assert st == 429
        assert json.loads(raw)["error"] == "quota_exceeded"

        # 6. Перепрошивка УЖЕ зарегистрированной платы aa:bb:cc:dd:ee:01 разрешена даже при 0 остатке!
        st, _, raw = srv.req(
            "POST",
            "/api/flash/start",
            scope="base",
            json_body={"chip": "ESP32-S3", "chip_id": "aa:bb:cc:dd:ee:01"},
        )
        assert st == 200
        reflash = json.loads(raw)
        assert reflash["is_reflash"] is True
        assert reflash["quota"]["used"] == 1

        # 7. Лимит object независим от base (даже тот же chip_id учитывается отдельно)
        st, _, raw = srv.req(
            "POST",
            "/api/flash/start",
            scope="object",
            json_body={"chip": "ESP32-S3", "chip_id": "aa:bb:cc:dd:ee:01"},
        )
        assert st == 200
        obj_start = json.loads(raw)
        assert obj_start["is_reflash"] is False
        assert obj_start["quota"]["used"] == 1
        assert obj_start["quota"]["limit"] == 2

        # Scope изоляция: тикет object нельзя выкачать через scope=base
        st, _, _ = srv.req(
            "POST",
            "/api/flash/payload",
            scope="base",
            json_body={"ticket": obj_start["ticket"]},
        )
        assert st == 404

        # Через scope=object скачивается и расшифровывается корректно
        st, _, ct_obj = srv.req(
            "POST",
            "/api/flash/payload",
            scope="object",
            json_body={"ticket": obj_start["ticket"]},
        )
        assert st == 200
        plain_obj = AESGCM(base64.b64decode(obj_start["key_b64"])).decrypt(
            base64.b64decode(obj_start["nonce_b64"]),
            ct_obj,
            f"object:{obj_start['ticket']}".encode("utf-8"),
        )
        assert plain_obj == obj_bytes

        # finish логируется
        st, _, _ = srv.req(
            "POST",
            "/api/flash/finish",
            scope="object",
            json_body={"ticket": obj_start["ticket"], "ok": True, "detail": "chip=ESP32-S3"},
        )
        assert st == 200
    finally:
        srv.close()


def test_persistence_across_restart_and_admin_controls(tmp_path: Path) -> None:
    fw_dir, _, _ = _make_fw_dir(tmp_path)
    db_path = tmp_path / "persist.sqlite3"

    # Запуск 1: прошиваем 1 base и 1 object
    srv1 = LiveBackend(db_path, fw_dir, default_base_limit=1, default_object_limit=5)
    try:
        st, _, _ = srv1.req(
            "POST",
            "/api/flash/start",
            scope="base",
            json_body={"chip": "ESP32-S3", "chip_id": "11:22:33:44:55:01"},
        )
        assert st == 200
        st, _, _ = srv1.req(
            "POST",
            "/api/flash/start",
            scope="object",
            json_body={"chip": "ESP32-S3", "chip_id": "11:22:33:44:55:02"},
        )
        assert st == 200
        # Неадминский scope не пускает в админку
        st, _, _ = srv1.req("GET", "/api/admin/summary", scope="base")
        assert st == 404
    finally:
        srv1.close()

    # Запуск 2 (имитация перезагрузки сервера / пересоздания контейнера)
    srv2 = LiveBackend(db_path, fw_dir, default_base_limit=99, default_object_limit=99)
    try:
        st, _, raw = srv2.req("GET", "/api/admin/summary", scope="admin")
        assert st == 200
        summary = json.loads(raw)
        # Счётчики и прежние лимиты сохранились (default_* не перезаписали БД)
        assert summary["quotas"]["base"]["used"] == 1
        assert summary["quotas"]["base"]["limit"] == 1
        assert summary["quotas"]["object"]["used"] == 1
        assert summary["quotas"]["object"]["limit"] == 5
        assert len(summary["devices"]) == 2

        # Удаление платы в админке освобождает 1 слот base
        st, _, raw = srv2.req(
            "POST",
            "/api/admin/device/delete",
            scope="admin",
            json_body={"role": "base", "chip_id": "11:22:33:44:55:01", "decrement_used": True},
        )
        assert st == 200
        assert json.loads(raw)["quota"]["used"] == 0

        # Теперь новая базовая плата проходит
        st, _, _ = srv2.req(
            "POST",
            "/api/flash/start",
            scope="base",
            json_body={"chip": "ESP32-S3", "chip_id": "11:22:33:44:55:99"},
        )
        assert st == 200

        # Админ увеличивает лимит и сбрасывает счётчик с очисткой реестра
        st, _, raw = srv2.req(
            "POST",
            "/api/admin/quota",
            scope="admin",
            json_body={"role": "base", "limit": 10, "used": 0, "clear_devices": True},
        )
        assert st == 200
        q = json.loads(raw)["quota"]
        assert q["limit"] == 10 and q["used"] == 0 and q["devices_count"] == 0
    finally:
        srv2.close()
