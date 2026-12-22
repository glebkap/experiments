"""Сервер выдачи прошивок с квотами, одноразовыми тикетами (AES-256-GCM) и админкой.

Работает за Nginx с разделением доменов по заголовку X-App-Scope (base | object | admin).
Все счётчики, лимиты и журнал прошивок хранятся в SQLite (WAL, synchronous=FULL) в Docker volume
и сохраняются при перезагрузках и пересборках контейнеров.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROLES = ("base", "object")
VALID_SCOPES = ("base", "object", "admin")
TICKET_TTL_SEC = 45
# Клиентский маркер: не даёт открыть эндпоинт прямой ссылкой из адресной строки браузера.
REQUIRED_CLIENT_HEADER = "sm-web-flasher-v1"
MAC_RE = re.compile(r"^[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}$")
CHIP_RE = re.compile(r"^[A-Za-z0-9._()/,+ -]{1,96}$")


def utc_now() -> int:
    return int(time.time())


def _safe_int(val: Any, *, min_v: int = 0, max_v: int = 1_000_000) -> int | None:
    if isinstance(val, bool):
        return None
    if not isinstance(val, int):
        return None
    if val < min_v or val > max_v:
        return None
    return val


class FlashStore:
    """Потокобезопасное персистентное хранилище счётчиков, лимитов, тикетов и аудита."""

    def __init__(
        self,
        db_path: str | Path,
        firmware_dir: str | Path,
        *,
        default_base_limit: int = 5,
        default_object_limit: int = 50,
        ticket_ttl_sec: int = TICKET_TTL_SEC,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.firmware_dir = Path(firmware_dir)
        self.default_limits = {
            "base": max(0, int(default_base_limit)),
            "object": max(0, int(default_object_limit)),
        }
        self.ticket_ttl_sec = max(5, int(ticket_ttl_sec))
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS quotas (
                        role TEXT PRIMARY KEY CHECK (role IN ('base', 'object')),
                        used INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
                        max_limit INTEGER NOT NULL DEFAULT 0 CHECK (max_limit >= 0),
                        updated_at INTEGER NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS registered_devices (
                        role TEXT NOT NULL CHECK (role IN ('base', 'object')),
                        chip_id TEXT NOT NULL,
                        chip_name TEXT NOT NULL DEFAULT '',
                        first_seen_at INTEGER NOT NULL,
                        last_seen_at INTEGER NOT NULL,
                        flash_count INTEGER NOT NULL DEFAULT 1 CHECK (flash_count >= 1),
                        last_version TEXT NOT NULL DEFAULT '',
                        last_actor TEXT NOT NULL DEFAULT '',
                        last_ip TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (role, chip_id)
                    );

                    CREATE TABLE IF NOT EXISTS flash_tickets (
                        ticket_id TEXT PRIMARY KEY,
                        role TEXT NOT NULL CHECK (role IN ('base', 'object')),
                        key_b64 TEXT NOT NULL,
                        nonce_b64 TEXT NOT NULL,
                        fw_version TEXT NOT NULL,
                        fw_size INTEGER NOT NULL,
                        fw_address INTEGER NOT NULL,
                        chip TEXT NOT NULL DEFAULT '',
                        mac TEXT NOT NULL DEFAULT '',
                        is_reflash INTEGER NOT NULL DEFAULT 0,
                        actor TEXT NOT NULL DEFAULT '',
                        client_ip TEXT NOT NULL DEFAULT '',
                        erase_all INTEGER NOT NULL DEFAULT 0,
                        created_at INTEGER NOT NULL,
                        expires_at INTEGER NOT NULL,
                        consumed_at INTEGER,
                        completed_at INTEGER,
                        status TEXT NOT NULL DEFAULT 'issued'
                    );

                    CREATE TABLE IF NOT EXISTS flash_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        action TEXT NOT NULL,
                        actor TEXT NOT NULL DEFAULT '',
                        client_ip TEXT NOT NULL DEFAULT '',
                        chip TEXT NOT NULL DEFAULT '',
                        mac TEXT NOT NULL DEFAULT '',
                        fw_version TEXT NOT NULL DEFAULT '',
                        detail TEXT NOT NULL DEFAULT ''
                    );

                    CREATE INDEX IF NOT EXISTS idx_flash_events_ts ON flash_events(ts DESC, id DESC);
                    CREATE INDEX IF NOT EXISTS idx_flash_tickets_exp ON flash_tickets(expires_at);
                    CREATE INDEX IF NOT EXISTS idx_reg_devices_role ON registered_devices(role, last_seen_at DESC);
                    """
                )
                conn.execute("BEGIN IMMEDIATE")
                now = utc_now()
                for role in ROLES:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO quotas (role, used, max_limit, updated_at)
                        VALUES (?, 0, ?, ?)
                        """,
                        (role, self.default_limits[role], now),
                    )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def load_manifest(self) -> dict[str, Any]:
        manifest_path = self.firmware_dir / "manifest.json"
        if not manifest_path.is_file():
            return {}
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def get_firmware_meta(self, role: str) -> dict[str, Any] | None:
        if role not in ROLES:
            return None
        manifest = self.load_manifest()
        entry = manifest.get(role)
        if not isinstance(entry, dict):
            return None
        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path:
            return None
        # Защита от path traversal
        candidate = (self.firmware_dir / rel_path).resolve()
        root = self.firmware_dir.resolve()
        if root not in candidate.parents or not candidate.is_file():
            return None
        raw_addr = entry.get("address", 0)
        try:
            address = int(raw_addr, 16) if isinstance(raw_addr, str) else int(raw_addr)
        except (TypeError, ValueError):
            return None
        if address < 0:
            return None
        size = candidate.stat().st_size
        version = str(entry.get("version") or manifest.get("version") or "?")
        sha256_val = str(entry.get("sha256") or "")
        return {
            "role": role,
            "file_path": candidate,
            "version": version,
            "size": size,
            "address": address,
            "sha256": sha256_val,
        }

    def get_quotas(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT role, used, max_limit, updated_at FROM quotas ORDER BY role"
                ).fetchall()
                dev_rows = conn.execute(
                    """
                    SELECT role, COUNT(*) AS devices_count, COALESCE(SUM(flash_count), 0) AS total_flashes
                    FROM registered_devices
                    GROUP BY role
                    """
                ).fetchall()
                dev_map = {
                    str(r["role"]): (int(r["devices_count"]), int(r["total_flashes"]))
                    for r in dev_rows
                }
                result: dict[str, dict[str, Any]] = {}
                for r in rows:
                    role = str(r["role"])
                    used = int(r["used"])
                    max_limit = int(r["max_limit"])
                    remaining = max(0, max_limit - used)
                    dev_cnt, total_fl = dev_map.get(role, (0, 0))
                    result[role] = {
                        "used": used,
                        "limit": max_limit,
                        "remaining": remaining,
                        "exhausted": used >= max_limit,
                        "devices_count": dev_cnt,
                        "total_flashes": total_fl,
                        "updated_at": int(r["updated_at"]),
                    }
                return result
            finally:
                conn.close()

    def get_role_status(self, role: str) -> dict[str, Any]:
        quotas = self.get_quotas()
        q = quotas[role]
        meta = self.get_firmware_meta(role)
        fw_info = None
        if meta is not None:
            fw_info = {
                "version": meta["version"],
                "size": meta["size"],
                "address": hex(meta["address"]),
                "available": True,
            }
        return {
            "role": role,
            "firmware": fw_info,
            "quota": q,
        }

    def issue_flash_ticket(
        self,
        role: str,
        *,
        chip: str,
        mac: str,
        erase_all: bool,
        actor: str,
        client_ip: str,
    ) -> tuple[dict[str, Any] | None, str | None, HTTPStatus]:
        if role not in ROLES:
            return None, "invalid_role", HTTPStatus.BAD_REQUEST

        chip_clean = (chip or "").strip()[:96]
        if chip_clean and not CHIP_RE.match(chip_clean):
            return {"error": "invalid_chip"}, "invalid_chip", HTTPStatus.BAD_REQUEST
        chip_id = (mac or "").strip().lower()
        if not chip_id or not MAC_RE.match(chip_id):
            return {"error": "chip_id_required"}, "chip_id_required", HTTPStatus.BAD_REQUEST

        meta = self.get_firmware_meta(role)
        if meta is None:
            return {"error": "firmware_missing"}, "firmware_missing", HTTPStatus.SERVICE_UNAVAILABLE

        now = utc_now()
        ticket_id = secrets.token_urlsafe(32)
        key_bytes = secrets.token_bytes(32)
        nonce_bytes = secrets.token_bytes(12)
        key_b64 = base64.b64encode(key_bytes).decode("ascii")
        nonce_b64 = base64.b64encode(nonce_bytes).decode("ascii")
        expires_at = now + self.ticket_ttl_sec

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                # Подчищаем протухшие тикеты (история уже в flash_events)
                conn.execute(
                    "DELETE FROM flash_tickets WHERE expires_at < ? AND status != 'consumed'",
                    (now - 3600,),
                )
                qrow = conn.execute(
                    "SELECT used, max_limit FROM quotas WHERE role = ?", (role,)
                ).fetchone()
                used = int(qrow["used"])
                max_limit = int(qrow["max_limit"])

                existing = conn.execute(
                    "SELECT flash_count FROM registered_devices WHERE role = ? AND chip_id = ?",
                    (role, chip_id),
                ).fetchone()
                is_reflash = existing is not None

                if is_reflash:
                    new_used = used
                    new_flashes = int(existing["flash_count"]) + 1
                    conn.execute(
                        """
                        UPDATE registered_devices
                        SET chip_name = ?, last_seen_at = ?, flash_count = ?,
                            last_version = ?, last_actor = ?, last_ip = ?
                        WHERE role = ? AND chip_id = ?
                        """,
                        (
                            chip_clean,
                            now,
                            new_flashes,
                            meta["version"],
                            actor,
                            client_ip,
                            role,
                            chip_id,
                        ),
                    )
                    ev_action = "issued_reflash"
                    ev_detail = f"reflash #{new_flashes}, used={used}/{max_limit}, erase={int(bool(erase_all))}"
                else:
                    if used >= max_limit:
                        conn.execute(
                            """
                            INSERT INTO flash_events (ts, role, action, actor, client_ip, chip, mac, fw_version, detail)
                            VALUES (?, ?, 'denied_limit', ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                now,
                                role,
                                actor,
                                client_ip,
                                chip_clean,
                                chip_id,
                                meta["version"],
                                f"new chip_id blocked: used={used}/{max_limit}",
                            ),
                        )
                        conn.execute("COMMIT")
                        return (
                            {
                                "error": "quota_exceeded",
                                "message": (
                                    f"Достигнут лимит новых плат для «{role}» ({used} из {max_limit}). "
                                    f"Плата {chip_id} не зарегистрирована — обратитесь к администратору."
                                ),
                                "quota": {
                                    "used": used,
                                    "limit": max_limit,
                                    "remaining": 0,
                                    "exhausted": True,
                                },
                            },
                            "quota_exceeded",
                            HTTPStatus.TOO_MANY_REQUESTS,
                        )

                    new_used = used + 1
                    conn.execute(
                        "UPDATE quotas SET used = ?, updated_at = ? WHERE role = ?",
                        (new_used, now, role),
                    )
                    conn.execute(
                        """
                        INSERT INTO registered_devices (
                            role, chip_id, chip_name, first_seen_at, last_seen_at,
                            flash_count, last_version, last_actor, last_ip
                        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                        """,
                        (
                            role,
                            chip_id,
                            chip_clean,
                            now,
                            now,
                            meta["version"],
                            actor,
                            client_ip,
                        ),
                    )
                    ev_action = "issued_new"
                    ev_detail = f"new chip_id, used={new_used}/{max_limit}, erase={int(bool(erase_all))}"

                conn.execute(
                    """
                    INSERT INTO flash_tickets (
                        ticket_id, role, key_b64, nonce_b64, fw_version, fw_size, fw_address,
                        chip, mac, is_reflash, actor, client_ip, erase_all, created_at, expires_at, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'issued')
                    """,
                    (
                        ticket_id,
                        role,
                        key_b64,
                        nonce_b64,
                        meta["version"],
                        meta["size"],
                        meta["address"],
                        chip_clean,
                        chip_id,
                        1 if is_reflash else 0,
                        actor,
                        client_ip,
                        1 if erase_all else 0,
                        now,
                        expires_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO flash_events (ts, role, action, actor, client_ip, chip, mac, fw_version, detail)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        role,
                        ev_action,
                        actor,
                        client_ip,
                        chip_clean,
                        chip_id,
                        meta["version"],
                        ev_detail,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        return (
            {
                "ticket": ticket_id,
                "role": role,
                "chip_id": chip_id,
                "is_reflash": is_reflash,
                "version": meta["version"],
                "address": meta["address"],
                "size": meta["size"],
                "key_b64": key_b64,
                "nonce_b64": nonce_b64,
                "expires_in": self.ticket_ttl_sec,
                "quota": {
                    "used": new_used,
                    "limit": max_limit,
                    "remaining": max(0, max_limit - new_used),
                    "exhausted": new_used >= max_limit,
                },
            },
            None,
            HTTPStatus.OK,
        )

    def consume_ticket_and_encrypt(
        self,
        expected_role: str,
        ticket_id: str,
        *,
        actor: str,
        client_ip: str,
    ) -> tuple[bytes | None, dict[str, Any] | None, HTTPStatus]:
        if not ticket_id or len(ticket_id) > 128:
            return None, {"error": "invalid_ticket"}, HTTPStatus.BAD_REQUEST

        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM flash_tickets WHERE ticket_id = ?", (ticket_id,)
                ).fetchone()
                if row is None or str(row["role"]) != expected_role:
                    conn.execute("COMMIT")
                    return None, {"error": "ticket_not_found"}, HTTPStatus.NOT_FOUND
                if str(row["status"]) != "issued" or row["consumed_at"] is not None:
                    conn.execute("COMMIT")
                    return None, {"error": "ticket_already_used"}, HTTPStatus.GONE
                if int(row["expires_at"]) < now:
                    conn.execute(
                        "UPDATE flash_tickets SET status = 'expired' WHERE ticket_id = ?",
                        (ticket_id,),
                    )
                    conn.execute("COMMIT")
                    return None, {"error": "ticket_expired"}, HTTPStatus.GONE

                # Одноразовое сжигание тикета до выдачи байтов
                conn.execute(
                    "UPDATE flash_tickets SET status = 'consumed', consumed_at = ? WHERE ticket_id = ?",
                    (now, ticket_id),
                )
                conn.execute(
                    """
                    INSERT INTO flash_events (ts, role, action, actor, client_ip, chip, mac, fw_version, detail)
                    VALUES (?, ?, 'payload_sent', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        expected_role,
                        actor or str(row["actor"]),
                        client_ip or str(row["client_ip"]),
                        str(row["chip"]),
                        str(row["mac"]),
                        str(row["fw_version"]),
                        f"size={row['fw_size']}",
                    ),
                )
                key_bytes = base64.b64decode(str(row["key_b64"]))
                nonce_bytes = base64.b64decode(str(row["nonce_b64"]))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        meta = self.get_firmware_meta(expected_role)
        if meta is None:
            return None, {"error": "firmware_missing"}, HTTPStatus.SERVICE_UNAVAILABLE

        raw = meta["file_path"].read_bytes()
        # AAD связывает шифротекст с конкретной ролью и тикетом — переиспользовать нельзя.
        aad = f"{expected_role}:{ticket_id}".encode("utf-8")
        encrypted = AESGCM(key_bytes).encrypt(nonce_bytes, raw, aad)
        digest = hashlib.sha256(raw).hexdigest()
        return encrypted, {"size": len(raw), "sha256": digest}, HTTPStatus.OK

    def report_flash_result(
        self,
        expected_role: str,
        ticket_id: str,
        *,
        ok: bool,
        detail: str,
        actor: str,
        client_ip: str,
    ) -> tuple[dict[str, Any], HTTPStatus]:
        if not ticket_id or len(ticket_id) > 128:
            return {"error": "invalid_ticket"}, HTTPStatus.BAD_REQUEST
        now = utc_now()
        detail_clean = (detail or "").strip()[:240]
        action = "flash_ok" if ok else "flash_error"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM flash_tickets WHERE ticket_id = ?", (ticket_id,)
                ).fetchone()
                if row is None or str(row["role"]) != expected_role:
                    conn.execute("COMMIT")
                    return {"error": "ticket_not_found"}, HTTPStatus.NOT_FOUND
                conn.execute(
                    "UPDATE flash_tickets SET status = ?, completed_at = ? WHERE ticket_id = ?",
                    ("completed" if ok else "failed", now, ticket_id),
                )
                conn.execute(
                    """
                    INSERT INTO flash_events (ts, role, action, actor, client_ip, chip, mac, fw_version, detail)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        expected_role,
                        action,
                        actor or str(row["actor"]),
                        client_ip or str(row["client_ip"]),
                        str(row["chip"]),
                        str(row["mac"]),
                        str(row["fw_version"]),
                        detail_clean,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return {"ok": True}, HTTPStatus.OK

    def admin_summary(self, *, event_limit: int = 100) -> dict[str, Any]:
        limit_clamped = max(1, min(500, int(event_limit)))
        quotas = self.get_quotas()
        firmware: dict[str, Any] = {}
        for role in ROLES:
            meta = self.get_firmware_meta(role)
            if meta is None:
                firmware[role] = {"available": False}
            else:
                firmware[role] = {
                    "available": True,
                    "version": meta["version"],
                    "size": meta["size"],
                    "address": hex(meta["address"]),
                    "sha256": meta["sha256"],
                }

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, ts, role, action, actor, client_ip, chip, mac, fw_version, detail
                    FROM flash_events
                    ORDER BY ts DESC, id DESC
                    LIMIT ?
                    """,
                    (limit_clamped,),
                ).fetchall()
                events = [dict(r) for r in rows]

                dev_rows = conn.execute(
                    """
                    SELECT role, chip_id, chip_name, first_seen_at, last_seen_at,
                           flash_count, last_version, last_actor, last_ip
                    FROM registered_devices
                    ORDER BY last_seen_at DESC, chip_id ASC
                    """
                ).fetchall()
                devices = [dict(r) for r in dev_rows]
            finally:
                conn.close()

        return {
            "server_time": utc_now(),
            "quotas": quotas,
            "firmware": firmware,
            "devices": devices,
            "events": events,
        }

    def admin_update_quota(
        self,
        role: str,
        *,
        new_limit: int | None = None,
        new_used: int | None = None,
        clear_devices: bool = False,
        actor: str = "",
        client_ip: str = "",
    ) -> tuple[dict[str, Any], HTTPStatus]:
        if role not in ROLES:
            return {"error": "invalid_role"}, HTTPStatus.BAD_REQUEST
        if new_limit is None and new_used is None and not clear_devices:
            return {"error": "nothing_to_update"}, HTTPStatus.BAD_REQUEST

        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT used, max_limit FROM quotas WHERE role = ?", (role,)
                ).fetchone()
                old_used = int(row["used"])
                old_limit = int(row["max_limit"])
                cleared = 0
                if clear_devices:
                    cur = conn.execute("DELETE FROM registered_devices WHERE role = ?", (role,))
                    cleared = cur.rowcount
                    if new_used is None:
                        new_used = 0
                upd_used = old_used if new_used is None else new_used
                upd_limit = old_limit if new_limit is None else new_limit
                conn.execute(
                    "UPDATE quotas SET used = ?, max_limit = ?, updated_at = ? WHERE role = ?",
                    (upd_used, upd_limit, now, role),
                )
                extra = f", cleared_devices={cleared}" if clear_devices else ""
                conn.execute(
                    """
                    INSERT INTO flash_events (ts, role, action, actor, client_ip, detail)
                    VALUES (?, ?, 'admin_quota', ?, ?, ?)
                    """,
                    (
                        now,
                        role,
                        actor,
                        client_ip,
                        f"used: {old_used}->{upd_used}, limit: {old_limit}->{upd_limit}{extra}",
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        return {"ok": True, "role": role, "quota": self.get_quotas()[role]}, HTTPStatus.OK

    def admin_delete_device(
        self,
        role: str,
        chip_id: str,
        *,
        decrement_used: bool = True,
        actor: str = "",
        client_ip: str = "",
    ) -> tuple[dict[str, Any], HTTPStatus]:
        if role not in ROLES:
            return {"error": "invalid_role"}, HTTPStatus.BAD_REQUEST
        cid = (chip_id or "").strip().lower()
        if not cid or not MAC_RE.match(cid):
            return {"error": "invalid_chip_id"}, HTTPStatus.BAD_REQUEST

        now = utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "DELETE FROM registered_devices WHERE role = ? AND chip_id = ?",
                    (role, cid),
                )
                if cur.rowcount == 0:
                    conn.execute("COMMIT")
                    return {"error": "device_not_found"}, HTTPStatus.NOT_FOUND
                if decrement_used:
                    conn.execute(
                        "UPDATE quotas SET used = MAX(0, used - 1), updated_at = ? WHERE role = ?",
                        (now, role),
                    )
                conn.execute(
                    """
                    INSERT INTO flash_events (ts, role, action, actor, client_ip, mac, detail)
                    VALUES (?, ?, 'admin_device_del', ?, ?, ?, ?)
                    """,
                    (
                        now,
                        role,
                        actor,
                        client_ip,
                        cid,
                        f"decrement_used={int(bool(decrement_used))}",
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

        return {"ok": True, "role": role, "chip_id": cid, "quota": self.get_quotas()[role]}, HTTPStatus.OK


class FlashHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], store: FlashStore) -> None:
        self.store = store
        super().__init__(server_address, FlashRequestHandler)


class FlashRequestHandler(BaseHTTPRequestHandler):
    server: FlashHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Компактный лог в stdout без утечки чувствительных заголовков
        scope = self.headers.get("X-App-Scope", "-")
        user = self.headers.get("X-Remote-User", "-")
        print(f"[backend] {self.address_string()} scope={scope} user={user} {format % args}", flush=True)

    def _scope(self) -> str:
        val = (self.headers.get("X-App-Scope") or "").strip().lower()
        return val if val in VALID_SCOPES else ""

    def _actor(self) -> str:
        return (self.headers.get("X-Remote-User") or "").strip()[:64]

    def _client_ip(self) -> str:
        xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        real_ip = (self.headers.get("X-Real-IP") or "").strip()
        return (real_ip or xff or self.client_address[0])[:64]

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        data: bytes,
        status: HTTPStatus = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self, max_bytes: int = 16384) -> tuple[dict[str, Any] | None, str | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}, None
        try:
            length = int(raw_len)
        except ValueError:
            return None, "bad_content_length"
        if length < 0 or length > max_bytes:
            return None, "payload_too_large"
        if length == 0:
            return {}, None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            return None, "invalid_json"
        if not isinstance(data, dict):
            return None, "json_object_required"
        return data, None

    def _require_client_header(self) -> bool:
        val = (self.headers.get("X-SM-Client") or "").strip()
        if val != REQUIRED_CLIENT_HEADER:
            self._send_json({"error": "forbidden_client"}, HTTPStatus.FORBIDDEN)
            return False
        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self._send_json({"ok": True, "ts": utc_now()})
            return

        scope = self._scope()
        if not scope:
            self._send_json({"error": "missing_scope"}, HTTPStatus.FORBIDDEN)
            return

        if path == "/api/flash/status" and scope in ROLES:
            self._send_json(self.server.store.get_role_status(scope))
            return

        if path == "/api/admin/summary" and scope == "admin":
            qs = parse_qs(parsed.query)
            raw_limit = (qs.get("limit") or ["100"])[0]
            try:
                ev_limit = int(raw_limit)
            except ValueError:
                ev_limit = 100
            self._send_json(self.server.store.admin_summary(event_limit=ev_limit))
            return

        self._send_json({"error": "not_found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        scope = self._scope()
        if not scope:
            self._send_json({"error": "missing_scope"}, HTTPStatus.FORBIDDEN)
            return

        body, err = self._read_json_body()
        if err is not None or body is None:
            self._send_json({"error": err or "invalid_body"}, HTTPStatus.BAD_REQUEST)
            return

        if scope in ROLES:
            if path == "/api/flash/start":
                if not self._require_client_header():
                    return
                payload, _err_code, status = self.server.store.issue_flash_ticket(
                    scope,
                    chip=str(body.get("chip") or ""),
                    mac=str(body.get("chip_id") or body.get("mac") or ""),
                    erase_all=bool(body.get("erase_all", False)),
                    actor=self._actor(),
                    client_ip=self._client_ip(),
                )
                self._send_json(payload or {"error": "internal_error"}, status)
                return

            if path == "/api/flash/payload":
                if not self._require_client_header():
                    return
                ticket = str(body.get("ticket") or "").strip()
                data, meta, status = self.server.store.consume_ticket_and_encrypt(
                    scope,
                    ticket,
                    actor=self._actor(),
                    client_ip=self._client_ip(),
                )
                if data is None:
                    self._send_json(meta or {"error": "forbidden"}, status)
                    return
                self._send_bytes(
                    data,
                    HTTPStatus.OK,
                    extra_headers={
                        "X-SM-Plain-Size": str(meta["size"]) if meta else "0",
                        "X-SM-Plain-SHA256": str(meta["sha256"]) if meta else "",
                    },
                )
                return

            if path == "/api/flash/finish":
                if not self._require_client_header():
                    return
                ticket = str(body.get("ticket") or "").strip()
                res, status = self.server.store.report_flash_result(
                    scope,
                    ticket,
                    ok=bool(body.get("ok", False)),
                    detail=str(body.get("detail") or ""),
                    actor=self._actor(),
                    client_ip=self._client_ip(),
                )
                self._send_json(res, status)
                return

        if scope == "admin":
            if path == "/api/admin/quota":
                role = str(body.get("role") or "").strip().lower()
                new_limit = None
                if "limit" in body and body["limit"] is not None:
                    new_limit = _safe_int(body["limit"], min_v=0, max_v=1_000_000)
                    if new_limit is None:
                        self._send_json({"error": "invalid_limit"}, HTTPStatus.BAD_REQUEST)
                        return
                new_used = None
                if "used" in body and body["used"] is not None:
                    new_used = _safe_int(body["used"], min_v=0, max_v=1_000_000)
                    if new_used is None:
                        self._send_json({"error": "invalid_used"}, HTTPStatus.BAD_REQUEST)
                        return
                res, status = self.server.store.admin_update_quota(
                    role,
                    new_limit=new_limit,
                    new_used=new_used,
                    clear_devices=bool(body.get("clear_devices", False)),
                    actor=self._actor(),
                    client_ip=self._client_ip(),
                )
                self._send_json(res, status)
                return

            if path == "/api/admin/device/delete":
                role = str(body.get("role") or "").strip().lower()
                chip_id = str(body.get("chip_id") or "").strip()
                res, status = self.server.store.admin_delete_device(
                    role,
                    chip_id,
                    decrement_used=bool(body.get("decrement_used", True)),
                    actor=self._actor(),
                    client_ip=self._client_ip(),
                )
                self._send_json(res, status)
                return

        self._send_json({"error": "not_found"}, HTTPStatus.NOT_FOUND)


def create_server_from_env() -> FlashHTTPServer:
    host = os.environ.get("BIND_HOST", "0.0.0.0")
    port = int(os.environ.get("BIND_PORT", "8080"))
    db_path = os.environ.get("DB_PATH", "/data/flash_state.sqlite3")
    firmware_dir = os.environ.get("FIRMWARE_DIR", "/firmware")
    default_base_limit = int(os.environ.get("DEFAULT_BASE_LIMIT", "5"))
    default_object_limit = int(os.environ.get("DEFAULT_OBJECT_LIMIT", "50"))
    ticket_ttl = int(os.environ.get("TICKET_TTL_SEC", str(TICKET_TTL_SEC)))
    store = FlashStore(
        db_path=db_path,
        firmware_dir=firmware_dir,
        default_base_limit=default_base_limit,
        default_object_limit=default_object_limit,
        ticket_ttl_sec=ticket_ttl,
    )
    return FlashHTTPServer((host, port), store)


def main() -> None:
    srv = create_server_from_env()
    host, port = srv.server_address
    print(f"[backend] listening on {host}:{port}, db={srv.store.db_path}, fw={srv.store.firmware_dir}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
