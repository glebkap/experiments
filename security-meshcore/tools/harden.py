#!/usr/bin/env python3
"""Инструмент аппаратной защиты плат ESP32-S3 (Этап 3: шифрование NVS и flash).

  harden.py status PORT                    — прочитать eFuse платы (только чтение, безопасно)
  harden.py burn-kv-key PORT [--block BLOCK_KEY0] [--execute]
                                           — прожечь случайный 256-бит ключ HMAC_UP в eFuse
                                             (по умолчанию DRY-RUN; без --execute ничего не жжёт)
  harden.py flash-enc-plan [--mode development|release]
                                           — вывести команды ESP-IDF / espefuse для шифрования flash

ВНИМАНИЕ: запись eFuse необратима! На стендовых платах используйте только `status` и dry-run.
"""
import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile

VALID_BLOCKS = tuple(f"BLOCK_KEY{i}" for i in range(6))


def _is_truthy_efuse(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    s = str(val).strip().lower()
    return s in ("1", "true", "enable", "enabled", "yes")


def _extract_json(text):
    idx = text.find("{")
    if idx < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, idx)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def find_espefuse():
    """Находит исполняемый файл espefuse.py или запускает через python -m espefuse."""
    for name in ("espefuse.py", "espefuse"):
        p = shutil.which(name)
        if p:
            return [p]
    return [sys.executable, "-m", "espefuse"]


def parse_efuse_summary(text):
    """Разбирает вывод `espefuse.py --chip esp32s3 summary` (текст или JSON-объект)."""
    info = {
        "flash_crypt_cnt": 0,
        "flash_enc_enabled": False,
        "hmac_up_blocks": [],
        "free_key_blocks": [],
        "dis_download_mode": False,
        "secure_boot_en": False,
    }
    data = _extract_json(text)
    if data is not None:
        crypt_entry = data.get("SPI_BOOT_CRYPT_CNT", {})
        if not isinstance(crypt_entry, dict):
            crypt_entry = {}
        raw_val = crypt_entry.get("raw_value")
        if raw_val is not None:
            try:
                crypt_cnt = int(str(raw_val), 0)
            except ValueError:
                crypt_cnt = 0
        elif isinstance(crypt_entry.get("value"), int):
            crypt_cnt = crypt_entry["value"]
        else:
            crypt_cnt = 1 if str(crypt_entry.get("value", "")).lower().startswith("enable") else 0
        info["flash_crypt_cnt"] = crypt_cnt
        info["flash_enc_enabled"] = bin(crypt_cnt).count("1") % 2 == 1
        info["dis_download_mode"] = _is_truthy_efuse(data.get("DIS_DOWNLOAD_MODE", {}).get("value", 0))
        info["secure_boot_en"] = _is_truthy_efuse(data.get("SECURE_BOOT_EN", {}).get("value", 0))
        for i in range(6):
            blk = f"BLOCK_KEY{i}"
            key_p = f"KEY_PURPOSE_{i}"
            kp_entry = data.get(key_p)
            if not isinstance(kp_entry, dict):
                continue
            purpose = str(kp_entry.get("value", "")).upper()
            if "HMAC_UP" in purpose:
                info["hmac_up_blocks"].append(blk)
            elif purpose in ("USER", "0"):
                blk_entry = data.get(blk)
                if not isinstance(blk_entry, dict):
                    continue
                if kp_entry.get("writable") is False or blk_entry.get("writable") is False:
                    continue
                if blk_entry.get("readable") is False:
                    continue
                val = str(blk_entry.get("value", ""))
                # Защищённый от чтения блок ("?? ?? ...") или неполное значение не считаются пустыми.
                if "?" in val:
                    continue
                hex_only = "".join(c for c in val.replace("0x", "") if c in "0123456789abcdefABCDEF")
                if len(hex_only) == 64 and set(hex_only) == {"0"}:
                    info["free_key_blocks"].append(blk)
        return info

    # Текстовый разбор (на случай старого espefuse без --format json)
    key_purposes = {}
    key_blocks = {}
    lines = text.splitlines()
    for idx_line, line in enumerate(lines):
        s = line.strip()
        if s.startswith("SPI_BOOT_CRYPT_CNT"):
            # Пример: SPI_BOOT_CRYPT_CNT (BLOCK0) ... = Disable R/W (0b000)
            if "0b" in s:
                bits = s.split("0b", 1)[1].split(")", 1)[0]
                if bits and set(bits) <= {"0", "1"}:
                    cnt = int(bits, 2)
                    info["flash_crypt_cnt"] = cnt
                    info["flash_enc_enabled"] = bits.count("1") % 2 == 1
        elif s.startswith("DIS_DOWNLOAD_MODE") and "= True" in s:
            info["dis_download_mode"] = True
        elif s.startswith("SECURE_BOOT_EN") and "= True" in s:
            info["secure_boot_en"] = True
        for i in range(6):
            if s.startswith(f"KEY_PURPOSE_{i} "):
                key_purposes[i] = s.upper()
            elif s.startswith(f"BLOCK_KEY{i} "):
                # Содержимое может быть на этой же или следующей строке (espefuse summary).
                chunk = s
                if idx_line + 1 < len(lines) and not re.match(r"^[A-Z0-9_]+\s+\(BLOCK", lines[idx_line + 1].strip()):
                    chunk += " " + lines[idx_line + 1].strip()
                key_blocks[i] = chunk
    for i in range(6):
        blk = f"BLOCK_KEY{i}"
        p = key_purposes.get(i, "")
        if "HMAC_UP" in p:
            info["hmac_up_blocks"].append(blk)
        elif "USER" in p and "R/W" in p:
            bline = key_blocks.get(i, "")
            # Без явного подтверждения R/W и 32 нулевых байт блок не считается свободным.
            if not bline or "?" in bline or "R/W" not in bline:
                continue
            eq = bline.split("=", 1)[1] if "=" in bline else bline
            bytes_hex = re.findall(r"\b[0-9a-fA-F]{2}\b", eq)
            if len(bytes_hex) == 32 and all(b == "00" for b in bytes_hex):
                info["free_key_blocks"].append(blk)
    return info


def query_efuse_summary(port):
    """Читает eFuse summary с платы; возвращает (parsed_dict, None) или (None, err_text)."""
    try:
        cmd = find_espefuse() + ["--chip", "esp32s3", "--port", port, "summary", "--format", "json"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            cmd2 = find_espefuse() + ["--chip", "esp32s3", "--port", port, "summary"]
            r = subprocess.run(cmd2, capture_output=True, text=True)
            if r.returncode != 0:
                return None, (r.stderr or r.stdout or f"espefuse exit {r.returncode}")
    except OSError as e:
        return None, str(e)
    return parse_efuse_summary(r.stdout), None


def _fmt_cmd(cmd):
    return " ".join(shlex.quote(c) for c in cmd)


def build_burn_kv_command(port, block, key_path, espefuse_cmd=None):
    """Формирует команду espefuse burn_key для прошивки аппаратного ключа HMAC_UP."""
    if block not in VALID_BLOCKS:
        raise ValueError(f"неверный блок ключа: {block} (ожидается BLOCK_KEY0…BLOCK_KEY5)")
    cmd = list(espefuse_cmd if espefuse_cmd is not None else find_espefuse())
    cmd += [
        "--chip", "esp32s3",
        "--port", port,
        "burn_key",
        block,
        key_path,
        "HMAC_UP",
    ]
    return cmd


def cmd_status(args):
    parsed, err = query_efuse_summary(args.port)
    if parsed is None:
        sys.stderr.write(err.rstrip() + "\n")
        return 1
    if args.json:
        print(json.dumps(parsed, indent=2, ensure_ascii=False))
    else:
        print(f"Flash Encryption (SPI_BOOT_CRYPT_CNT={parsed['flash_crypt_cnt']}): "
              f"{'ВКЛЮЧЕНО' if parsed['flash_enc_enabled'] else 'выключено'}")
        print(f"Ключ шифрования smkv (HMAC_UP): "
              f"{', '.join(parsed['hmac_up_blocks']) if parsed['hmac_up_blocks'] else 'не записан'}")
        print(f"Свободные блоки ключей: "
              f"{', '.join(parsed['free_key_blocks']) if parsed['free_key_blocks'] else 'нет'}")
        print(f"Secure Boot: {'ВКЛЮЧЁН' if parsed['secure_boot_en'] else 'выключен'}, "
              f"DIS_DOWNLOAD_MODE: {'да' if parsed['dis_download_mode'] else 'нет'}")
    return 0


def cmd_burn_kv_key(args):
    if args.block not in VALID_BLOCKS:
        sys.stderr.write(f"Ошибка: --block должен быть одним из {', '.join(VALID_BLOCKS)}\n")
        return 1

    if not args.execute:
        cmd = build_burn_kv_command(args.port, args.block, "<временный_случайный_32Б_ключ.bin>")
        print("[DRY-RUN] Прожиг eFuse НЕ выполняется (передайте --execute для реальной записи).")
        print("Будет создан одноразовый случайный 256-битный ключ, записан в eFuse с защитой от чтения")
        print("и сразу удалён с диска. После этого прошивки object/base автоматически включат SealingKv.")
        print("Команда:")
        print("  " + _fmt_cmd(cmd))
        print("После прожига обязательно сотрите раздел smkv (esptool erase_region 0xc90000 0x80000),")
        print("так как старые незашифрованные записи при включённом SealingKv отвергаются.")
        return 0

    # Обязательная проверка eFuse перед необратимым прожигом.
    parsed, err = query_efuse_summary(args.port)
    if parsed is None:
        sys.stderr.write("Ошибка чтения eFuse перед прожигом: " + err.rstrip() + "\n")
        return 1
    if parsed["hmac_up_blocks"] and not getattr(args, "allow_multiple", False):
        sys.stderr.write(
            f"Отказ: на плате уже прожжён ключ HMAC_UP ({', '.join(parsed['hmac_up_blocks'])}). "
            "Повторный прожиг может переключить активный KEK и заблокировать smkv "
            "(передайте --allow-multiple, только если понимаете последствия).\n"
        )
        return 1
    if args.block not in parsed["free_key_blocks"]:
        sys.stderr.write(
            f"Отказ: блок {args.block} не подтверждён как свободный R/W нулевой блок USER "
            f"(свободные: {', '.join(parsed['free_key_blocks']) or 'нет'}).\n"
        )
        return 1

    fd, key_path = tempfile.mkstemp(prefix="sm_hmac_key_", suffix=".bin")
    try:
        os.chmod(key_path, 0o600)
        key = secrets.token_bytes(32)
        with os.fdopen(fd, "wb") as kf:
            fd = -1
            kf.write(key)
            kf.flush()
            os.fsync(kf.fileno())
        cmd = build_burn_kv_command(args.port, args.block, key_path)
        print("Выполняется:", _fmt_cmd(cmd))
        try:
            r = subprocess.run(cmd)
        except OSError as e:
            sys.stderr.write(f"Ошибка запуска espefuse: {e}\n")
            return 1
        if r.returncode == 0:
            print("Ключ HMAC_UP записан. Теперь обязательно сотрите прежний открытый раздел smkv:")
            print(f"  python3 -m esptool --port {shlex.quote(args.port)} erase_region 0xc90000 0x80000")
        return r.returncode
    finally:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(key_path):
            # Затираем временный файл с ключом нулями перед удалением
            try:
                with open(key_path, "r+b") as f:
                    f.write(b"\x00" * 32)
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:
                pass
            os.unlink(key_path)


def cmd_flash_enc_plan(args):
    mode = args.mode
    print(f"=== План включения аппаратного Flash Encryption ESP32-S3 (режим: {mode}) ===")
    print("Примечание: ядро framework-arduinoespressif32 (PlatformIO) поставляется с предсобранным")
    print("загрузчиком без CONFIG_SECURE_FLASH_ENC_ENABLED. Для полного шифрования кода и разделов")
    print("во внешней flash нужен загрузчик, собранный в ESP-IDF с включённым Flash Encryption:")
    print()
    print("1. Соберите загрузчик ESP-IDF 4.4 / 5.x для esp32s3 с опциями menuconfig:")
    if mode == "development":
        print("   - CONFIG_SECURE_FLASH_ENC_ENABLED=y")
        print("   - CONFIG_SECURE_FLASH_ENCRYPTION_MODE_DEVELOPMENT=y  (до 3 перепрошивок по USB)")
    else:
        print("   - CONFIG_SECURE_FLASH_ENC_ENABLED=y")
        print("   - CONFIG_SECURE_FLASH_ENCRYPTION_MODE_RELEASE=y      (однократно, USB-чтение закрыто навсегда)")
    print("   - CONFIG_PARTITION_TABLE_CUSTOM_FILENAME=partitions_sm.csv")
    print("   - При увеличении загрузчика > 32 КБ увеличьте CONFIG_PARTITION_TABLE_OFFSET (например 0xC000)")
    print("     и сдвиньте nvs/otadata/app0 в partitions_sm.csv; раздел coredump уже помечен encrypted.")
    print()
    print("2. (Рекомендуется) Запишите аппаратный ключ шифрования smkv (работает и без пересборки загрузчика):")
    print("   python3 tools/harden.py burn-kv-key PORT --block BLOCK_KEY0 --execute")
    print()
    print("3. Прошейте загрузчик ESP-IDF, таблицу разделов, boot_app0 и firmware.bin.")
    print("   При первом старте загрузчик сам сгенерирует ключ XTS-AES-256 в eFuse и зашифрует flash.")
    print("4. Проверьте статус командой `smcfg.py info PORT` (flash_enc: true, kv_enc: true).")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Аппаратная защита плат ESP32-S3 (eFuse HMAC_UP и Flash Encryption).")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="прочитать статус eFuse платы (только чтение)")
    s.add_argument("port", help="COM-порт или /dev/ttyACM*")
    s.add_argument("--json", action="store_true", help="вывести JSON")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("burn-kv-key", help="прожечь 256-битный ключ HMAC_UP для шифрования smkv")
    s.add_argument("port", help="COM-порт или /dev/ttyACM*")
    s.add_argument("--block", default="BLOCK_KEY0", choices=VALID_BLOCKS, help="блок eFuse (по умолчанию BLOCK_KEY0)")
    s.add_argument("--execute", action="store_true", help="действительно выполнить прожиг eFuse (НЕОБРАТИМО)")
    s.add_argument("--allow-multiple", action="store_true",
                   help="разрешить запись второго блока HMAC_UP, даже если один уже существует")
    s.set_defaults(fn=cmd_burn_kv_key)

    s = sub.add_parser("flash-enc-plan", help="инструкция включения полного Flash Encryption ESP32-S3")
    s.add_argument("--mode", choices=("development", "release"), default="development")
    s.set_defaults(fn=cmd_flash_enc_plan)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
