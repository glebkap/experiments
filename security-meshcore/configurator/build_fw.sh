#!/usr/bin/env bash
# Собирает прошивки object и base на videoRed и выкладывает по одному объединённому
# файлу (object.bin, base.bin для адреса 0x0) + manifest.json в configurator/firmware/.
# Запись по адресу 0x0 без erase_flash обновляет загрузчик, таблицу разделов, boot_app0
# и приложение, не затрагивая раздел настроек/ключей/очереди smkv (0xc90000).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$SCRIPT_DIR/firmware"

SSH=(ssh -F /run/ah-secrets/ssh_config
     -o IdentityFile=/run/ah-secrets/rndbot-ssh/rndbot.pub
     -o IdentitiesOnly=yes
     -o BatchMode=yes)
HOST=videoRed

# 1. Сборка обеих прошивок на videoRed
"$PROJECT_DIR/tools/remote.sh" pio run -e object -e base

# 2. Сборка единых образов object.bin и base.bin через esptool merge_bin (адрес 0x0)
STAGE_DIR="$(mktemp -d "${SCRIPT_DIR}/.firmware-stage.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

"${SSH[@]}" "$HOST" '
set -e
CORE=$HOME/pio-venv/core
BOOT_APP0="$CORE/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin"
BUILD=$HOME/security-meshcore/firmware/.pio/build
TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT
for ROLE in object base; do
  "$HOME/pio-venv/bin/esptool.py" --chip esp32s3 merge_bin \
    -o "$TMP/${ROLE}.bin" \
    --flash_mode keep --flash_freq keep --flash_size keep \
    0x0 "$BUILD/$ROLE/bootloader.bin" \
    0x8000 "$BUILD/$ROLE/partitions.bin" \
    0xe000 "$BOOT_APP0" \
    0x10000 "$BUILD/$ROLE/firmware.bin" >/dev/null
done
tar -C "$TMP" -cf - object.bin base.bin
' | tar -C "$STAGE_DIR" --no-same-owner -xf -

# 3. Генерация manifest.json (один файл на роль, адрес 0x0, размер и SHA-256)
python3 - "$PROJECT_DIR" "$STAGE_DIR" <<'PY'
import hashlib, json, os, re, sys

project_dir, out_dir = sys.argv[1], sys.argv[2]

def read_ver(rel_path):
    with open(os.path.join(project_dir, rel_path), encoding="utf-8") as f:
        m = re.search(r'kVer\[\]\s*=\s*"([^"]+)"', f.read())
    return m.group(1) if m else "0.0.0"

manifest = {}
for role, src in (("object", "firmware/src/object/main.cpp"), ("base", "firmware/src/base/main.cpp")):
    rel = f"{role}.bin"
    full = os.path.join(out_dir, rel)
    data = open(full, "rb").read()
    assert data[0] == 0xE9, f"{rel}: неверный заголовок загрузчика ESP32-S3"
    assert len(data) < 0xC90000, f"{rel}: образ перекрывает раздел smkv (0xc90000)"
    manifest[role] = {
        "version": read_ver(src),
        "address": "0x0",
        "path": rel,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }

with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY

rm -rf "${OUT_DIR}.old"
if [ -d "$OUT_DIR" ]; then
  mv "$OUT_DIR" "${OUT_DIR}.old"
fi
mv "$STAGE_DIR" "$OUT_DIR"
rm -rf "${OUT_DIR}.old"
echo "manifest.json записан: $OUT_DIR/manifest.json"
