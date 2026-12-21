#!/usr/bin/env bash
# Собирает прошивки object и base на videoRed и выкладывает сегменты flash + manifest.json
# в configurator/firmware/ для офлайн-прошивки из браузера (esptool-js).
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

# 2. Копирование bootloader.bin, partitions.bin, boot_app0.bin и firmware.bin во временный каталог
STAGE_DIR="$(mktemp -d "${SCRIPT_DIR}/.firmware-stage.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT
mkdir -p "$STAGE_DIR/object" "$STAGE_DIR/base"

"${SSH[@]}" "$HOST" '
set -e
CORE=$HOME/pio-venv/core
BOOT_APP0="$CORE/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin"
BUILD=$HOME/security-meshcore/firmware/.pio/build
TMP=$(mktemp -d)
trap "rm -rf $TMP" EXIT
for ROLE in object base; do
  mkdir -p "$TMP/$ROLE"
  cp "$BUILD/$ROLE/bootloader.bin" "$TMP/$ROLE/bootloader.bin"
  cp "$BUILD/$ROLE/partitions.bin" "$TMP/$ROLE/partitions.bin"
  cp "$BOOT_APP0" "$TMP/$ROLE/boot_app0.bin"
  cp "$BUILD/$ROLE/firmware.bin" "$TMP/$ROLE/firmware.bin"
  "$HOME/pio-venv/bin/esptool.py" --chip esp32s3 merge_bin \
    -o "$TMP/$ROLE/${ROLE}-merged.bin" \
    --flash_mode keep --flash_freq keep --flash_size keep \
    0x0 "$TMP/$ROLE/bootloader.bin" \
    0x8000 "$TMP/$ROLE/partitions.bin" \
    0xe000 "$TMP/$ROLE/boot_app0.bin" \
    0x10000 "$TMP/$ROLE/firmware.bin" >/dev/null
done
tar -C "$TMP" -cf - object base
' | tar -C "$STAGE_DIR" --no-same-owner -xf -

# 3. Генерация manifest.json с точными адресами flash ESP32-S3 и SHA-256
python3 - "$PROJECT_DIR" "$STAGE_DIR" <<'PY'
import hashlib, json, os, re, sys

project_dir, out_dir = sys.argv[1], sys.argv[2]

def read_ver(rel_path):
    with open(os.path.join(project_dir, rel_path), encoding="utf-8") as f:
        m = re.search(r'kVer\[\]\s*=\s*"([^"]+)"', f.read())
    return m.group(1) if m else "0.0.0"

segments = [
    ("0x0", "bootloader.bin"),
    ("0x8000", "partitions.bin"),
    ("0xe000", "boot_app0.bin"),
    ("0x10000", "firmware.bin"),
]

manifest = {}
for role, src in (("object", "firmware/src/object/main.cpp"), ("base", "firmware/src/base/main.cpp")):
    files = []
    for addr, name in segments:
        rel = f"{role}/{name}"
        full = os.path.join(out_dir, rel)
        with open(full, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        files.append({"address": addr, "path": rel, "size": os.path.getsize(full), "sha256": digest})
    merged_rel = f"{role}/{role}-merged.bin"
    merged_full = os.path.join(out_dir, merged_rel)
    with open(merged_full, "rb") as f:
        merged_digest = hashlib.sha256(f.read()).hexdigest()
    manifest[role] = {
        "version": read_ver(src),
        "files": files,
        "merged": {
            "address": "0x0",
            "path": merged_rel,
            "size": os.path.getsize(merged_full),
            "sha256": merged_digest,
        },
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
