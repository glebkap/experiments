#!/usr/bin/env bash
# Вспомогательный скрипт сборки внутри Docker-контейнера (вызывается из Makefile):
# собирает object и base, склеивает однофайловые образы по 0x0 и раскладывает
# в configurator/firmware/, configurator/object_configurator/firmware/ и
# configurator/base_configurator/firmware/.
set -euo pipefail

PROJECT_DIR="${1:-/workspace}"
VER="$(tr -d '[:space:]' < "$PROJECT_DIR/VERSION")"
if [ -z "$VER" ]; then
  echo "VERSION is empty" >&2
  exit 1
fi

cd "$PROJECT_DIR/firmware"
pio run -e object -e base

CORE="${PLATFORMIO_CORE_DIR:-$HOME/.platformio}"
BOOT_APP0="$CORE/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin"
BUILD="$PROJECT_DIR/firmware/.pio/build"
OUT_MAIN="$PROJECT_DIR/configurator/firmware"
OUT_OBJ="$PROJECT_DIR/configurator/object_configurator/firmware"
OUT_BASE="$PROJECT_DIR/configurator/base_configurator/firmware"

mkdir -p "$OUT_MAIN" "$OUT_OBJ" "$OUT_BASE"

for ROLE in object base; do
  esptool --chip esp32s3 merge-bin \
    -o "$OUT_MAIN/${ROLE}.bin" \
    --flash-mode keep --flash-freq keep --flash-size keep \
    0x0 "$BUILD/$ROLE/bootloader.bin" \
    0x8000 "$BUILD/$ROLE/partitions.bin" \
    0xe000 "$BOOT_APP0" \
    0x10000 "$BUILD/$ROLE/firmware.bin" >/dev/null
done

cp "$OUT_MAIN/object.bin" "$OUT_OBJ/object.bin"
cp "$OUT_MAIN/base.bin" "$OUT_BASE/base.bin"

python3 - "$VER" "$OUT_MAIN" "$OUT_OBJ" "$OUT_BASE" <<'PY'
import hashlib, json, os, sys

ver, out_main, out_obj, out_base = sys.argv[1:5]

def entry(role, path):
    data = open(path, "rb").read()
    assert data[0] == 0xE9, f"{path}: неверный заголовок ESP32-S3"
    assert len(data) < 0xC90000, f"{path}: образ перекрывает раздел smkv (0xc90000)"
    return {
        "version": ver,
        "address": "0x0",
        "path": f"{role}.bin",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }

m_obj = entry("object", os.path.join(out_main, "object.bin"))
m_base = entry("base", os.path.join(out_main, "base.bin"))

for dst, obj in (
    (os.path.join(out_main, "manifest.json"), {"object": m_obj, "base": m_base}),
    (os.path.join(out_obj, "manifest.json"), {"object": m_obj}),
    (os.path.join(out_base, "manifest.json"), {"base": m_base}),
):
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")

print(f"Built v{ver}: object.bin ({m_obj['size']} B), base.bin ({m_base['size']} B)")
PY

if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
  chown -R "$HOST_UID:$HOST_GID" "$OUT_MAIN" "$OUT_OBJ" "$OUT_BASE" "$PROJECT_DIR/firmware/.pio" 2>/dev/null || true
fi
