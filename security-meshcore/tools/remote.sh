#!/usr/bin/env bash
# Запуск команды на videoRed (сборка, тесты, прошивка).
#
#   tools/remote.sh <команда…>
#
# 1. Упаковывает каталог security-meshcore/ (без .pio) и через tar | ssh
#    переносит его в videoRed:~/security-meshcore. Удалённые файлы, которых
#    больше нет локально, удаляются; кэш сборки firmware/.pio сохраняется.
# 2. Выполняет <команда…> в ~/security-meshcore/firmware с активированным
#    ~/pio-venv и PLATFORMIO_CORE_DIR=$HOME/pio-venv/core.
# Код возврата — код команды (255 — ошибка ssh).
set -euo pipefail

SSH=(ssh -F /run/ah-secrets/ssh_config
     -o IdentityFile=/run/ah-secrets/rndbot-ssh/rndbot.pub
     -o BatchMode=yes)
HOST=videoRed
REMOTE_DIR='~/security-meshcore'

if [ "$#" -eq 0 ]; then
  echo "usage: $0 <command…>" >&2
  exit 2
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

tar -C "$PROJECT_DIR" --exclude=.pio --exclude=configurator/firmware -cf - . |
  "${SSH[@]}" "$HOST" "mkdir -p $REMOTE_DIR && cd $REMOTE_DIR &&
    find . -mindepth 1 -depth -not -path './firmware' \
      -not -path './firmware/.pio' -not -path './firmware/.pio/*' -delete &&
    tar -xf -"

# Аргументы экранируются, чтобы удалённая оболочка получила их как есть.
CMD="$(printf '%q ' "$@")"
exec "${SSH[@]}" "$HOST" "cd $REMOTE_DIR/firmware &&
  . \$HOME/pio-venv/bin/activate &&
  export PLATFORMIO_CORE_DIR=\$HOME/pio-venv/core &&
  $CMD"
