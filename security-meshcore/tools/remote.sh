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
     -o IdentitiesOnly=yes
     -o BatchMode=yes)
HOST=videoRed

if [ "$#" -eq 0 ]; then
  echo "usage: $0 <command…>" >&2
  exit 2
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Распаковываем во временный каталог, затем под flock подменяем содержимое
# ~/security-meshcore с сохранением firmware/.pio (обрыв передачи не портит дерево).
tar -C "$PROJECT_DIR" --exclude=.pio --exclude=configurator/firmware \
    --exclude=.pytest_cache --exclude=__pycache__ -cf - . |
  "${SSH[@]}" "$HOST" 'bash -euo pipefail -c '\''
    REMOTE_DIR="$HOME/security-meshcore"
    LOCK_FILE="$HOME/.security-meshcore.lock"
    STAGE="$(mktemp -d "$HOME/.security-meshcore-stage.XXXXXX")"
    trap "rm -rf \"$STAGE\"" EXIT
    tar -C "$STAGE" -xf -
    mkdir -p "$REMOTE_DIR"
    exec 9>"$LOCK_FILE"
    flock 9
    if [ -d "$REMOTE_DIR/firmware/.pio" ]; then
      mkdir -p "$STAGE/firmware"
      mv "$REMOTE_DIR/firmware/.pio" "$STAGE/firmware/.pio"
    fi
    rm -rf "${REMOTE_DIR}.old"
    mv "$REMOTE_DIR" "${REMOTE_DIR}.old"
    mv "$STAGE" "$REMOTE_DIR"
    rm -rf "${REMOTE_DIR}.old"
  '\'''

# Аргументы экранируются для удалённого bash через безопасный stdin-скрипт, не ломаясь на кавычках.
CMD="$(printf '%q ' "$@")"
exec "${SSH[@]}" "$HOST" "cd \"\$HOME/security-meshcore/firmware\" &&
  . \"\$HOME/pio-venv/bin/activate\" &&
  export PLATFORMIO_CORE_DIR=\"\$HOME/pio-venv/core\" &&
  $CMD"
