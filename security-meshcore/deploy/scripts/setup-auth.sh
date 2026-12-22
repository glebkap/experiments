#!/usr/bin/env bash
# Создаёт или обновляет отдельные файлы Basic Auth (bcrypt) для каждого домена:
#   deploy/auth/base.htpasswd
#   deploy/auth/object.htpasswd
#   deploy/auth/admin.htpasswd
#
# Использование:
#   ./scripts/setup-auth.sh                      # интерактивно для всех 3 сервисов
#   ./scripts/setup-auth.sh base myuser          # добавить/обновить пользователя для base
#   ./scripts/setup-auth.sh object tech1 --reset # перезаписать файл object.htpasswd с нуля
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
AUTH_DIR="${DEPLOY_DIR}/auth"
mkdir -p "${AUTH_DIR}"

htpasswd_write() {
  local role="$1"
  local user="$2"
  local reset="${3:-0}"
  local target="${AUTH_DIR}/${role}.htpasswd"

  local pass1 pass2
  read -r -s -p "Пароль для [${role}] (${user}): " pass1; echo
  read -r -s -p "Повторите пароль: " pass2; echo
  if [[ -z "${pass1}" ]]; then
    echo "Ошибка: пароль не может быть пустым." >&2
    exit 1
  fi
  if [[ "${pass1}" != "${pass2}" ]]; then
    echo "Ошибка: пароли не совпадают." >&2
    exit 1
  fi

  local flags="-iB"
  if [[ "${reset}" == "1" || ! -f "${target}" ]]; then
    flags="-ciB"
  fi

  if command -v htpasswd >/dev/null 2>&1; then
    printf '%s' "${pass1}" | htpasswd ${flags} "${target}" "${user}"
  else
    # Используем Docker-контейнер httpd, если htpasswd не установлен на хосте
    local tmpfile
    tmpfile="$(mktemp)"
    if [[ -f "${target}" && "${reset}" != "1" ]]; then
      cp "${target}" "${tmpfile}"
      flags="-iB"
    else
      flags="-ciB"
    fi
    printf '%s' "${pass1}" | docker run --rm -i \
      -v "${tmpfile}:/tmp/out.htpasswd" \
      httpd:2.4-alpine htpasswd ${flags} /tmp/out.htpasswd "${user}"
    mv "${tmpfile}" "${target}"
  fi
  chmod 644 "${target}"
  echo "OK: ${target} обновлён (пользователь: ${user})."
}

if [[ $# -ge 2 ]]; then
  ROLE="$1"
  USER="$2"
  RESET="0"
  if [[ "${3:-}" == "--reset" ]]; then
    RESET="1"
  fi
  case "${ROLE}" in
    base|object|admin) ;;
    *) echo "Допустимые роли: base, object, admin" >&2; exit 1 ;;
  esac
  htpasswd_write "${ROLE}" "${USER}" "${RESET}"
  exit 0
fi

echo "Настройка отдельных логинов/паролей Basic Auth для 3 доменов:"
for role in base object admin; do
  default_user="${role}"
  read -r -p "Логин для [${role}] [${default_user}]: " user
  user="${user:-${default_user}}"
  htpasswd_write "${role}" "${user}" 1
done

echo "Готово. Если Nginx уже запущен, перезагрузите его: docker compose exec nginx nginx -s reload"
