#!/usr/bin/env bash
# Выпуск единого SAN-сертификата Let's Encrypt для 3 доменов DuckDNS:
#   BASE_DOMAIN, OBJECT_DOMAIN, ADMIN_DOMAIN
#
# Использование:
#   ./scripts/issue-certs.sh           # HTTP-01 через webroot (требуется открытый порт 80)
#   ./scripts/issue-certs.sh --dns     # DNS-01 через DuckDNS API (порт 80 не нужен)
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${DEPLOY_DIR}"

if [[ ! -f .env ]]; then
  echo "Ошибка: не найден ${DEPLOY_DIR}/.env (скопируйте .env.example и заполните DUCKDNS_TOKEN / LETSENCRYPT_EMAIL)." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

: "${BASE_DOMAIN:?BASE_DOMAIN не задан в .env}"
: "${OBJECT_DOMAIN:?OBJECT_DOMAIN не задан в .env}"
: "${ADMIN_DOMAIN:?ADMIN_DOMAIN не задан в .env}"
CERT_NAME="${CERT_NAME:-$BASE_DOMAIN}"

EMAIL_ARGS=(--register-unsafely-without-email)
if [[ -n "${LETSENCRYPT_EMAIL:-}" && "${LETSENCRYPT_EMAIL}" != "admin@example.com" ]]; then
  EMAIL_ARGS=(--email "${LETSENCRYPT_EMAIL}")
fi

MODE="http"
if [[ "${1:-}" == "--dns" ]]; then
  MODE="dns"
fi

echo "Выпуск сертификата Let's Encrypt (${MODE^^}) для:"
echo "  - ${BASE_DOMAIN}"
echo "  - ${OBJECT_DOMAIN}"
echo "  - ${ADMIN_DOMAIN}"

if [[ "${MODE}" == "http" ]]; then
  docker compose up -d --build backend nginx duckdns
  docker compose run --rm --entrypoint certbot certbot certonly \
    --webroot -w /var/www/certbot \
    --cert-name "${CERT_NAME}" \
    "${EMAIL_ARGS[@]}" \
    --agree-tos --no-eff-email --non-interactive \
    -d "${BASE_DOMAIN}" \
    -d "${OBJECT_DOMAIN}" \
    -d "${ADMIN_DOMAIN}"
else
  : "${DUCKDNS_TOKEN:?DUCKDNS_TOKEN не задан в .env (нужен для DNS-01)}"
  docker run --rm \
    -v security_meshcore_certbot_conf:/etc/letsencrypt \
    infinityofspace/certbot_dns_duckdns:latest certonly \
    --non-interactive \
    --agree-tos --no-eff-email \
    "${EMAIL_ARGS[@]}" \
    --preferred-challenges dns \
    --authenticator dns-duckdns \
    --dns-duckdns-token "${DUCKDNS_TOKEN}" \
    --dns-duckdns-propagation-seconds 60 \
    --cert-name "${CERT_NAME}" \
    -d "${BASE_DOMAIN}" \
    -d "${OBJECT_DOMAIN}" \
    -d "${ADMIN_DOMAIN}"
fi

echo "Перезапуск Nginx в режиме HTTPS…"
docker compose up -d --force-recreate nginx certbot
echo "Готово! Проверьте:"
echo "  https://${BASE_DOMAIN}/"
echo "  https://${OBJECT_DOMAIN}/"
echo "  https://${ADMIN_DOMAIN}/"
