#!/bin/sh
set -eu

: "${BASE_DOMAIN:?BASE_DOMAIN is required}"
: "${OBJECT_DOMAIN:?OBJECT_DOMAIN is required}"
: "${ADMIN_DOMAIN:?ADMIN_DOMAIN is required}"
CERT_NAME="${CERT_NAME:-$BASE_DOMAIN}"
export BASE_DOMAIN OBJECT_DOMAIN ADMIN_DOMAIN CERT_NAME

CERT_FULLCHAIN="/etc/letsencrypt/live/${CERT_NAME}/fullchain.pem"
CERT_PRIVKEY="/etc/letsencrypt/live/${CERT_NAME}/privkey.pem"
VARS='${BASE_DOMAIN} ${OBJECT_DOMAIN} ${ADMIN_DOMAIN} ${CERT_NAME}'

render_config() {
  if [ -s "$CERT_FULLCHAIN" ] && [ -s "$CERT_PRIVKEY" ]; then
    for role in base object admin; do
      if [ ! -s "/etc/nginx/auth/${role}.htpasswd" ]; then
        echo "[nginx] ERROR: missing /etc/nginx/auth/${role}.htpasswd — run ./scripts/setup-auth.sh" >&2
        exit 1
      fi
    done
    echo "[nginx] TLS cert found for ${CERT_NAME}; enabling HTTPS config."
    envsubst "$VARS" < /etc/nginx/sm-templates/https.conf.template > /etc/nginx/conf.d/default.conf
  else
    echo "[nginx] TLS cert not found at ${CERT_FULLCHAIN}; starting HTTP-01 bootstrap mode."
    envsubst "$VARS" < /etc/nginx/sm-templates/http-bootstrap.conf.template > /etc/nginx/conf.d/default.conf
  fi
}

render_config
nginx -t

# Фоновый цикл перечитывает конфиг и перезагружает Nginx раз в 6 часов (подхватывает автопродление certbot).
(
  while :; do
    sleep 21600
    render_config && nginx -t && nginx -s reload || true
  done
) &

exec nginx -g "daemon off;"
