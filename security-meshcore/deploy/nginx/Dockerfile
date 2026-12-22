FROM nginx:1.27-alpine

RUN apk add --no-cache gettext

# Копируем исходные статические конфигураторы без их изменения в репозитории
COPY configurator/base_configurator /srv/www/base
COPY configurator/object_configurator /srv/www/object
COPY deploy/admin /srv/www/admin

# Удаляем локальные скрипты и любые бинарники прошивок из статики Nginx:
# прошивки никогда не отдаются напрямую — только через backend по одноразовому тикету.
RUN rm -rf \
      /srv/www/base/firmware \
      /srv/www/object/firmware \
      /srv/www/base/serve.py /srv/www/base/serve.ps1 /srv/www/base/start.bat \
      /srv/www/object/serve.py /srv/www/object/serve.ps1 /srv/www/object/start.bat

# Подменяем js/flasher.js на серверную версию (учёт chip_id, лимиты, AES-256-GCM, скрытие своего .bin)
COPY deploy/overlay/flasher.js /srv/www/base/js/flasher.js
COPY deploy/overlay/flasher.js /srv/www/object/js/flasher.js

COPY deploy/nginx/templates /etc/nginx/sm-templates
COPY deploy/nginx/entrypoint.sh /usr/local/bin/sm-nginx-entrypoint.sh
RUN chmod +x /usr/local/bin/sm-nginx-entrypoint.sh

EXPOSE 80 443
ENTRYPOINT ["/usr/local/bin/sm-nginx-entrypoint.sh"]
