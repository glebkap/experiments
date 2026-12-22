# Развёртывание веб-конфигураторов и админки в Docker (`security-meshcore/deploy`)

Полностью контейнеризованный стек на одном сервере за **Nginx + HTTPS (Let's Encrypt + DuckDNS)**:

- `https://base.meshguard.duckdns.org` — базовый конфигуратор (отдельный логин/пароль Basic Auth)
- `https://object.meshguard.duckdns.org` — объектовый конфигуратор (отдельный логин/пароль Basic Auth)
- `https://admin.meshguard.duckdns.org` — админка учёта и лимитов прошивок (отдельный логин/пароль Basic Auth)

Все изменения для серверного режима (админка, оверлей `flasher.js`, конфиги Nginx, Docker Compose) живут **исключительно в `deploy/`** — исходные офлайн-конфигураторы в `configurator/` не модифицируются.

---

## Архитектура защиты и учёта

1. **Исключение простого скачивания прошивки:**
   - В контейнере `nginx` файлов `.bin` и `manifest.json` нет вообще (удаляются на этапе сборки образа, а пути `/firmware/*` и `*.bin` возвращают `404`).
   - Блок «Прошить свой файл `.bin` (вручную)» скрыт и отключён оверлеем `deploy/overlay/flasher.js`.
   - Контейнер `backend` доступен только во внутренней сети Docker и монтирует `../configurator/firmware` в режиме `ro`.
   - При нажатии «Прошить» браузер сначала подключается к реальной плате **ESP32-S3** по Web Serial, считывает аппаратный `chip_id` (заводской MAC в eFuse, не стирается `erase_flash`) и отправляет `POST /api/flash/start` с заголовком `X-SM-Client`.
   - Сервер проверяет лимит и выдаёт одноразовый тикет (TTL 45 с) + одноразовый ключ/nonce **AES-256-GCM**.
   - На `POST /api/flash/payload` сервер **сжигает тикет до отправки**, шифрует прошивку с привязкой `AAD = role:ticket` и отдаёт с `Cache-Control: no-store`.
   - Браузер расшифровывает образ через WebCrypto только в RAM, сразу записывает во flash платы и затирает буфер нулями.
   - Повторный запрос по тому же тикету возвращает `410 Gone`; прямой GET-запрос из браузера/curl невозможен.

2. **Учёт по `chip_id` и раздельные лимиты:**
   - Лимиты для `base` и `object` независимы.
   - Новая плата (`chip_id` не встречался для этой роли) проверяет `used < limit`; если лимит исчерпан — отказ `HTTP 429`.
   - Повторная перепрошивка **уже зарегистрированной** платы (`chip_id` уже в базе для этой роли) разрешена без списания лимита (в журнале и счётчике `flash_count` фиксируется перепрошивка).
   - В админке можно менять лимиты, просматривать реестр плат и журнал, удалять отдельную плату (освобождая 1 слот) или сбрасывать счётчик.

3. **Переживает перезагрузку сервера и пересборку контейнеров:**
   - БД SQLite (`WAL`, `synchronous=FULL`) хранится в именованном Docker volume `security_meshcore_flash_data` (`/data/flash_state.sqlite3`).
   - Сертификаты Let's Encrypt хранятся в именованном Docker volume `security_meshcore_certbot_conf`.
   - Все сервисы имеют `restart: unless-stopped`.

---

## Быстрый запуск на сервере

### 1. DuckDNS
1. Зайдите на [duckdns.org](https://www.duckdns.org/) и создайте **один** субдомен: `meshguard` (`meshguard.duckdns.org`).
2. DuckDNS автоматически направляет все поддомены (`base.meshguard.duckdns.org`, `object.meshguard.duckdns.org`, `admin.meshguard.duckdns.org`) на тот же IP.
3. Скопируйте свой `token` с главной страницы DuckDNS.

### 2. Сборка прошивок (из корня `security-meshcore/`)
```bash
make all
```
В `configurator/firmware/` появятся `base.bin`, `object.bin` и `manifest.json`.

### 3. Конфигурация и пароли Basic Auth
```bash
cd deploy
cp .env.example .env
# Впишите DUCKDNS_TOKEN, LETSENCRYPT_EMAIL и при необходимости свои домены/лимиты
nano .env

# Создайте отдельные логины/пароли для base, object и admin (bcrypt):
chmod +x scripts/setup-auth.sh scripts/issue-certs.sh
./scripts/setup-auth.sh
```
Для добавления/смены отдельного пользователя позже:
```bash
./scripts/setup-auth.sh object tech2
docker compose exec nginx nginx -s reload
```

### 4. Получение HTTPS-сертификата Let's Encrypt и запуск

**Вариант А — HTTP-01 (если порты `80` и `443` открыты снаружи, самый простой):**
```bash
./scripts/issue-certs.sh
```
Скрипт поднимет `backend`, `duckdns` и `nginx` в bootstrap-режиме (порт 80 отдаёт `/.well-known/acme-challenge/`), выпустит единый SAN-сертификат на все 3 домена и перезапустит `nginx` уже на HTTPS. Продление сертификата работает автоматически в контейнере `certbot` каждые 12 часов.

**Вариант Б — DNS-01 через DuckDNS API (если порт `80` закрыт провайдером):**
```bash
./scripts/issue-certs.sh --dns
```
Использует `DUCKDNS_TOKEN` для TXT-записи `_acme-challenge`, порт 80 не требуется. (Для автопродления в режиме DNS-01 запускайте `./scripts/issue-certs.sh --dns` по cron раз в месяц.)

### 5. Проверка
- `https://base.meshguard.duckdns.org/` — запросит пароль из `auth/base.htpasswd`, покажет остаток лимита `base`, ручной `.bin` скрыт.
- `https://object.meshguard.duckdns.org/` — запросит пароль из `auth/object.htpasswd`, покажет остаток лимита `object`, ручной `.bin` скрыт.
- `https://admin.meshguard.duckdns.org/` — запросит пароль из `auth/admin.htpasswd`, покажет счётчики, лимиты, реестр `chip_id` и журнал событий.
- Проверка закрытия прямых ссылок: `https://base.meshguard.duckdns.org/firmware/base.bin` → `404`.

---

## Обновление прошивок и резервное копирование

- **Выкатить новую версию прошивки (счётчики и реестр `chip_id` сохраняются):**
  ```bash
  # из корня security-meshcore/
  make all
  # backend подхватит новые base.bin / object.bin и manifest.json из bind-mount без перезапуска!
  ```
- **Обновить веб-конфигураторы или админку:**
  ```bash
  cd deploy
  docker compose up -d --build nginx
  ```
- **Бэкап БД счётчиков (`flash_data`):**
  ```bash
  docker compose exec -T backend python3 -c \
    "import sqlite3, sys; src=sqlite3.connect('/data/flash_state.sqlite3'); dst=sqlite3.connect('/tmp/bak.db'); src.backup(dst); dst.close(); src.close()" \
    && docker compose cp backend:/tmp/bak.db ./flash_state-backup-$(date +%F).sqlite3
  ```
