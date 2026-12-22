# AGENTS.md

Руководство для ИИ-агентов и разработчиков по работе с проектом `security-meshcore`.

## Назначение проекта

`security-meshcore` — охранная сигнализация на платах **Heltec WiFi LoRa 32 V4** (`ESP32-S3`, `SX1262`).

- **Объектовый прибор (`object`)**: контролирует до 14 шлейфов (сухие контакты на свободных GPIO Heltec V4), хранит неподтверждённые события во flash (`smkv`) и передаёт их по LoRa (библиотека MeshCore) со сквозным шифрованием (`Noise IK` + `ChaCha20-Poly1305`).
- **Базовый прибор (`base`)**: принимает зашифрованные кадры по LoRa (напрямую или через штатные ретрансляторы MeshCore), дедуплицирует по счётчику объекта и выдаёт события по USB в Центр охраны (ЦО) по протоколу **Sur-Gard (Contact ID, 38400 7E1)**.
- **Веб-конфигураторы (`configurator/`)**: два полностью независимых офлайн-приложения (Web Serial + `esptool-js`, Chrome/Edge) — отдельно для администратора (`base_configurator`) и техников (`object_configurator`).

## Структура каталога

```text
VERSION                           Текущая версия (автоинкремент патча через tools/bump_version.py)
Makefile                          docker-builder, all, archives, test, run-object, run-base, clean
docs/                             Проектная документация, протокол, стенд, приёмка
firmware/
  platformio.ini                  Окружения: native, object, base, base_selftest, kvbench
  partitions_sm.csv               Разметка flash: раздел smkv (NVS, 512 КБ) по адресу 0xc90000
  lib/proto/                      Переносимое ядро (C++17, без Arduino): протокол, крипто,
                                  сессии, очередь, Sur-Gard, ObjectCore, BaseCore, cfgproto
  lib/monocypher/                 Monocypher 4.0.2
  src/common/                     Обвязка ESP32/MeshCore: радио, NvsKv, ГСЧ, USB-строки
  src/object/                     Прошивка объектового прибора (14 GPIO, сон, OLED)
  src/base/                       Прошивка базового прибора (USB-настройка -> Sur-Gard)
  src/kvbench/                    Бенчмарк хранилища NVS (стирает flash, не боевая прошивка)
  test/                           Модульные тесты Unity (запуск в окружении native)
configurator/
  base_configurator/              Конфигуратор базы и генератор сети (SMS1/SMN1, порт 8766)
  object_configurator/            Конфигуратор объекта + pinout.svg для V4 (порт 8765)
  tests/                          JS-тесты (node --test)
tools/
  Dockerfile, docker_build_fw.sh  Воспроизводимая сборка единых образов base.bin / object.bin (0x0)
  bump_version.py                 Условный автоинкремент VERSION только при изменениях в коде
  smcfg.py                        CLI для создания сети и настройки/диагностики приборов по USB
  sc_sim.py                       Имитатор ЦО (Sur-Gard 38400 7E1, ACK 0x06 / NAK 0x15)
  harden.py                       Инспекция eFuse, ключ HMAC_UP для SealingKv, план Flash Encryption
  remote.sh                       Запуск команд PlatformIO/тестов на удалённом стендовом хосте
  tests/                          Тесты pytest + кросс-языковые векторы vectors.json
```

## Сборка и тестирование

Предпочтительный способ сборки прошивок и запуска тестов — Docker-образ `security-meshcore-builder:latest` (`tools/Dockerfile`).

```bash
make docker-builder   # собрать образ сборщика (один раз или при правке tools/Dockerfile)
make all              # проверить изменения кода -> bump VERSION -> собрать base.bin и object.bin
make archives         # собрать dist/{base,object}_configurator-v<VER>.zip (зависит от all)
make test             # прогнать все тесты: C++ native, pytest tools/tests, node --test
```

Если `make` недоступен, команды запускаются напрямую:

```bash
# C++ (Unity native) + Python (pytest с cryptography) внутри Docker-образа:
docker run --rm -v "$PWD:/workspace" -w /workspace security-meshcore-builder:latest \
  bash -lc 'cd /workspace/firmware && pio test -e native && cd /workspace && pytest tools/tests'

# JS-тесты конфигураторов на хосте:
node --test configurator/tests/*.test.mjs

# Сборка однофайловых прошивок (без -u uid:gid; права файлов выставляются через HOST_UID/HOST_GID):
docker run --rm -e HOST_UID=$(id -u) -e HOST_GID=$(id -g) \
  -v "$PWD:/workspace" -w /workspace security-meshcore-builder:latest \
  bash tools/docker_build_fw.sh /workspace
```

> В Docker не передавайте `-u uid:gid` при запуске `pio`/`docker_build_fw.sh`: кэш PlatformIO лежит в `/root/.platformio`, а смена владельца выходных артефактов делается внутри `tools/docker_build_fw.sh` через `HOST_UID`/`HOST_GID`.

## Ключевые архитектурные правила и ограничения

1. **Переносимость `firmware/lib/proto/`**: вся бизнес-логика, парсеры, криптография и конечные автоматы должны оставаться в `firmware/lib/proto/` на чистом C++17 без зависимостей от Arduino/ESP-IDF и покрываться тестами `pio test -e native`. Код под ESP32 (`firmware/src/`) — тонкая обвязка интерфейсов `ports.h`.
2. **Строгие предупреждения компилятора**: `firmware/strict_warnings.py` включает `-Wall -Wextra` для нашего кода. Не допускайте предупреждений при сборке `native`, `object`, `base`, `base_selftest`, `kvbench`.
3. **Независимость двух конфигураторов**: `configurator/base_configurator/` и `configurator/object_configurator/` поставляются как раздельные автономные архивы и содержат копии общих JS-модулей (`netcode.js`, `cfg.js`, `serial.js`, `flasher.js`, `x25519.js`, `esptool-js.bundle.js`).
   - Изменяя общий модуль (например, формат `SMN1`/`SMS1`, список мощностей, протокол USB), синхронизируйте изменения в **обоих** каталогах.
   - `object_configurator` **не должен** содержать работу с секретным ключом `SMS1-…`.
   - В обоих конфигураторах нет кнопок/ссылок скачивания `.bin`; в `object_configurator` должна сохраняться кнопка полного стирания flash и актуальная схема `pinout.svg` для Heltec V4.
4. **Аппаратные параметры Heltec WiFi LoRa 32 V4**:
   - **12 входов** (`sm::INPUT_COUNT = 12`, `LEGACY_INPUT_COUNT = 7` и `LEGACY_INPUT_COUNT_V4 = 14` для миграции `smkv`; `GPIO15/16` исключены — на Heltec V4.3 к ним подключён кварц `XTAL_32K`):
     - входы `1–2` (АЦП): `GPIO 4, 6`;
     - входы `3–12` (цифровые `INPUT_PULLUP`): `GPIO 33, 47, 48, 3, 38, 39, 40, 41, 42, 44`.
   - В веб-интерфейсе доступны только сухие контакты (`NO`/`NC`); `EOL`/`EOL2` убраны из UI и отклоняются для цифровых входов `3–12`.
   - **Мощность передатчика**: `-9…28 дБм` (макс. `28 дБм` = `631 мВт`, паспорт Heltec V4), отображается в паре `дБм (мВт)` и может меняться на лету. При стендовых проверках на высокой мощности (>14 дБм) отправляйте минимально короткие тестовые пакеты и возвращайте `14 дБм`.
   - **Буфер USB-команд**: `kCfgMaxLine = 3072` (учитывает JSON конфигурации на 14 входов).
5. **Радио и совместимость с MeshCore**:
   - Кадры передаются внутри стандартных пакетов `PAYLOAD_TYPE_GRP_DATA` (`sendFlood`).
   - При пустом регионе используется `ROUTE_TYPE_FLOOD`; при заданном `#имя` — `ROUTE_TYPE_TRANSPORT_FLOOD` с `transport_codes` по `SHA-256("#имя")[0..15]` (совместимо со штатным `RegionMap` ретрансляторов MeshCore).
   - Кросс-языковые тест-векторы `tools/tests/vectors.json` проверяют идентичность `SMN1`/`SMS1` и криптографии в C++, Python и JS — при изменении формата обновляйте все три реализации и векторы.
6. **Хранилище `smkv` и обновление без потери настроек**:
   - Однофайловые прошивки `base.bin` / `object.bin` пишутся с адреса `0x0` и не перекрывают раздел `smkv` (`0xc90000`), поэтому обновление без `erase_flash` обязано сохранять ключи, очередь и конфигурацию (поддерживайте обратную совместимость миграций `smkv`).
   - Базовый прибор после `provision-base` переходит в режим Sur-Gard и перестаёт принимать JSON по USB; сброс возможен только через `erase_flash`.

## Версионирование и Git

- **Не коммитить артефакты сборки**: `.bin`, `manifest.json` внутри `firmware/`, `dist/`, `*.zip`, `.version_stamp`, `.pio/`, `__pycache__/` исключены в `.gitignore` и не должны попадать в индекс.
- **Автоинкремент `VERSION`**: скрипт `tools/bump_version.py --if-changed` увеличивает патч-версию при `make all` **только при наличии изменений в коде** (`firmware`, `configurator/{base,object}_configurator`, `tools/docker_build_fw.sh`, `tools/Dockerfile`). Правки документации, тестов инструментов или повторные запуски `make all`/`make archives` версию не меняют.
- **Стиль коммитов**: префикс `[MESHCORE] ` и краткое описание изменений на русском языке (например, `[MESHCORE] Исправлен разбор региона в smcfg`).

## Чеклист перед завершением изменений

1. Прогнаны и зелёные все три набора тестов:
   - `pio test -e native` (C++),
   - `pytest tools/tests` (Python),
   - `node --test configurator/tests/*.test.mjs` (JS).
2. При правках `firmware/` собраны все целевые прошивки ESP32-S3 (`object`, `base`, при необходимости `base_selftest`, `kvbench`) без ошибок и предупреждений.
3. При правках UI/протокола проверена согласованность обоих конфигураторов (`base_configurator` и `object_configurator`) и `tools/smcfg.py`.
4. В `git status` нет бинарников, архивов и временных файлов.
