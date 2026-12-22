# security-meshcore

Охранная сигнализация на платах Heltec WiFi LoRa 32 V4 (ESP32-S3, SX1262).
Объектовые приборы следят за шлейфами (сухие контакты) и передают события по
радиосети LoRa на библиотеке MeshCore базовому прибору. Базовый подключён к
компьютеру пульта по USB и выдаёт события в ЦО как приёмник Sur-Gard (Contact ID).
Связь между приборами защищена своим слоем (Noise IK, ChaCha20-Poly1305), события
хранятся во flash до подтверждения.

Документы:

- [Проект](docs/2026-12-15-design.md)
- [План этапа 1](docs/2026-12-15-plan-stage1.md)
- [Протокол: кадры, строки Sur-Gard, USB-настройка](docs/protocol.md)
- [Стенд: подключение, порядок проверки, результаты](docs/stand.md)
- [Приёмка «этап 1 — стенд»](docs/acceptance-stage1.md)
- [Лист проверки с настоящим ЦО](docs/sc-check.md)
- [Этап 3: сон/батарея, шифрование NVS и flash, ретрансляторы](docs/stage3.md)

## Состав каталога

```
VERSION                   текущая версия прошивок (автоинкремент патча при make all, если менялся код)
Makefile                  docker-builder, all, archives, run-object, run-base, test, clean
docs/                     проект, план, протокол, стенд
configurator/             два независимых веб-конфигуратора:
  base_configurator/      создание сети и обслуживание базовых станций (Chrome/Edge, офлайн)
  object_configurator/    прошивка и настройка объектовых приборов + схема распиновки
  tests/                  JS-тесты конфигураторов (node --test)
tools/Dockerfile          Docker-образ для сборки прошивок ESP32-S3 и тестов
tools/docker_build_fw.sh  скрипт сборки однофайловых прошивок внутри Docker
tools/smcfg.py            создание сети, настройка приборов по USB
tools/harden.py           инспекция eFuse, прожиг ключа шифрования smkv (HMAC_UP) и план Flash Encryption
tools/sc_sim.py           имитатор ЦО: приём строк Sur-Gard, ответы 0x06/0x15
tools/remote.sh           запуск команды на хосте стенда (см. ниже)
tools/tests/              pytest для инструментов
firmware/platformio.ini   окружения native, object, base, base_selftest, kvbench
firmware/partitions_sm.csv таблица разделов: smkv (NVS, 512 КБ) вместо spiffs
firmware/lib/proto/       логика без Arduino: кадры, сеансы, события, Sur-Gard,
                          объектовый и базовый приборы, USB-протокол (тесты на ПК)
firmware/lib/monocypher/  Monocypher 4.0.2
firmware/src/common/      радио MeshCore, хранилище NVS, ГСЧ, строки USB
firmware/src/object/      прошивка объектового прибора
firmware/src/base/        прошивка базового прибора
firmware/src/kvbench/     измеритель хранилища на плате (не прибор)
firmware/test/            модульные тесты (Unity), по набору на модуль
```

## Сборка и тесты (Docker + Makefile)

Прошивки в репозиторий не коммитятся (исключены в `.gitignore`) и собираются внутри Docker:

```
make docker-builder   # собрать Docker-образ (tools/Dockerfile)
make all              # увеличить патч-версию в VERSION (только при изменениях в коде) и собрать object.bin/base.bin в configurator/firmware/ и подкаталоги конфигураторов
make archives         # собрать zip-архивы обоих конфигураторов с прошивками в dist/ (зависит от make all)
make test             # прогнать все тесты (native C++, pytest, node --test)
make run-object       # запустить объектовый конфигуратор (uv run python ...)
make run-base         # запустить базовый конфигуратор (uv run python ...)
```

Либо напрямую в каталоге `firmware/` при локальном PlatformIO Core 6.1:

```
pio test -e native                    # модульные тесты на ПК
pio run -e object -e base -e base_selftest
python -m pytest ../tools/tests -q    # тесты инструментов
```

`base_selftest` — базовый прибор с самопроверкой: через 10 с после запуска и
далее раз в 10 с он сам ставит в очередь событие объекта 123 (E130, раздел 1,
зона 1, 2, 3 …), чтобы проверить выдачу в ЦО без второй платы.

Хранилище приборов — NVS ESP-IDF в своём разделе `smkv` (`partitions_sm.csv`,
`src/common/nvs_kv.*`); очередь базового — кольцо из 1000 ячеек без удаления
ключей. `kvbench` — отдельная прошивка, которая меряет хранилище на плате при
полной таблице и очереди и печатает результаты строками JSON; она стирает
хранилище, после неё прибор прошивают и настраивают заново. Запуск и
результаты — в [docs/stand.md](docs/stand.md), раздел «Хранилище»:

```
pio run -e kvbench -t upload --upload-port /dev/ttyACM0
```

## Прошивка и настройка

Плата видна как `/dev/ttyACM0` (Windows — COM-порт). Кнопку держать не нужно.

```
pio run -e base -t upload --upload-port /dev/ttyACM0      # или -e object, -e base_selftest
```

Сеть создаётся один раз. `newnet` печатает секретный ключ сети `SMS1-…` (нужен
только для настройки базового, хранить в тайне) и код сети `SMN1-…` (для
объектовых приборов, не секретен). Команды из каталога `tools/`:

```
python smcfg.py newnet --freq-khz 868950 --bw 125 --sf 9 --cr 5 --tx 14
python smcfg.py info PORT                                   # вид прошивки, настроен ли
python smcfg.py provision-base PORT --secret SMS1-… --net SMN1-… --rr 1 --line 1
python smcfg.py set-object PORT --net SMN1-… --object 123 [--config файл.json]
python smcfg.py set-object PORT --net SMN1-… --object 123 --arm-input 3 --arm-level high   # вход 3 — ключ взятия/снятия (high: на охране при высоком уровне; low — при низком)
python smcfg.py set-object PORT --net SMN1-… --object 456 --drop-queue  # смена номера/сети с недоставленными событиями
python smcfg.py get PORT
python smcfg.py state PORT --watch
python smcfg.py erase PORT                                  # только объектовый
python sc_sim.py PORT --duration 70 --json                  # имитатор ЦО
```

Базовый прибор после `provision-base` перезапускается и отдаёт USB-порт ЦО:
дальше в порту только строки Sur-Gard (38400, 7E1), JSON-команды он больше не
принимает. Вернуть базовый в состояние «не настроен» можно только полным
стиранием flash и новой прошивкой (очередь событий и таблица приборов при этом
теряются):

```
# обновление прошивки базовой без сброса ключей, настроек и очереди (smkv на 0xc90000 не затрагивается):
python -m esptool --chip esp32s3 --port PORT write_flash 0x0 configurator/firmware/base.bin

# полный сброс базовой для повторной настройки:
python -m esptool --chip esp32s3 --port PORT erase_flash
python -m esptool --chip esp32s3 --port PORT write_flash 0x0 configurator/firmware/base.bin

# или сборка из исходников:
pio run -e base -t upload --upload-port PORT
```

Прошивка всегда собирается единым файлом для адреса `0x0` (включая загрузчик, таблицу
разделов и `boot_app0`; раздел настроек `smkv` на `0xc90000` при записи без `erase_flash`
сохраняется):
- базовая станция (`base_id` по умолчанию `1`): `configurator/firmware/base.bin`;
- объектовый прибор: `configurator/firmware/object.bin`.

Настраивается базовый только на чистой плате: если во flash осталась очередь от
прежней настройки, `provision-base` отвечает `not_empty` и ничего не пишет —
сначала стирание, как выше.

Объектовый прибор стирается командой `smcfg.py erase`.

## Стенд этого репозитория

Компилятора и платы рядом с репозиторием нет: сборка, тесты и прошивка идут на
хосте стенда через `tools/remote.sh <команда…>`. Скрипт копирует каталог
`security-meshcore/` на хост и выполняет команду в его `firmware/` с
окружением PlatformIO, например:

```
tools/remote.sh pio test -e native
tools/remote.sh pio run -e base_selftest -t upload --upload-port /dev/ttyACM0
tools/remote.sh python ../tools/sc_sim.py /dev/ttyACM0 --duration 70 --json
```

Подробности стенда и результаты проверок — в [docs/stand.md](docs/stand.md).

## Веб-конфигуратор и распространение (macOS / Linux / Windows)

В каталоге `configurator/` находятся два **полностью независимых** статических веб-приложения
(Web Serial API + локальный `esptool-js`, офлайн, **Google Chrome** / **Microsoft Edge**):

- **`configurator/object_configurator/`** — для техников: прошивка и полная очистка flash объектовых приборов, настройка входов, мощности передатчика (дБм / мВт), режима охраны и интерактивная схема распиновки Heltec V4 (`pinout.svg`). Секретных ключей сети здесь нет.
- **`configurator/base_configurator/`** — для администратора: создание радиосети (`SMS1-…`/`SMN1-…`, включая опциональный регион/scope MeshCore `#имя`) и обслуживание базовых станций (прошивка, запись ключей, ID базовой 0–255, Sur-Gard RR/L, мощность передатчика дБм / мВт).

### Сборка прошивок и архивов для передачи

```
make docker-builder   # один раз: собрать Docker-образ
make all              # увеличить патч в VERSION, собрать object.bin + base.bin
make archives         # собрать dist/base_configurator-v<VER>.zip и dist/object_configurator-v<VER>.zip
```

### Запуск у пользователя

- **Windows (ничего ставить не нужно):** распаковать нужный архив и запустить `start.bat`:
  - `object_configurator/start.bat` → `http://127.0.0.1:8765/`;
  - `base_configurator/start.bat` → `http://127.0.0.1:8766/`.
- **macOS / Linux:** `make run-object` / `make run-base` (через `uv`) или `python3 serve.py` внутри соответствующего каталога.
- **С HTTPS-сервера:** выложить содержимое `object_configurator/` или `base_configurator/` и открыть в Chrome/Edge.

**Безопасность при распространении:**
- Техникам передавайте только `object_configurator-v<VER>.zip` и **код сети (`SMN1-…`)** — он не секретен.
- **Секретный ключ (`SMS1-…`)** и `base_configurator-v<VER>.zip` храните у администратора (каждой активной базе в одной сети задайте уникальный **ID базовой станции 0–255**).

## Этап 3 (сон и защита хранилища)

- **Сон и батарея (объектовый):** SX1262 (warm sleep) + FEM отключаются в покое; без USB-хоста и
  при погашенном экране ESP32-S3 уходит в `light sleep` с мгновенным пробуждением по входам NO/NC и
  кнопке (для EOL/EOL2 — периодический опрос раз в 250 мс).
- **Шифрование хранилища `smkv` (`SealingKv`):** XChaCha20-Poly1305 на аппаратном ключе eFuse
  `HMAC_UP` (автоматически активируется на платах с прожжённым блоком ключа, см. `tools/harden.py`
  и [docs/stage3.md](docs/stage3.md)); на отладочных платах без eFuse сохраняется открытый режим.
- **Полное шифрование flash:** `info` сообщает `flash_enc`/`kv_enc`; план сборки загрузчика ESP-IDF —
  `python3 tools/harden.py flash-enc-plan`.
