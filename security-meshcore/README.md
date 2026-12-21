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
docs/                     проект, план, протокол, стенд
configurator/             веб-конфигуратор с прошивкой (Chrome/Edge, macOS/Linux/Windows, офлайн)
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

## Сборка и тесты

Нужны PlatformIO Core 6.1 и Python 3.8+ с pyserial (для инструментов ещё
cryptography и pytest). Команды из каталога `firmware/`:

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
python -m esptool --port PORT erase_flash
pio run -e base -t upload --upload-port PORT
```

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

Каталог `configurator/` — самодостаточное статическое веб-приложение (Web Serial API +
локальный `esptool-js` + собранные прошивки в `configurator/firmware/`). Работает полностью
офлайн в **Google Chrome** или **Microsoft Edge**.

### Пересборка прошивок (для разработчика)

```
cd configurator
./build_fw.sh             # собрать образы object/base и обновить firmware/manifest.json
node --test tests/*.test.mjs
```

### Как распространять

Передайте инженерам/техникам каталог `configurator/` целиком (ZIP-архивом, на флешке или
выложите на любой внутренний **HTTPS**-сервер — для Web Serial нужен либо `https://`, либо
локальный `http://127.0.0.1`).

Что входит в раздаваемый комплект `configurator/`:
- `index.html`, `styles.css`, `js/`, `vendor/` — интерфейс и `esptool-js`;
- `firmware/manifest.json`, `firmware/object/*.bin`, `firmware/base/*.bin` — готовые образы;
- `start-windows.bat` + `serve.ps1` — запуск на Windows без установки Python;
- `serve.py` — запуск на macOS / Linux / Windows (если есть Python 3).

### Запуск у пользователя

- **Windows (ничего ставить не нужно):** двойной клик по `start-windows.bat` — запустится
  локальный сервер `http://127.0.0.1:8765` и откроется браузер (нужны Chrome или Edge).
- **macOS / Linux:** выполнить `python3 serve.py` в каталоге `configurator/` и открыть
  `http://127.0.0.1:8765` в Chrome или Edge.
- **С HTTPS-сервера:** просто открыть URL страницы в Chrome/Edge; локальный запуск не нужен.

**Безопасность при распространении:**
- Техникам вместе с конфигуратором передавайте только **код сети (`SMN1-…`)** — он не секретен.
- **Секретный ключ (`SMS1-…`)** храните отдельно у администратора и используйте только при
  первичной настройке базовых приборов (каждой активной базе в одной сети задайте уникальный
  **ID базовой станции 0–255**).
- Каталог `configurator/tests/` и скрипт `build_fw.sh` при упаковке архива можно не включать.

## Этап 3 (сон и защита хранилища)

- **Сон и батарея (объектовый):** SX1262 (warm sleep) + FEM отключаются в покое; без USB-хоста и
  при погашенном экране ESP32-S3 уходит в `light sleep` с мгновенным пробуждением по входам NO/NC и
  кнопке (для EOL/EOL2 — периодический опрос раз в 250 мс).
- **Шифрование хранилища `smkv` (`SealingKv`):** XChaCha20-Poly1305 на аппаратном ключе eFuse
  `HMAC_UP` (автоматически активируется на платах с прожжённым блоком ключа, см. `tools/harden.py`
  и [docs/stage3.md](docs/stage3.md)); на отладочных платах без eFuse сохраняется открытый режим.
- **Полное шифрование flash:** `info` сообщает `flash_enc`/`kv_enc`; план сборки загрузчика ESP-IDF —
  `python3 tools/harden.py flash-enc-plan`.
