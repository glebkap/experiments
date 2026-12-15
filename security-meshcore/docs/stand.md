# Стенд

## Хост videoRed

- Сборка, тесты и прошивка — через `tools/remote.sh <команда…>` (копирует
  `security-meshcore/` в `~/security-meshcore` и выполняет команду в
  `~/security-meshcore/firmware` с `~/pio-venv`).
- `~/pio-venv`: Python 3.8.10, PlatformIO Core 6.1.19, esptool 4.14.0,
  pyserial 3.5, cryptography 47.0.0, pytest 8.3.5. В системном Python нет
  `ensurepip`, поэтому окружение создано `python3 -m venv --without-pip`, а pip
  поставлен `get-pip.py` для Python 3.8.
- Прошивка в платформе espressif32@6.11.0 выполняется её собственным
  esptool.py v4.5.1.

## Плата

- Heltec WiFi LoRa 32 V4 на `/dev/ttyACM0` (USB-Serial/JTAG, 303a:1001).
- esptool: ESP32-S3 (revision v0.2), WiFi, BLE, кварц 40 МГц,
  MAC f8:5b:1b:a3:c0:a0.
- Ревизия платы — V4.3 с усилителем KCT8103L: объектовая прошивка вызывает
  `board.begin()`, и `getManufacturerName()` MeshCore возвращает
  `Heltec V4.3 OLED`.
- Экран SSD1306 128×64 на I2C 0x3C (SDA 17, SCL 18), сброс — GPIO21.
  Питание экрана (Vext, GPIO36) на этой плате включается НИЗКИМ уровнем,
  вопреки `PIN_VEXT_EN_ACTIVE=HIGH` из флагов MeshCore: при высоком уровне
  SDA/SCL лежат в нуле и экран не отвечает. Перед первой командой экран надо
  вывести из сброса (импульс на GPIO21).
- Загрузчик: кнопку держать не нужно. `pio run -e object -t upload
  --upload-port /dev/ttyACM0` сам переводит плату в загрузчик через
  USB-Serial/JTAG и после записи перезапускает её (RTS); порт остаётся
  `/dev/ttyACM0`.

## USB-порт: сброс по DTR/RTS

Порт USB-Serial/JTAG ESP32-S3 перезапускает чип, когда линии переходят в
состояние RTS=1, DTR=0. pyserial с `dtr=False`/`rts=False`, заданными до
открытия, сначала снимает DTR — и каждое открытие порта перезапускало плату
(в порт приходил текст загрузчика `ESP-ROM:…`). `tools/smcfg.py` держит обе
линии поднятыми (`dtr=True`, `rts=True`, как их ставит драйвер при открытии);
при закрытии драйвер снимает их одновременно — сброса нет. Проверено: десятки
открытий подряд без перезапуска, `millis` прибора растёт непрерывно. Свои
скрипты к порту открывать так же.

Перезапуск по команде — `python -m esptool --port /dev/ttyACM0 --after
hard_reset chip_id` (через `tools/remote.sh`).

Первый запуск после записи прошивки на чистую flash форматирует LittleFS:
первый ответ по USB приходит на несколько секунд позже.

## Проверка объектовой прошивки

Строки стенда (код сети и секрет) — в `~/security-meshcore-stand.txt` на
videoRed (права 600), не в репозитории. Код сети `SMN1-…` не секретен,
секрет `SMS1-…` никуда не печатать. Команды — через `tools/remote.sh`, из
каталога `../tools`:

```
python smcfg.py info /dev/ttyACM0          # {"fw":"object","provisioned":false}
NET=$(grep -o "SMN1-[A-Z0-9]*" ~/security-meshcore-stand.txt | head -1)
python smcfg.py set-object /dev/ttyACM0 --net "$NET" --object 123   # dev_pub
python smcfg.py get /dev/ttyACM0           # те же net и cfg (= default_cfg(123))
python smcfg.py state /dev/ttyACM0 --watch # входы, мВ, батарея, link
python -m esptool --port /dev/ttyACM0 --after hard_reset chip_id
python smcfg.py state /dev/ttyACM0         # queued вырос на 1 (событие запуска)
python smcfg.py set-object /dev/ttyACM0 --net "$NET" --object 0     # bad_cfg:object, код 1
python smcfg.py erase /dev/ttyACM0         # затем info: provisioned false, без dev_pub
```

После успешных `set-object` и `erase` прибор перезапускается сам; следующий
запрос — через несколько секунд.

Без подключённых шлейфов входы 1–4 с подтяжкой показывают около 2950–3150 мВ,
входы 5–7 — 3300. По умолчанию (`default_cfg`) все входы выключены (`off`) и
показываются `normal`; без настроек прибор держит подтяжку на всех входах и
классифицирует их как NC — все входы `alarm`.
Базового приёмника на стенде пока нет: `link.ready` — `false`, события копятся
в очереди (`queued`).

### Ручная проверка входа (ожидает человека)

Не выполнена: нужна перемычка на плате. Что сделать:

1. Настроить вход 1 как тревожную кнопку с контактом NO: взять
   `default_cfg(123)` из `tools/smcfg.py`, у `inputs[0]` поставить
   `"purpose": "panic"` и `"contact": "no"`, сохранить в файл и выполнить
   `smcfg.py set-object /dev/ttyACM0 --net "$NET" --object 123 --config файл.json`.
   Файл можно получить так (из `../tools`):
   `python -c 'import json,smcfg; c=smcfg.default_cfg(123); c["inputs"][0].update(purpose="panic", contact="no"); json.dump(c, open("/tmp/panic1.json","w"))'`.
2. Запустить `smcfg.py state /dev/ttyACM0 --watch`.
3. Перемычкой замкнуть GPIO4 (вход 1) на GND на 1–2 с, затем убрать.

Ожидается: у входа 1 `mv` около 0 и состояние `alarm`, после снятия
перемычки — около 3100 мВ и `normal`; `queued` растёт (тревога и
восстановление); на экране значок 1 становится залитым на время замыкания.

## Входы (шлейфы)

Схема каждого входа: подтяжка 10 кОм к 3,3 В, оконечный резистор 10 кОм
последовательно в конце шлейфа; для `EOL2` второй резистор 10 кОм параллельно
контакту датчика. Состояние определяется по напряжению на входе (`classify`).

Пороги, мВ:

| Вид | Short | Normal | Alarm | Open |
|---|---|---|---|---|
| NO | — | ≥ 1650 | < 1650 | — |
| NC | — | < 1650 | ≥ 1650 | — |
| EOL | < 800 | 800–2499 | ≥ 2500 | — |
| EOL2 | < 800 | 800–1924 | 1925–2749 | ≥ 2750 |

Напряжения по состояниям шлейфа:

- NO: контакт разомкнут — около 3300 мВ (норма), замкнут — около 0 (тревога).
- NC: контакт замкнут — около 0 (норма), разомкнут — около 3300 мВ (тревога).
- EOL: норма — делитель 10 кОм/10 кОм, около 1650 мВ; тревога (контакт
  разомкнут, остаётся только подтяжка) — около 3300 мВ; короткое замыкание
  шлейфа — около 0.
- EOL2: норма (контакт замкнут, остаётся 10 кОм) — делитель 10 кОм/10 кОм,
  около 1650 мВ; тревога (контакт разомкнут, 20 кОм) — около 2200 мВ;
  обрыв шлейфа — около 3300 мВ (`Open`, неисправность 371); короткое
  замыкание — около 0 (`Short`, 372).
- EOL/EOL2 доступны только входам 0–3.
