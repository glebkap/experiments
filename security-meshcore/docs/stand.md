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
- Ревизию платы (V4.2 с усилителем GC1109 или V4.3 с KCT8103L) MeshCore
  определяет в `board.begin()` и сообщает через `getManufacturerName()`.
  Прошивка-заставка Task 1 MeshCore не вызывает, поэтому ревизия пока не
  определена.
- Загрузчик: кнопку держать не нужно. `pio run -e object -t upload
  --upload-port /dev/ttyACM0` сам переводит плату в загрузчик через
  USB-Serial/JTAG и после записи перезапускает её (RTS); порт остаётся
  `/dev/ttyACM0`.

## Проверка заставки

```
tools/remote.sh pio run -e object -t upload --upload-port /dev/ttyACM0
tools/remote.sh python -c 'import serial,time; s=serial.Serial("/dev/ttyACM0",115200,timeout=0.2); t=time.time()+5; b=b""
while time.time()<t: b+=s.read(256)
print(b.decode())'
```

Ожидается строка `SM object 0.1.0` раз в секунду.
