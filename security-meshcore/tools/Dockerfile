FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PLATFORMIO_CORE_DIR=/opt/pio-core \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      g++ \
      gcc \
      make \
      ca-certificates \
      zip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
      platformio \
      esptool \
      pytest \
      pyserial \
      cryptography

# Предзагрузка платформы espressif32@6.11.0, toolchain ESP32-S3 и зависимостей проекта,
# чтобы `make all` собирал прошивки быстро и воспроизводимо без повторного скачивания.
WORKDIR /tmp/pio-warmup
COPY firmware/platformio.ini /tmp/pio-warmup/platformio.ini
COPY firmware/partitions_sm.csv /tmp/pio-warmup/partitions_sm.csv
COPY firmware/strict_warnings.py /tmp/pio-warmup/strict_warnings.py
COPY firmware/version_flag.py /tmp/pio-warmup/version_flag.py
COPY firmware/boards /tmp/pio-warmup/boards
RUN mkdir -p /tmp/pio-warmup/src/common /tmp/pio-warmup/src/object /tmp/pio-warmup/src/base \
             /tmp/pio-warmup/lib/monocypher/src /tmp/pio-warmup/lib/proto/src \
    && printf '#include <Arduino.h>\nvoid setup(){}\nvoid loop(){}\n' > /tmp/pio-warmup/src/object/stub.cpp \
    && pio pkg install -e object -e native \
    && rm -rf /tmp/pio-warmup

WORKDIR /workspace
