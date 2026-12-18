// Генератор случайных чисел прибора.
//
// Аппаратный ГСЧ ESP32 даёт истинно случайные числа только при включённом Wi-Fi/BLE или
// источнике шума SAR-АЦП; Wi-Fi и BLE здесь выключены. Поэтому затравка (32 байта
// esp_fill_random) берётся внутри bootloader_random_enable()/disable(), а выход строится
// BLAKE2b: каждый блок = BLAKE2b-512(state ‖ счётчик ‖ 32 свежих байта esp_fill_random),
// первые 32 байта — новое состояние, вторые 32 — выход.
// begin() и reseed() вызывать, пока АЦП не используется (или с последующей перенастройкой
// АЦП: драйвер Arduino настраивает канал при каждом чтении).
#pragma once

#include <bootloader_random.h>
#include <esp_system.h>
#include <monocypher.h>
#include <string.h>

#include "ports.h"

class EspRng : public sm::Rng {
 public:
  ~EspRng() { crypto_wipe(state_, sizeof state_); }

  void begin() { reseed(); }

  // Новая затравка от источника шума АЦП, подмешивается к состоянию.
  void reseed() {
    uint8_t seed[32];
    bootloader_random_enable();
    esp_fill_random(seed, sizeof seed);
    bootloader_random_disable();
    uint8_t h[64];
    block(seed, h);
    seeded_ = true;
    crypto_wipe(seed, sizeof seed);
    crypto_wipe(h, sizeof h);
  }

  void fill(uint8_t* buf, size_t n) override {
    if (buf == nullptr || n == 0) return;
    if (!seeded_) reseed();
    uint8_t fresh[32];
    uint8_t h[64];
    while (n > 0) {
      esp_fill_random(fresh, sizeof fresh);
      block(fresh, h);
      size_t k = n < 32 ? n : 32;
      memcpy(buf, h + 32, k);
      buf += k;
      n -= k;
    }
    crypto_wipe(fresh, sizeof fresh);
    crypto_wipe(h, sizeof h);
  }

 private:
  // h = BLAKE2b-512(state ‖ ctr ‖ in); state = h[0..32).
  void block(const uint8_t in[32], uint8_t h[64]) {
    uint8_t c[8];
    for (int i = 0; i < 8; i++) c[i] = (uint8_t)(ctr_ >> (8 * i));
    ctr_++;
    crypto_blake2b_ctx ctx;
    crypto_blake2b_init(&ctx, 64);
    crypto_blake2b_update(&ctx, state_, sizeof state_);
    crypto_blake2b_update(&ctx, c, sizeof c);
    crypto_blake2b_update(&ctx, in, 32);
    crypto_blake2b_final(&ctx, h);
    memcpy(state_, h, sizeof state_);
  }

  uint8_t state_[32] = {};
  uint64_t ctr_ = 0;
  bool seeded_ = false;
};
