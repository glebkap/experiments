// Измеритель хранилища «ключ → байты» на плате (не прибор): ключи и размеры записей как у
// BaseCore — d<idx> 46 байт (таблица, 512 ключей), q<ячейка> 12 байт (кольцо очереди из 1000
// ячеек: событие n — в ячейке n % 1000), qh 8 байт (голова и хвост).
// Радио не запускается, секретов нет. USB-порт запускается первым; по USB идут только строки
// JSON с результатами, в конце {"done":true}. Замер начинается по первому байту от хоста
// (чтобы ни одна строка не ушла в закрытый порт); время begin() на чистом разделе снимается
// при запуске и печатается первой строкой.
//
// Порядок: 512 ключей d0…d511; затем для глубины очереди N из {0, 100, 300, 1000}: довести
// очередь до N и 50 раз замерить (а) приём события — put q<ячейка хвоста> + put qh;
// (б) подтверждение — put qh (а и б чередуются, глубина остаётся около N); (в) get
// существующего d<idx>; (г) get отсутствующего ключа; (д) 512 раз get d<idx>.
// К глубине 1000 все 1000 ячеек уже записаны: (а) там — перезапись ячейки (обычный режим);
// при доведении до 1000 отдельно — последние 50 первых записей ячеек и первые 50 перезаписей.
// Для каждого — медиана и максимум, мс. Затем begin() на полном разделе и стирание всех ключей;
// del (нужен только erase/wipe) — справочно, на первых 50 ячейках при стирании.
// Шаг глубины дольше 15 мин — строка timeout и конец замера.
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <stdio.h>
#include <string.h>

// Хранилище под замером — один #if. Прежнее FsKv (LittleFS, файл на ключ) удалено после
// замера (docs/stand.md); его ветка с LittleFS.end() перед повторным begin() — в истории git.
#if 1
#include <nvs_flash.h>

#include "../common/nvs_kv.h"
using Store = NvsKv;
constexpr char kStoreName[] = "nvskv";
// Повторный запуск хранилища (begin() на полном разделе): раздел закрывается вместе с
// открытыми на нём дескрипторами, затем — новый объект и его begin().
bool remount(Store& kv) {
  kv.end();
  nvs_flash_deinit_partition("smkv");
  return kv.begin(true);
}
#else
#error "другого хранилища нет"
#endif

namespace {

constexpr size_t kDevKeys = 512;
constexpr size_t kDevRec = 46;   // как d<idx> BaseCore (с эпохой прибора)
constexpr size_t kEvRec = 12;
constexpr size_t kHeadRec = 8;
constexpr uint32_t kSlots = 1000;   // ёмкость очереди BaseCore
constexpr size_t kReps = 50;
constexpr uint32_t kDepths[] = {0, 100, 300, 1000};
constexpr uint32_t kStepLimitMs = 15UL * 60UL * 1000UL;

Store kv;
uint32_t begin_us = 0;
bool begin_ok = false;
uint32_t heap_before = 0, heap_after = 0;
bool started = false;

uint32_t head = 0, tail = 0;   // события head … tail-1, событие n — в ячейке n % kSlots
uint32_t samples[kReps];
uint32_t samples2[kReps];
uint32_t first_w[kReps], over_w[kReps];   // доведение до 1000: первые записи и перезаписи ячеек
size_t n_first = 0, n_over = 0;
uint32_t step_start_ms = 0;
bool failed = false;

void key(char* out, char prefix, uint32_t v) { snprintf(out, 12, "%c%lu", prefix, (unsigned long)v); }

void fill(uint8_t* b, size_t n, uint32_t seed) {
  for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(seed * 31u + i);
}

bool timedOut() { return (uint32_t)(millis() - step_start_ms) > kStepLimitMs; }

void fail(const char* what, const char* k) {
  if (failed) return;
  failed = true;
  Serial.printf("{\"error\":\"%s\",\"key\":\"%s\"}\n", what, k);
}

int cmpU32(const void* a, const void* b) {
  uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
  return x < y ? -1 : (x > y ? 1 : 0);
}

// Медиана и максимум n замеров (мкс) — строкой JSON, в мс.
void report(int depth, const char* op, uint32_t* s, size_t n) {
  if (n == 0) return;
  qsort(s, n, sizeof s[0], cmpU32);
  uint32_t med = n % 2 ? s[n / 2] : (uint32_t)(((uint64_t)s[n / 2 - 1] + s[n / 2]) / 2);
  Serial.printf("{\"store\":\"%s\",\"depth\":%d,\"op\":\"%s\",\"n\":%u,\"median_ms\":%.3f,\"max_ms\":%.3f}\n",
                kStoreName, depth, op, (unsigned)n, med / 1000.0, s[n - 1] / 1000.0);
}

void line(const char* name, uint32_t ms) {
  Serial.printf("{\"store\":\"%s\",\"%s\":%lu}\n", kStoreName, name, (unsigned long)ms);
}

bool putHead() {
  uint8_t b[kHeadRec];
  memcpy(b, &head, 4);
  memcpy(b + 4, &tail, 4);
  if (kv.put("qh", b, sizeof b)) return true;
  fail("put", "qh");
  return false;
}

// (а) приём: ячейка хвоста, затем qh.
bool accept() {
  char k[12];
  uint8_t b[kEvRec];
  key(k, 'q', tail % kSlots);
  fill(b, sizeof b, tail);
  if (!kv.put(k, b, sizeof b)) {
    fail("put", k);
    return false;
  }
  tail++;
  return putHead();
}

// (б) подтверждение: только qh, ячейка остаётся.
bool confirm() {
  head++;
  return putHead();
}

// Проход «запуск»: 512 раз get d<idx>.
bool readTable() {
  uint8_t b[kDevRec];
  char k[12];
  for (uint32_t i = 0; i < kDevKeys; i++) {
    size_t len = 0;
    key(k, 'd', i);
    if (!kv.get(k, b, sizeof b, &len) || len != kDevRec) {
      fail("get", k);
      return false;
    }
  }
  return true;
}

// Один шаг глубины; false — ошибка или время вышло (строка уже напечатана).
bool depthStep(uint32_t depth) {
  step_start_ms = millis();
  uint32_t t0 = millis();
  while (tail - head < depth) {
    bool first = tail < kSlots;
    uint32_t a = micros();
    if (!accept()) return false;
    uint32_t us = micros() - a;
    if (depth == 1000) {
      if (first) first_w[n_first++ % kReps] = us;   // остаются последние 50
      else if (n_over < kReps) over_w[n_over++] = us;
    }
    if (timedOut()) {
      Serial.printf("{\"store\":\"%s\",\"depth\":%lu,\"timeout\":\"fill\",\"queued\":%lu,\"elapsed_ms\":%lu}\n",
                    kStoreName, (unsigned long)depth, (unsigned long)(tail - head),
                    (unsigned long)(millis() - step_start_ms));
      return false;
    }
  }
  Serial.printf("{\"store\":\"%s\",\"depth\":%lu,\"fill_ms\":%lu,\"tail\":%lu}\n", kStoreName,
                (unsigned long)depth, (unsigned long)(millis() - t0), (unsigned long)tail);
  if (depth == 1000) {
    report((int)depth, "accept_first_write", first_w, n_first < kReps ? n_first : kReps);
    report((int)depth, "accept_overwrite_fill", over_w, n_over);
  }

  // (а) и (б) по очереди; при N > 0 сначала подтверждение, чтобы очередь не превышала N
  // (в полной очереди ячейка хвоста — это ячейка головы).
  size_t n = 0;
  for (; n < kReps && !timedOut(); n++) {
    if (depth == 0) {
      uint32_t a = micros();
      if (!accept()) return false;
      samples[n] = micros() - a;
      a = micros();
      if (!confirm()) return false;
      samples2[n] = micros() - a;
    } else {
      uint32_t a = micros();
      if (!confirm()) return false;
      samples2[n] = micros() - a;
      a = micros();
      if (!accept()) return false;
      samples[n] = micros() - a;
    }
  }
  report((int)depth, tail > kSlots + kReps ? "accept_overwrite" : "accept", samples, n);
  report((int)depth, "confirm", samples2, n);

  uint8_t b[kDevRec];
  char k[12];
  n = 0;
  for (; n < kReps && !timedOut(); n++) {
    size_t len = 0;
    key(k, 'd', (uint32_t)((n * 97) % kDevKeys));
    uint32_t a = micros();
    bool ok = kv.get(k, b, sizeof b, &len);
    samples[n] = micros() - a;
    if (!ok || len != kDevRec) {
      fail("get", k);
      return false;
    }
  }
  report((int)depth, "get_present", samples, n);

  n = 0;
  for (; n < kReps && !timedOut(); n++) {
    size_t len = 0;
    key(k, 'x', (uint32_t)n);
    uint32_t a = micros();
    bool ok = kv.get(k, b, sizeof b, &len);
    samples[n] = micros() - a;
    if (ok) {
      fail("get_missing", k);
      return false;
    }
  }
  report((int)depth, "get_missing", samples, n);

  n = 0;
  for (; n < kReps && !timedOut(); n++) {
    uint32_t a = micros();
    if (!readTable()) return false;
    samples[n] = micros() - a;
  }
  report((int)depth, "boot_scan", samples, n);

  if (timedOut()) {
    Serial.printf("{\"store\":\"%s\",\"depth\":%lu,\"timeout\":\"measure\",\"elapsed_ms\":%lu}\n", kStoreName,
                  (unsigned long)depth, (unsigned long)(millis() - step_start_ms));
    return false;
  }
  Serial.printf("{\"store\":\"%s\",\"depth\":%lu,\"step_ms\":%lu}\n", kStoreName, (unsigned long)depth,
                (unsigned long)(millis() - step_start_ms));
  return true;
}

// Стереть свои ключи; del первых 50 ячеек замеряется (справочно).
bool wipeAll() {
  char k[12];
  uint32_t used = tail < kSlots ? tail : kSlots;
  size_t n = 0;
  bool ok = true;
  for (uint32_t i = 0; i < used && ok; i++) {
    key(k, 'q', i);
    uint32_t a = micros();
    ok = kv.del(k);
    if (n < kReps) samples[n++] = micros() - a;
  }
  report(1000, "del_info", samples, n);
  for (uint32_t i = 0; i < kDevKeys && ok; i++) {
    key(k, 'd', i);
    ok = kv.del(k);
  }
  return ok && kv.del("qh");
}

void run() {
  uint32_t run_start = millis();
  Serial.printf("{\"store\":\"%s\",\"begin_ok\":%s,\"begin_empty_ms\":%.3f,\"heap_before\":%lu,\"heap_after\":%lu}\n",
                kStoreName, begin_ok ? "true" : "false", begin_us / 1000.0, (unsigned long)heap_before,
                (unsigned long)heap_after);
  if (!begin_ok) {
    Serial.println("{\"done\":true}");
    return;
  }

  uint32_t t0 = millis();
  uint8_t b[kDevRec];
  char k[12];
  for (uint32_t i = 0; i < kDevKeys && !failed; i++) {
    key(k, 'd', i);
    fill(b, sizeof b, i);
    if (!kv.put(k, b, sizeof b)) fail("put", k);
  }
  if (!failed) line("table_fill_ms", millis() - t0);

  bool ok = !failed;
  for (uint32_t d : kDepths) {
    if (!ok) break;
    ok = depthStep(d);
  }

  if (ok) {
    // begin() на полном разделе: 512 + 1000 ключей + qh.
    uint32_t a = micros();
    bool r = remount(kv);
    uint32_t us = micros() - a;
    Serial.printf("{\"store\":\"%s\",\"begin_full_ok\":%s,\"begin_full_ms\":%.3f,\"keys\":%lu}\n", kStoreName,
                  r ? "true" : "false", us / 1000.0,
                  (unsigned long)(kDevKeys + (tail < kSlots ? tail : kSlots) + 1));
  }

  t0 = millis();
  bool w = wipeAll();
  Serial.printf("{\"store\":\"%s\",\"wipe_ok\":%s,\"wipe_ms\":%lu}\n", kStoreName, w ? "true" : "false",
                (unsigned long)(millis() - t0));
  line("run_ms", millis() - run_start);
  Serial.println("{\"done\":true}");
}

}  // namespace

void setup() {
  Serial.begin(115200);
#ifdef ESP32_CPU_FREQ
  setCpuFrequencyMhz(ESP32_CPU_FREQ);   // как у приборов (board.begin() MeshCore)
#endif
  heap_before = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  uint32_t a = micros();
  begin_ok = kv.begin(true);
  begin_us = micros() - a;
  heap_after = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
}

void loop() {
  if (started) {
    delay(10);
    return;
  }
  if (Serial.available() <= 0) {
    delay(10);
    return;
  }
  while (Serial.available() > 0) Serial.read();
  started = true;
  run();
}
