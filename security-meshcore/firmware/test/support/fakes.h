// Заглушки интерфейсов ports.h для тестов на ПК.
#pragma once

#include <algorithm>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "ports.h"

namespace sm {

// Запоминает отправленные кадры; при fail_sends отправка не удаётся.
struct FakeRadio : Radio {
  std::vector<std::vector<uint8_t>> sent;
  bool fail_sends = false;

  bool send(const uint8_t* frame, size_t n) override {
    if (fail_sends) return false;
    sent.emplace_back(frame, frame + n);
    return true;
  }
};

// Детерминированный генератор (splitmix64): одна затравка — одна последовательность.
struct FakeRng : Rng {
  uint64_t state;

  explicit FakeRng(uint64_t seed = 1) : state(seed) {}

  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  void fill(uint8_t* buf, size_t n) override {
    for (size_t i = 0; i < n; i += 8) {
      uint64_t v = next();
      for (size_t j = 0; j < 8 && i + j < n; j++) buf[i + j] = (uint8_t)(v >> (8 * j));
    }
  }
};

// Хранилище в памяти; при fail_puts запись не удаётся и данные не меняются.
struct MemKv : KvStore {
  virtual ~MemKv() = default;
  std::map<std::string, std::vector<uint8_t>> data;
  bool fail_puts = false;
  bool fail_gets = false;
  size_t puts = 0;   // вызовы put (в том числе неудачные)

  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override {
    if (fail_gets) return false;
    auto it = data.find(key);
    if (it == data.end() || it->second.size() > cap) return false;
    std::copy(it->second.begin(), it->second.end(), buf);
    *len = it->second.size();
    return true;
  }

  bool put(const char* key, const uint8_t* buf, size_t len) override {
    puts++;
    if (fail_puts) return false;
    data[key].assign(buf, buf + len);
    return true;
  }

  bool del(const char* key) override {
    data.erase(key);
    return true;
  }
};

// Поток в памяти: read() берёт из in, write() дописывает в out.
struct MemStream : ByteStream {
  std::deque<uint8_t> in;
  std::string out;

  void feed(const std::string& s) { in.insert(in.end(), s.begin(), s.end()); }

  size_t write(const uint8_t* p, size_t n) override {
    out.append((const char*)p, n);
    return n;
  }

  int read() override {
    if (in.empty()) return -1;
    int c = in.front();
    in.pop_front();
    return c;
  }
};

}  // namespace sm
