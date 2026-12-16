// Интерфейсы, через которые логика lib/proto обращается к железу.
// Без Arduino.h: собирается и на ESP32, и на ПК (g++ 9.4, -std=gnu++17).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace sm {

// Отправка кадра в эфир.
struct Radio {
  virtual bool send(const uint8_t* frame, size_t n) = 0;
};

// Источник случайных байтов.
struct Rng {
  virtual void fill(uint8_t* buf, size_t n) = 0;
};

// Постоянное хранилище «ключ → байты».
struct KvStore {
  // true, если ключ есть и значение уместилось в cap; *len — длина значения.
  virtual bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) = 0;
  virtual bool put(const char* key, const uint8_t* buf, size_t len) = 0;
  virtual bool del(const char* key) = 0;
};

// Байтовый поток (USB-последовательный порт, ЦО).
struct ByteStream {
  // Повтор строки, переданной последним writeNew (или первым write, если writeNew ещё не было).
  virtual size_t write(const uint8_t* p, size_t n) = 0;
  // Первая передача новой строки; следующие вызовы write повторяют эту же строку. Новая она или
  // повтор, говорит вызывающий: по содержимому их не различают (у двух разных событий строки
  // бывают побайтно равны).
  virtual size_t writeNew(const uint8_t* p, size_t n) { return write(p, n); }
  virtual int read() = 0;  // -1, если пусто
};

struct KeyPair {
  uint8_t priv[32];
  uint8_t pub[32];
};

}  // namespace sm
