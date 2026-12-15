#include "fs_kv.h"

#include <LittleFS.h>
#include <string.h>

namespace {

constexpr char kDir[] = "/kv";
constexpr size_t kMaxKey = 15;

// "/kv/<key>[suffix]" в out; false, если ключ недопустим.
bool path(const char* key, const char* suffix, char* out, size_t cap) {
  if (key == nullptr) return false;
  size_t n = strlen(key);
  if (n == 0 || n > kMaxKey) return false;
  for (size_t i = 0; i < n; i++) {
    char c = key[i];
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
  }
  int w = snprintf(out, cap, "%s/%s%s", kDir, key, suffix);
  return w > 0 && (size_t)w < cap;
}

}  // namespace

bool FsKv::begin() {
  if (!LittleFS.begin(true)) return false;   // true — форматировать, если не монтируется
  return LittleFS.exists(kDir) || LittleFS.mkdir(kDir);
}

bool FsKv::get(const char* key, uint8_t* buf, size_t cap, size_t* len) {
  char p[32];
  if (!path(key, "", p, sizeof p) || !LittleFS.exists(p)) return false;
  File f = LittleFS.open(p, "r");
  if (!f) return false;
  size_t n = f.size();
  bool ok = n <= cap && (n == 0 || (buf != nullptr && f.read(buf, n) == n));
  f.close();
  if (ok && len != nullptr) *len = n;
  return ok;
}

bool FsKv::put(const char* key, const uint8_t* buf, size_t len) {
  char p[32], tmp[32];
  if (!path(key, "", p, sizeof p) || !path(key, ".tmp", tmp, sizeof tmp)) return false;
  if (len > 0 && buf == nullptr) return false;
  File f = LittleFS.open(tmp, "w");
  if (!f) return false;
  bool ok = len == 0 || f.write(buf, len) == len;
  f.close();
  if (ok) ok = LittleFS.rename(tmp, p);   // littlefs заменяет существующий файл атомарно
  if (!ok) LittleFS.remove(tmp);
  return ok;
}

bool FsKv::del(const char* key) {
  char p[32];
  if (!path(key, "", p, sizeof p)) return false;
  return !LittleFS.exists(p) || LittleFS.remove(p);
}

bool FsKv::wipe() {
  // Удаляем по одному первому файлу каталога: не меняем каталог во время обхода.
  char p[64];
  for (;;) {
    File dir = LittleFS.open(kDir);
    if (!dir || !dir.isDirectory()) return false;
    File f = dir.openNextFile();
    if (!f) return true;
    strncpy(p, f.path(), sizeof p - 1);
    p[sizeof p - 1] = 0;
    f.close();
    dir.close();
    if (!LittleFS.remove(p)) return false;
  }
}
