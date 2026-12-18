#include "nvs_kv.h"

#include <nvs_flash.h>
#include <string.h>

namespace {

constexpr char kPart[] = "smkv";
constexpr char kNs[] = "sm";
constexpr size_t kMaxKey = 15;   // NVS_KEY_NAME_MAX_SIZE - 1

bool validKey(const char* key) {
  if (key == nullptr) return false;
  size_t n = strlen(key);
  if (n == 0 || n > kMaxKey) return false;
  for (size_t i = 0; i < n; i++) {
    char c = key[i];
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
  }
  return true;
}

}  // namespace

bool NvsKv::begin(bool allow_erase) {
  if (open_) return true;
  esp_err_t e = nvs_flash_init_partition(kPart);
  if (allow_erase && (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND)) {
    if (nvs_flash_erase_partition(kPart) != ESP_OK) return false;
    e = nvs_flash_init_partition(kPart);
  }
  if (e != ESP_OK) return false;
  if (nvs_open_from_partition(kPart, kNs, NVS_READWRITE, &h_) != ESP_OK) {
    nvs_flash_deinit_partition(kPart);
    return false;
  }
  open_ = true;
  return true;
}

void NvsKv::end() {
  if (!open_) return;
  nvs_close(h_);
  h_ = 0;
  open_ = false;
}

bool NvsKv::get(const char* key, uint8_t* buf, size_t cap, size_t* len) {
  if (!open_ || !validKey(key)) return false;
  size_t n = 0;
  if (buf == nullptr) {
    // Без буфера годится только пустое значение (nvs_get_blob с nullptr вернул бы одну длину).
    if (nvs_get_blob(h_, key, nullptr, &n) != ESP_OK || n != 0) return false;
  } else {
    // Один вызов: значение длиннее cap — ESP_ERR_NVS_INVALID_LENGTH, то есть false.
    n = cap;
    if (nvs_get_blob(h_, key, buf, &n) != ESP_OK || n > cap) return false;
  }
  if (len != nullptr) *len = n;
  return true;
}

bool NvsKv::put(const char* key, const uint8_t* buf, size_t len) {
  if (!open_ || !validKey(key)) return false;
  if (len > 0 && buf == nullptr) return false;
  static const uint8_t kEmpty = 0;
  if (nvs_set_blob(h_, key, len > 0 ? buf : &kEmpty, len) != ESP_OK) return false;
  return nvs_commit(h_) == ESP_OK;
}

bool NvsKv::del(const char* key) {
  if (!open_ || !validKey(key)) return false;
  esp_err_t e = nvs_erase_key(h_, key);
  if (e == ESP_ERR_NVS_NOT_FOUND) return true;
  return e == ESP_OK && nvs_commit(h_) == ESP_OK;
}

bool NvsKv::wipe() {
  if (!open_) return false;
  end();
  nvs_flash_deinit_partition(kPart);
  if (nvs_flash_erase_partition(kPart) != ESP_OK) return false;
  return begin(false);
}
