#include "hw_security.h"

#include <esp_efuse.h>
#include <esp_flash_encrypt.h>
#include <monocypher.h>
#include <soc/esp32s3/esp_hmac.h>

namespace {

constexpr char kKekLabel[] = "SM1-NVS-KEK-v1";

}  // namespace

bool hwSecurityInit(sm::SecurityStatus* st, uint8_t kek[32]) {
  if (st == nullptr || kek == nullptr) return false;
  st->flash_enc = esp_flash_encryption_enabled();
  st->kv_enc = false;
  crypto_wipe(kek, 32);

  esp_efuse_block_t block = EFUSE_BLK_MAX;
  if (!esp_efuse_find_purpose(ESP_EFUSE_KEY_PURPOSE_HMAC_UP, &block)) return true;
  if (block < EFUSE_BLK_KEY0 || block > EFUSE_BLK_KEY5) return false;
  // Защита: блок HMAC_UP обязан быть защищён от чтения и перезаписи (RD_DIS и WR_DIS).
  if (!esp_efuse_get_key_dis_read(block) || !esp_efuse_get_key_dis_write(block)) return false;

  hmac_key_id_t key_id = static_cast<hmac_key_id_t>(block - EFUSE_BLK_KEY0);
  if (esp_hmac_calculate(key_id, kKekLabel, sizeof(kKekLabel) - 1, kek) != ESP_OK) {
    crypto_wipe(kek, 32);
    return false;
  }
  st->kv_enc = true;
  return true;
}
