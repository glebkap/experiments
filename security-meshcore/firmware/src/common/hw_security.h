// Аппаратная защита ESP32-S3: проверка шифрования flash и вывод ключа шифрования smkv
// через аппаратный блок HMAC-SHA256 по ключу eFuse (EFUSE_KEY_PURPOSE_HMAC_UP).
//
// Если блок eFuse с назначением HMAC_UP не прожжён (отладочная плата) — возвращает true с
// st->kv_enc == false, хранилище работает открыто. Если прожжён — вычисляет 32-байтный KEK
// в железе (сам ключ eFuse в ОЗУ процессора не попадает) и ставит st->kv_enc = true.
// При ошибке аппаратного HMAC на плате с прожжённым блоком возвращает false (откат к открытому
// хранилищу запрещён).
#pragma once

#include <cfgproto.h>
#include <stdint.h>

// Заполняет *st и (при st->kv_enc == true) 32-байтный ключ kek для sm::SealingKv.
// Вызывающий обязан стереть kek (crypto_wipe) сразу после создания SealingKv.
bool hwSecurityInit(sm::SecurityStatus* st, uint8_t kek[32]);
