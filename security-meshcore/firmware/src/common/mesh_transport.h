// Радиоканал поверх MeshCore: наши кадры — полезная нагрузка GRP_DATA канала сети.
//
// Канал: секрет — первые 16 байт BLAKE2b-512("SM1 channel" ‖ base_pub), байт-хэш канала —
// первый байт SHA-256 секрета (как у группового канала MeshCore). Шифрование канала MeshCore
// только носитель, защиту даёт наш слой. Пакеты не ретранслируются; объявлений (advert),
// контактов и текстов нет. MeshCore дополняет данные нулями до блока AES (16 байт), поэтому
// получатель видит кадр с хвостом нулей — разбор кадра его игнорирует.
// Создавать после запуска глобальных конструкторов (в setup()), один экземпляр.
#pragma once

#include <Mesh.h>
#include <helpers/TransportKeyStore.h>
#include <netcode.h>
#include <ports.h>
#include <stddef.h>
#include <stdint.h>
#include <ui_model.h>

class MeshTransport : public sm::Radio, private mesh::Mesh {
 public:
  MeshTransport();

  // Радио по параметрам сети (частота, полоса, SF, CR, мощность зажимается в [-9, MAX_LORA_TX_POWER]).
  // rng — ГСЧ для соли NOSESS (EspRng). false — параметры негодны или радиомодуль не запустился.
  // ВЫЗЫВАТЬ ДО UsbLines::begin() и любого Serial.begin()/setTxBufferSize(): при сбое
  // MeshCore (CustomSX1262::std_init) печатает в Serial «ERROR: radio init failed: N».
  // В ядре 2.0.17 HWCDC::write возвращает 0, пока нет буфера передачи (его создают
  // begin()/setTxBufferSize()), и текст не попадает в порт протокола.
  bool begin(const sm::NetCode& net, sm::Rng* rng = nullptr);
  // false, если n > 165 или у MeshCore нет свободного пакета.
  bool send(const uint8_t* frame, size_t n) override;
  void loop();
  void onFrame(void (*cb)(const uint8_t* f, size_t n, void* ctx), void* ctx);
  int16_t lastRssi() const;       // дБм, последнего принятого кадра канала
  int16_t lastSnrDb10() const;    // SNR * 10 (десятые дБ) последнего принятого кадра
  bool hasRx() const { return has_rx_; }
  int8_t txDbm() const { return tx_dbm_; }
  uint32_t fastRetryMs() const;   // минимальный интервал повтора с учётом времени в эфире
  // true, если есть передаваемый/ожидающий пакет или идёт приём кадра.
  bool isBusy() const;
  bool isAsleep() const { return asleep_; }
  // Усыпляет/будит SX1262 (warm sleep с сохранением настроек) и внешний усилитель (FEM).
  // При send() радио просыпается само. sleep=true возвращает false, если радио занято.
  bool setSleep(bool sleep);
  // Снимок состояния радиослоя (уровень шума, счётчики пакетов, ошибки CRC/Dispatcher).
  sm::RadioDiag diag() const;

 private:
  bool allowPacketForward(const mesh::Packet* packet) override;
  int calcRxDelay(float score, uint32_t air_time) const override;
  int searchChannelsByHash(const uint8_t* hash, mesh::GroupChannel channels[], int max_matches) override;
  void onGroupDataRecv(mesh::Packet* packet, uint8_t type, const mesh::GroupChannel& channel,
                       uint8_t* data, size_t len) override;

  mesh::GroupChannel ch_;
  TransportKey scope_;
  uint8_t path_hash_size_ = 1;
  int8_t tx_dbm_ = 14;
  sm::Rng* rng_ = nullptr;
  void (*cb_)(const uint8_t*, size_t, void*) = nullptr;
  void* ctx_ = nullptr;
  int16_t rssi_ = 0;
  int16_t snr_db10_ = 0;
  bool has_rx_ = false;
  uint32_t fast_retry_ms_ = 0;
  uint32_t nosess_seq_ = 0;
  uint32_t ch_rx_count_ = 0;
  int16_t last_noise_dbm_ = 0;
  bool has_noise_ = false;
  bool ready_ = false;
  bool asleep_ = false;
};
