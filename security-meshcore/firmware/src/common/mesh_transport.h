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
  int8_t chipTxDbm() const { return chip_tx_dbm_; }
  // Динамическое изменение выходной мощности TX (дБм на антенне, [-9..28]).
  void setTxPowerDbm(int8_t target_dbm);
  uint8_t channelHash() const { return ch_.hash[0]; }
  uint32_t fastRetryMs() const;   // минимальный интервал повтора с учётом времени в эфире
  // true, если есть передаваемый/ожидающий пакет или идёт приём кадра.
  bool isBusy() const;
  bool isAsleep() const { return asleep_; }
  // Усыпляет/будит SX1262 (warm sleep с сохранением настроек) и внешний усилитель (FEM).
  // При send() радио просыпается само. sleep=true возвращает false, если радио занято.
  bool setSleep(bool sleep);
  // Вызывать из onFrame-колбэка объекта при принятии нашего HS2/ACK: применяет выученный
  // маршрут этого пакета к obj_direct_ (чужие HS2/ACK в сети маршрут не затирают).
  void confirmObjDirectRoute();
  // Снимок состояния радиослоя (уровень шума, счётчики пакетов, ошибки CRC/Dispatcher).
  sm::RadioDiag diag() const;
  // Снимок таблицы услышанных ретрансляторов (по RSSI, сильнейшие первыми).
  size_t repeatersSnapshot(sm::RepeaterEntry* out, size_t max) const;
  size_t repeatersCount() const;

  // Снимок маршрутизации и последнего принятого кадра нашего канала (для USB-отладки).
  struct RouteDiag {
    bool direct_valid = false;
    uint8_t direct_path_len = 0;
    uint8_t direct_path[MAX_PATH_SIZE] = {};
    uint8_t direct_fails = 0;

    bool last_rx_valid = false;
    uint32_t last_rx_ms = 0;
    uint8_t last_rx_route_type = 0;
    uint8_t last_rx_path_len = 0;
    uint8_t last_rx_path[MAX_PATH_SIZE] = {};
    uint8_t last_rx_frame_type = 0;
    uint16_t last_rx_len = 0;
    int16_t last_rx_rssi = 0;
    int16_t last_rx_snr_db10 = 0;
  };
  RouteDiag routeDiag() const;

 private:
  bool allowPacketForward(const mesh::Packet* packet) override;
  int calcRxDelay(float score, uint32_t air_time) const override;
  int getAGCResetInterval() const override;
  int searchChannelsByHash(const uint8_t* hash, mesh::GroupChannel channels[], int max_matches) override;
  void onGroupDataRecv(mesh::Packet* packet, uint8_t type, const mesh::GroupChannel& channel,
                       uint8_t* data, size_t len) override;
  void onAdvertRecv(mesh::Packet* packet, const mesh::Identity& id, uint32_t timestamp,
                    const uint8_t* app_data, size_t app_data_len) override;
  void logRx(mesh::Packet* packet, int len, float score) override;

  // Запомненный маршрут из последнего принятого пакета (в перевёрнутом виде — для sendDirect).
  struct RouteCache {
    bool valid = false;
    uint8_t path_len = 0;         // кодировка MeshCore: ((hash_size - 1) << 6) | hop_count
    uint8_t path[MAX_PATH_SIZE];  // развёрнутый обратный путь: от нашего ближайшего соседа к адресату
  };
  struct SidRoute {
    bool used = false;
    uint32_t sid = 0;
    uint32_t stamp = 0;
    RouteCache route{};
  };
  static constexpr size_t kSidRouteCap = 16;

  static bool reversePacketPath(const mesh::Packet* pkt, RouteCache* out);
  static bool extractEmbeddedRoute(const uint8_t* data, size_t len, RouteCache* out);
  void saveSidRoute(uint32_t sid, const RouteCache& r);
  const RouteCache* findSidRoute(uint32_t sid) const;
  void dropSidRoute(uint32_t sid);

  mesh::GroupChannel ch_;
  TransportKey scope_;
  uint8_t path_hash_size_ = 1;
  int8_t tx_dbm_ = 14;
  int8_t chip_tx_dbm_ = 2;
  sm::Rng* rng_ = nullptr;
  void (*cb_)(const uint8_t*, size_t, void*) = nullptr;
  void* ctx_ = nullptr;
  int16_t rssi_ = 0;
  int16_t snr_db10_ = 0;
  bool has_rx_ = false;
  uint32_t last_rx_ms_ = 0;
  uint8_t last_rx_route_type_ = 0;
  uint8_t last_rx_path_len_ = 0;
  uint8_t last_rx_path_[MAX_PATH_SIZE] = {};
  uint8_t last_rx_frame_type_ = 0;
  uint16_t last_rx_len_ = 0;
  uint32_t fast_retry_ms_ = 0;
  uint32_t nosess_seq_ = 0;
  uint32_t hs2_tx_seq_ = 0;
  uint32_t ack_tx_seq_ = 0;
  uint32_t ch_rx_count_ = 0;
  int16_t last_noise_dbm_ = 0;
  bool has_noise_ = false;
  bool ready_ = false;
  bool asleep_ = false;
  // Маршруты:
  // - rx_reply_route_: обратный путь входящего FLOOD-пакета (база -> объект);
  // - rx_fwd_route_: прямой путь входящего FLOOD-пакета (объект -> база), встраивается
  //   в хвост HS2/ACK (по аналогии с createPathReturn в MeshCore), чтобы объект выучил
  //   DIRECT-маршрут до базы даже когда HS2/ACK пришёл по DIRECT!
  // - obj_direct_: путь объекта к базе (учится из хвоста или FLOOD HS2/ACK; сбрасывается после 2 неудач).
  bool in_rx_reply_ = false;
  RouteCache rx_reply_route_{};
  RouteCache rx_fwd_route_{};
  SidRoute sid_routes_[kSidRouteCap]{};
  uint32_t sid_route_clock_ = 0;
  RouteCache obj_direct_{};
  uint8_t obj_direct_fails_ = 0;
  enum class RxLearnMode : uint8_t { None, Set, Clear, Confirm };
  RxLearnMode rx_learn_mode_ = RxLearnMode::None;
  RouteCache rx_learn_route_{};
  sm::RepeaterTable repeaters_{};
  uint32_t last_rx_recovery_ms_ = 0;
  uint32_t err_flags_set_ms_ = 0;
};
