#include "mesh_transport.h"

#include <helpers/ArduinoHelpers.h>
#include <helpers/SimpleMeshTables.h>
#include <helpers/StaticPoolPacketManager.h>
#include <monocypher.h>
#include <string.h>
#include <target.h>

namespace {

constexpr char kChannelLabel[] = "SM1 channel";
constexpr size_t kChannelSecret = 16;

// Объекты MeshCore, нужные Mesh. Глобальные, чтобы быть готовыми к вызову конструктора
// MeshTransport (Dispatcher читает часы уже в конструкторе).
ArduinoMillis ms_clock;
StdRNG mesh_rng;   // только задержки MeshCore; Arduino random() = esp_random()
SimpleMeshTables tables;
StaticPoolPacketManager pool(16);

}  // namespace

MeshTransport::MeshTransport() : mesh::Mesh(radio_driver, ms_clock, mesh_rng, rtc_clock, pool, tables) {
  memset(&ch_, 0, sizeof ch_);
}

bool MeshTransport::begin(const sm::NetCode& net) {
  uint8_t h[64];
  crypto_blake2b_ctx ctx;
  crypto_blake2b_init(&ctx, sizeof h);
  crypto_blake2b_update(&ctx, (const uint8_t*)kChannelLabel, sizeof kChannelLabel - 1);
  crypto_blake2b_update(&ctx, net.base_pub, sizeof net.base_pub);
  crypto_blake2b_final(&ctx, h);
  memset(ch_.secret, 0, sizeof ch_.secret);
  memcpy(ch_.secret, h, kChannelSecret);
  crypto_wipe(h, sizeof h);
  mesh::Utils::sha256(ch_.hash, sizeof ch_.hash, ch_.secret, kChannelSecret);

  if (!radio_init()) return false;
  mesh::Mesh::begin();
  radio_driver.setParams(net.freq_khz / 1000.0f, net.bw_hz100 / 10.0f, net.sf, net.cr);
  radio_driver.setTxPower(net.tx_dbm);
  return true;
}

bool MeshTransport::send(const uint8_t* frame, size_t n) {
  if (frame == nullptr || n == 0 || n > MAX_GROUP_DATA_LENGTH) return false;
  mesh::Packet* pkt = createGroupDatagram(PAYLOAD_TYPE_GRP_DATA, ch_, frame, n);
  if (pkt == nullptr) return false;
  sendFlood(pkt);
  return true;
}

void MeshTransport::loop() { mesh::Mesh::loop(); }

void MeshTransport::onFrame(void (*cb)(const uint8_t* f, size_t n, void* ctx), void* ctx) {
  cb_ = cb;
  ctx_ = ctx;
}

int16_t MeshTransport::lastRssi() const { return rssi_; }

bool MeshTransport::allowPacketForward(const mesh::Packet*) { return false; }

int MeshTransport::searchChannelsByHash(const uint8_t* hash, mesh::GroupChannel channels[],
                                        int max_matches) {
  if (max_matches < 1 || hash[0] != ch_.hash[0]) return 0;
  channels[0] = ch_;
  return 1;
}

void MeshTransport::onGroupDataRecv(mesh::Packet*, uint8_t type, const mesh::GroupChannel&,
                                    uint8_t* data, size_t len) {
  if (type != PAYLOAD_TYPE_GRP_DATA) return;
  rssi_ = (int16_t)radio_driver.getLastRSSI();
  if (cb_ != nullptr) cb_(data, len, ctx_);
}
