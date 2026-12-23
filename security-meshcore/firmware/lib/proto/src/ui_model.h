// Переносимая модель OLED-экранов объектового и базового приборов:
// навигация кнопкой PRG, форматирование значений, оценка заряда АКБ и уровня сигнала,
// расшифровка кодов Contact ID, конечные автоматы экранов и ручного теста связи.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "button.h"
#include "events.h"
#include "inputs.h"
#include "object_core.h"

namespace sm {

// Оценка заряда Li-Ion 1S (3.00..4.20 В) в процентах 0..100.
uint8_t batteryPercent(uint16_t mv);

// Уровень сигнала в полосках 0..5 по RSSI (дБм). 0 — нет принятых пакетов.
uint8_t signalBars(bool has_rx, int16_t rssi);

// Короткая английская расшифровка кода Contact ID (до 15 символов, влезает в 128px).
const char* cidLabel(uint8_t qual, uint16_t code);

const char* contactShortName(Contact c);
const char* loopShortName(Loop l);

// Форматирование возраста в секундах: "12s", "5m", "2h", ">24h".
void formatAge(uint32_t age_s, char* buf, size_t cap);

// Форматирование SNR (десятые дБ): "+7.5", "-3.0", "+0.0".
void formatSnr(int16_t snr_db10, char* buf, size_t cap);

// Форматирование параметров трансивера и сети для экрана 128×64:
// - частота: "868.856MHz"
// - полоса: "BW62.5k", "BW125k", "BW250k", "BW500k"
// - мощность: "14dBm (25mW)", "28dBm (631mW)", "-9dBm (0.13mW)"
// - идентификатор сети (4 байта base_pub в hex): "Net:07a37cbc"
// - регион MeshCore: "global (flood)" или "#name" (усекается до cap-1 с '~' при переполнении)
void formatFreqMhz(uint32_t freq_khz, char* buf, size_t cap);
void formatBwKhz(uint16_t bw_hz100, char* buf, size_t cap);
void formatTxPower(int8_t tx_dbm, char* buf, size_t cap);
void formatNetId(const uint8_t base_pub[32], char* buf, size_t cap);
void formatRegionShort(const char* region, char* buf, size_t cap);

// --- Объектовый прибор ---

enum class ObjectPage : uint8_t {
  Status = 0,
  Radio,
  RfDiag,     // диагностика эфира и протокола (шум, CRC, RX/TX, диагноз почему нет связи)
  Repeaters,  // доступные ретрансляторы (последние слышимые хопы / advert с RSSI/SNR)
  TxPower,    // выходная мощность TX: режим MANUAL / AUTO и выбор мощности кнопкой PRG
  NetInfo,    // параметры трансивера и сети (частота, BW, SF/CR, путь, TX, регион, NetID)
  Diag1,      // входы 1..4 (аналоговые/цифровые)
  Diag2,      // входы 5..7 (цифровые)
  LinkTest,   // ручной тест связи E601
};

// Режим управления выходной мощностью TX на объектовом приборе (по умолчанию Manual).
enum class TxPowerMode : uint8_t {
  Manual = 0,
  Auto = 1,
};

// Шаги ручной настройки мощности TX (дБм на антенне, в пределах 0..28 дБм).
constexpr int8_t kTxPowerPresets[] = {2, 6, 10, 14, 18, 22, 24, 26, 28};
constexpr size_t kTxPowerPresetCount = sizeof(kTxPowerPresets) / sizeof(kTxPowerPresets[0]);

// Запись об услышанном ретрансляторе (из ADVERT или последнего хопа принятого FLOOD-пакета).
struct RepeaterEntry {
  bool used = false;
  uint8_t hash_len = 0;        // 1..3 байта
  uint8_t hash[3] = {};        // префикс публичного ключа ретранслятора
  char name[13] = {};          // имя из ADVERT (если приходил), иначе пусто
  int16_t rssi = 0;            // дБм последнего принятого пакета
  int16_t snr_db10 = 0;        // SNR * 10
  uint32_t last_seen_ms = 0;   // millis() последнего приёма
  uint32_t packets = 0;        // сколько пакетов услышано через этот узел
};

constexpr size_t kMaxRepeaters = 8;

// Компактная таблица слышимых ретрансляторов (LRU, сортировка по свежести/RSSI).
class RepeaterTable {
 public:
  void clear();
  // Обновляет или добавляет запись по префиксу ключа (hash[0..hash_len)).
  // name — опционально (nullptr или "" сохраняет прежнее имя, если оно уже известно).
  void note(const uint8_t* hash, uint8_t hash_len, int16_t rssi, int16_t snr_db10,
            uint32_t now_ms, const char* name = nullptr);
  // Копирует до max записей, отсортированных по RSSI (сильнейшие первыми; при равенстве — свежие).
  size_t snapshot(RepeaterEntry* out, size_t max) const;
  size_t count() const;

 private:
  RepeaterEntry entries_[kMaxRepeaters]{};
};

// Адаптивное управление мощностью TX (режим AUTO):
// начинает с комфортной базовой мощности (min(max_dbm, 14 дБм)), при потере пакетов
// (росте unanswered) ступенчато поднимает до max_dbm, а при стабильных ACK с хорошим
// запасом RSSI/SNR (без повторов) плавно снижает мощность, экономя батарею и эфир.
class AutoTxPower {
 public:
  static constexpr int8_t kMinDbm = 2;
  static constexpr int8_t kMaxDbm = 28;
  static constexpr int8_t kStartDbm = 14;
  static constexpr int8_t kStepUpDb = 4;
  static constexpr int8_t kStepDownDb = 2;
  static constexpr uint8_t kGoodAcksToLower = 3;

  void begin(int8_t max_dbm);
  int8_t currentDbm() const { return cur_dbm_; }
  int8_t maxDbm() const { return max_dbm_; }
  // Вызывать при очередной неотвеченной попытке (attempts выросло, ответа нет).
  // Возвращает true, если мощность изменилась.
  bool onRetry(uint8_t unanswered);
  // Вызывать при получении валидного HS2 или ACK (last_retries == 0, если с первой попытки).
  // Возвращает true, если мощность изменилась.
  bool onSuccess(int16_t rssi, int16_t snr_db10, uint8_t last_retries);

 private:
  int8_t clamp(int8_t v) const;
  int8_t max_dbm_ = kMaxDbm;
  int8_t cur_dbm_ = kStartDbm;
  uint8_t good_streak_ = 0;
};

// Следующий шаг ручной мощности TX по кругу (из kTxPowerPresets).
int8_t nextManualTxDbm(int8_t cur_dbm);

// Снимок состояния радиослоя (LoRa/MeshCore) для экрана диагностики эфира.
struct RadioDiag {
  bool radio_ok = false;
  bool radio_asleep = false;
  bool lna_on = false;
  bool has_noise = false;
  int16_t noise_dbm = 0;        // мгновенный / усреднённый уровень шума в канале, дБм
  uint32_t lora_rx_ok = 0;      // всего валидных LoRa-пакетов (с верным CRC)
  uint32_t lora_crc_err = 0;    // пакетов с ошибкой CRC / битым заголовком
  uint32_t lora_tx = 0;         // передано LoRa-пакетов
  uint32_t ch_rx = 0;           // пакетов нашего канала GRP_DATA
  uint8_t err_flags = 0;        // биты ошибок Dispatcher (CAD timeout, startRx timeout, pool full)
};

// Короткий (<= 21 символ) диагноз работы/причины отсутствия связи для экрана RF DIAG.
void formatObjectHealth(const ObjectDiag& od, const RadioDiag& rd, char* buf, size_t cap);

enum class LinkTestState : uint8_t {
  Idle = 0,
  Pending,
  Success,
  Timeout,
  RadioFault,
  QueueFail,
};

struct LinkTestView {
  LinkTestState state = LinkTestState::Idle;
  uint32_t elapsed_ms = 0;
  int16_t rssi = 0;
  bool has_rssi = false;
  uint8_t attempt = 0;
};

enum class ObjectUiAction : uint8_t {
  None = 0,
  StartLinkTest,
  ToggleTxPowerMode,  // 2x PRG на странице TxPower: переключить Manual <-> Auto
  StepTxPowerDbm,     // удержание PRG на странице TxPower: шаг ручной мощности (и вход в Manual)
};

class ObjectUiController {
 public:
  static constexpr uint16_t kAlwaysOff = 0xFFFF;
  static constexpr uint16_t kUnconfiguredScreenS = 60;
  static constexpr uint32_t kDefaultTestTimeoutMs = 45000;

  void begin(uint16_t screen_s, uint32_t now_ms);

  // Вызывать при активном удержании кнопки (Button::holding): будит выключенный экран,
  // чтобы пользователь видел полоску прогресса удержания.
  void onHoldProgress(bool holding, uint32_t now_ms);

  // Обработка жеста PRG с возвратом конкретного действия (тест связи / настройка TX power).
  ObjectUiAction handleButton(ButtonEvent ev, bool configured, uint32_t now_ms);

  // Обработка жеста PRG (обёртка для совместимости). true — запустить ручной тест связи E601.
  bool onButton(ButtonEvent ev, bool configured, uint32_t now_ms);

  // Регистрация запущенного ручного теста связи (start_attempts — status().attempts ДО triggerManualTest).
  void startLinkTest(uint32_t target_evno, uint32_t epoch, uint32_t start_attempts, bool radio_ok,
                     uint32_t now_ms);

  // Обновление состояния ручного теста по текущему ObjectStatus и RSSI последнего валидного RX.
  void updateLinkTest(const ObjectStatus& st, bool has_rx, int16_t last_rssi, uint8_t fast_retries,
                      uint32_t timeout_ms, uint32_t now_ms);

  // Проверка автовыключения экрана по таймауту.
  void tick(bool configured, uint32_t now_ms);

  bool isOn() const { return on_; }
  bool alwaysOff() const { return screen_s_ == kAlwaysOff; }
  ObjectPage page() const { return page_; }
  const LinkTestView& linkTest() const { return test_; }

 private:
  uint16_t screen_s_ = 60;
  bool on_ = false;
  uint32_t wake_ms_ = 0;
  ObjectPage page_ = ObjectPage::Status;

  LinkTestView test_{};
  uint32_t target_evno_ = 0;
  uint32_t target_epoch_ = 0;
  uint32_t start_ms_ = 0;
  uint32_t start_attempts_ = 0;
};

// --- Базовый прибор ---

enum class BasePage : uint8_t {
  Status = 0,
  Stats,
  NetInfo,   // параметры трансивера и сети (частота, BW, SF/CR, путь, TX, регион, NetID, RR/L)
  Events,
  RfMonitor,
};

class BaseUiController {
 public:
  static constexpr uint32_t kDefaultTimeoutMs = 60000;
  static constexpr uint32_t kMonitorTimeoutMs = 300000;
  static constexpr uint32_t kBurnInShiftMs = 300000;  // сдвиг на 1..2 px каждые 5 мин в покое

  void begin(uint32_t now_ms);
  void onHoldProgress(bool holding, uint32_t now_ms);
  void onButton(ButtonEvent ev, size_t event_count, uint32_t now_ms);
  void tick(size_t event_count, uint32_t now_ms);

  bool isOn() const { return on_; }
  bool isDimmed() const { return dimmed_; }
  uint8_t burnInShiftY(uint32_t now_ms) const;
  BasePage page() const { return page_; }
  size_t eventIndex() const { return event_idx_; }

 private:
  bool on_ = false;
  bool dimmed_ = false;
  uint32_t wake_ms_ = 0;
  uint32_t dim_ms_ = 0;
  BasePage page_ = BasePage::Status;
  size_t event_idx_ = 0;
};

}  // namespace sm
