# Взятие и снятие: режимы из конфигуратора, состояние после перезапуска — план

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** режим охраны объектового прибора (всегда / высокий уровень — под охраной / низкий уровень — под охраной) и пин задаются из конфигуратора; состояние охраны передаётся в ЦО при смене и после каждого перезапуска; состояние видно в `state` и на экране.

**Architecture:** механизм взятия/снятия уже есть (`Purpose::ArmKey` в `lib/proto/src/inputs.*`, раздел без ключа всегда на охране, вид контакта задаёт полярность). План меняет одно правило (первое значение ключа — событие), добавляет чтение состояния охраны наружу и два ключа в `smcfg.py`. Форматы записей во flash, кадров и настроек `cfg` не меняются.

**Tech Stack:** C++17 (PlatformIO, Unity на `env:native`), ArduinoJson 7, Python 3.8 + pytest.

**Spec:** `docs/2026-12-15-design.md`, раздел «Взятие и снятие» (уточнение от 2026-12-17).

## Global Constraints

- Форматы не меняются: запись настроек `objset`, запись очереди `evq`, кадры, JSON `cfg` в `set`/`get`. Приборам стенда `erase_flash` не нужен.
- `lib/proto` остаётся переносимым: без Arduino, без MeshCore.
- Событие ключа: код 409, раздел и зона входа-ключа; взятие — `QUAL_RESTORE`, снятие — `QUAL_EVENT`.
- Полярность: «на охране» = состояние входа `Loop::Alarm`. Вид контакта `nc` — на охране при высоком уровне (≥ 1650 мВ), `no` — при низком (< 1650 мВ).
- Раздел без входа `arm_key` всегда на охране. Больше одного `arm_key` в разделе по-прежнему отклоняется (`bad_cfg:cfg`).
- Сборки `object`, `base`, `base_selftest`, `kvbench` — без предупреждений в наших файлах.
- Компилятора в песочнице нет: сборка и тесты только через `security-meshcore/tools/remote.sh <argv…>` из каталога `/home/agent/work/repos/experiments` (рабочий каталог оболочки сбрасывается — каждая команда начинается с `cd /home/agent/work/repos/experiments &&`). Плата на `/dev/ttyACM0` в этой задаче не перепрошивается.
- Секрет и код сети стенда (`~/security-meshcore-stand.txt` на videoRed) не читать, не печатать, не коммитить.
- Коммит один, заголовок начинается с `[MESHCORE]`, без push.

## Review Focus

- Перезапуск с ключом «на охране» и нарушенным охранным шлейфом: в ЦО уходят R409 и тревога 130, в каком бы порядке входы ни дали первое устойчивое значение.
- Самоперезапуск каждые 10 минут при отказе радио: одинаковые 409 не копятся в очереди (правило «повтор недоставленного состояния не ставится» из `EventQueue::push`).
- Ключ на входе EOL/EOL2 в состоянии обрыва или замыкания при старте: события 409 нет, раздел не на охране, 371/372 выдаются как раньше.
- `--arm-input` при файле настроек, где в том же разделе уже есть другой `arm_key`: отказ до обращения к порту, с понятным текстом.
- `state` на ненастроенном приборе: `arm` — пустой массив, ответ не ломается.

---

### Task 1: состояние ключа после перезапуска, `arm` в `state`, экран, ключи `smcfg.py`

**Files:**
- Modify: `firmware/lib/proto/src/inputs.h`, `firmware/lib/proto/src/inputs.cpp`
- Modify: `firmware/lib/proto/src/object_core.h`, `firmware/lib/proto/src/object_core.cpp`
- Modify: `firmware/src/object/main.cpp`, `firmware/src/object/ui.h`, `firmware/src/object/ui.cpp`
- Modify: `tools/smcfg.py`
- Test: `firmware/test/test_inputs/test_main.cpp`, `firmware/test/test_object_core/test_main.cpp`, `tools/tests/test_smcfg.py`
- Docs: `docs/protocol.md`, `docs/stand.md`, `docs/sc-check.md`, `docs/acceptance-stage1.md`, `README.md` (только там, где описаны `state`, `set-object`, ключ взятия/снятия, экран, число тестов)

**Interfaces:**
- Consumes: `Inputs::armed(uint8_t part) const`, `Inputs::commit` (ветка `key`), `ObjectCore::inputState`, `UiView`, `cmd_set_object`, `default_cfg` — как есть в коде.
- Produces:
  - `bool ObjectCore::armed(uint8_t part) const` — то же, что `Inputs::armed`.
  - поле `arm` в ответе `state`: массив по входам `arm_key` в порядке входов, элемент `{"input": N, "part": P, "armed": true|false}`, `N` — номер входа 1…7; нет ключей или прибор не настроен — `[]`.
  - `UiView::keys` (`uint8_t`, число входов `arm_key`) и `UiView::keys_armed` (`uint8_t`, сколько из их разделов на охране).
  - `smcfg.py set-object … [--arm-input N --arm-level high|low]`.

- [ ] **Step 1: падающие тесты `test_inputs`**

Переписать `test_arm_key_first_value_armed_silent` в `test_arm_key_first_value_reported` и добавить остальные; существующие тесты с ключом поправить под новый счёт событий (первое значение ключа теперь событие).

```cpp
void test_arm_key_first_value_reported() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 3);
  Inputs in(f.cfg, f.rec);
  TEST_ASSERT_FALSE(in.armed(3));            // ключ ещё не дал значения
  settle(in, 1, NO_ALM, 0);
  TEST_ASSERT_TRUE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 3, 9);  // после перезапуска: взят
}

void test_arm_key_first_value_disarmed_reported() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_NORM, 0);
  TEST_ASSERT_FALSE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 409, 3, 9);    // после перезапуска: снят
  settle(in, 1, NO_NORM, 5000);              // то же значение — без повтора
  TEST_ASSERT_EQUAL(1, f.rec.n);
}

void test_arm_key_nc_high_level_is_armed() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NC, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, 3300, 0);                    // высокий уровень
  TEST_ASSERT_TRUE(in.armed(3));
  f.rec.expect(0, QUAL_RESTORE, 409, 3, 9);
  settle(in, 1, 0, 1000);                    // низкий уровень
  TEST_ASSERT_FALSE(in.armed(3));
  f.rec.expect(1, QUAL_EVENT, 409, 3, 9);
}

// Перезапуск «на охране» с нарушенным охранным шлейфом: оба порядка первого значения.
void test_start_armed_with_violated_zone_key_first() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, NO_ALM, 0);
  settle(in, 0, NO_ALM, 0);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 1, 9);
  f.rec.expect(1, QUAL_EVENT, 130, 1, 2);
}

void test_start_armed_with_violated_zone_zone_first() {
  Fix f;
  f.cfg[0] = mk(Purpose::Burglary, Contact::NO, 2, 1);
  f.cfg[1] = mk(Purpose::ArmKey, Contact::NO, 9, 1);
  Inputs in(f.cfg, f.rec);
  settle(in, 0, NO_ALM, 0);
  TEST_ASSERT_EQUAL(0, f.rec.n);
  settle(in, 1, NO_ALM, 0);
  TEST_ASSERT_EQUAL(2, f.rec.n);
  f.rec.expect(0, QUAL_RESTORE, 409, 1, 9);
  f.rec.expect(1, QUAL_EVENT, 130, 1, 2);
}

// Ключ на EOL2 в обрыве при старте: 371, события 409 нет, раздел не на охране.
void test_arm_key_open_at_start_no_arm_event() {
  Fix f;
  f.cfg[1] = mk(Purpose::ArmKey, Contact::EOL2, 9, 3);
  Inputs in(f.cfg, f.rec);
  settle(in, 1, 3300, 0);
  TEST_ASSERT_FALSE(in.armed(3));
  TEST_ASSERT_EQUAL(1, f.rec.n);
  f.rec.expect(0, QUAL_EVENT, 371, 3, 9);
}
```

Имена помощников (`mk`, `settle`, `Fix`, `rec.expect`, `NO_ALM`, `NO_NORM`) — как в файле; если подпись `mk` или `expect` отличается, следовать файлу.

- [ ] **Step 2: запустить, убедиться в падении**

Run: `cd /home/agent/work/repos/experiments && security-meshcore/tools/remote.sh pio test -e native -f test_inputs`
Expected: FAIL — `test_arm_key_first_value_reported` и соседние (ожидалось 1 событие, получено 0).

- [ ] **Step 3: `Inputs::commit` — первое значение ключа выдаёт событие**

В ветке `key`: событие 409 выдаётся при первом значении взят/снят (`!known`) и при каждой смене; остальное (в том числе вызов `arm()` при взятии) без изменений. Поле `key_known` и комментарии в `inputs.h` привести в соответствие.

- [ ] **Step 4: тест `test_object_core` — перезапуски не копят одинаковые 409**

Добавить тест: прибор с входом `arm_key`, ключ «на охране», событие R409 в очереди не подтверждено; новый `ObjectCore` над тем же хранилищем (перезапуск, как в соседних тестах файла) снова получает первое значение ключа «на охране» — число событий 409 в очереди остаётся 1. Имя: `test_arm_state_after_restart_not_duplicated_while_undelivered`. Отдельная проверка в том же или соседнем тесте: `core.armed(part)` возвращает `true` после взятия и `false` для раздела с ключом до его первого значения, `true` для раздела без ключа.

- [ ] **Step 5: `bool ObjectCore::armed(uint8_t part) const`**

Передаёт вызов в `Inputs::armed`. Запустить `pio test -e native -f test_object_core -f test_inputs` — PASS.

- [ ] **Step 6: `state` и экран (`firmware/src/object`)**

- `fillState`: поле `arm` по форме из Interfaces; на ненастроенном приборе (`core == nullptr`) — пустой массив. Проверить, что ответ `state` с семью ключами помещается в буфер ответа `cfgproto` (если размер задан константой — показать расчёт в отчёте).
- `UiView`: `keys`, `keys_armed`; `view()` заполняет их по `cfg.in[i].purpose == ArmKey` и `core->armed(cfg.in[i].part)`.
- `Ui::compose`: в верхней строке справа (строка `y = 0`, правый край 128, шаг знака 6): ключей нет — ничего; один ключ — «взят» или «снят»; несколько — «взят K/N», где K — `keys_armed`, N — `keys`. Текст не должен налезать на «объект 9999» (66 точек слева).
- Комментарий-описание экрана в `ui.h` дополнить.

- [ ] **Step 7: падающие тесты `tools/tests/test_smcfg.py`**

```python
def test_set_object_arm_high_sets_key_nc(device):
    # --arm-input 3 --arm-level high без --config
    # в отправленном cfg: inputs[2].purpose == "arm_key", inputs[2].contact == "nc",
    # zone и part входа — как в default_cfg (3 и 1), остальные входы "off"

def test_set_object_arm_low_sets_key_no(device):
    # --arm-level low → contact == "no"

def test_set_object_arm_applies_over_config_file(device, tmp_path):
    # файл настроек: вход 3 purpose "burglary", zone 77, part 2;
    # после --arm-input 3 --arm-level high: purpose "arm_key", contact "nc", zone 77, part 2

def test_set_object_arm_flags_need_each_other(device, capsys):
    # только --arm-input или только --arm-level → код возврата не 0, в порт ничего не отправлено

def test_set_object_arm_conflicts_with_other_key_in_partition(device, tmp_path, capsys):
    # файл: вход 1 arm_key part 1; --arm-input 3 (part 1) → отказ с текстом про второй ключ
    # в разделе, в порт ничего не отправлено

def test_set_object_arm_input_out_of_range(device, capsys):
    # --arm-input 0 и --arm-input 8 → отказ
```

Тела — по образцу `test_set_object_sends_expected_json` и `test_set_object_with_config_file` (та же фикстура `device`).

Run: `cd /home/agent/work/repos/experiments && security-meshcore/tools/remote.sh python -m pytest ../tools/tests -q`
Expected: FAIL — неизвестные аргументы `--arm-input`.

- [ ] **Step 8: ключи `--arm-input`, `--arm-level` в `smcfg.py set-object`**

`--arm-input N` (1…7), `--arm-level high|low`; задаются только вместе. Применяются к `cfg` после чтения файла или `default_cfg`: у входа N `purpose` = `"arm_key"`, `contact` = `"nc"` для `high`, `"no"` для `low`; остальные поля входа не трогаются. Если после этого в одном разделе больше одного `arm_key` — отказ без обращения к порту. Файл с неверной формой `inputs` (не список из 7 объектов) — отказ с понятным текстом, без трассировки. Справка ключей говорит: high — на охране при разомкнутом контакте (высокий уровень), low — при замкнутом на GND; без ключей — как в файле настроек, по умолчанию всегда под охраной.

Run: тот же pytest. Expected: PASS, все тесты.

- [ ] **Step 9: документы**

- `docs/protocol.md`: ответ `state` — поле `arm`; раздел о входах — таблица трёх режимов охраны (как в проекте), событие 409 после перезапуска, пример `set-object --arm-input 3 --arm-level high`.
- `docs/stand.md`: команда с `--arm-input`, что показывает `state` и экран; ручная проверка перемычкой (вход-ключ на GND: «взят»/«снят», события 409 в `sc_sim.py`) — в список «ожидает человека».
- `docs/sc-check.md`: пункт для проверки с ЦО — код 409 (взятие R, снятие E) отображается в ЦО как взятие и снятие объекта; после перезапуска прибора приходит текущее состояние.
- `docs/acceptance-stage1.md`: число тестов, строка о режимах охраны (проверено нативными тестами; на плате перемычкой — не проверено).
- `README.md`: если упоминаются ключ или `state` — привести в соответствие.

- [ ] **Step 10: полная проверка**

Run: `cd /home/agent/work/repos/experiments && security-meshcore/tools/remote.sh pio test -e native` — все тесты PASS (было 227, станет больше).
Run: `… remote.sh pio run -e object -e base -e base_selftest -e kvbench` — SUCCESS, без предупреждений в наших файлах.
Run: `… remote.sh python -m pytest ../tools/tests -q` — PASS.

- [ ] **Step 11: коммит**

```bash
cd /home/agent/work/repos/experiments && git add security-meshcore && git commit -m "[MESHCORE] Охрана: режимы из конфигуратора, состояние ключа после перезапуска, state и экран"
```
