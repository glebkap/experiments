// Модель настроек объектового прибора (ObjectCfg), валидация и перевод ошибок протокола.
// Границы и правила совпадают с firmware/lib/proto/src/cfgproto.cpp и inputs.cpp.

export const INPUT_COUNT = 12;
export const LEGACY_INPUT_COUNT = 7;

export const INPUT_PINS = [
  { idx: 0,  num: 1,  gpio: 4,  header: "J3-15" },
  { idx: 1,  num: 2,  gpio: 6,  header: "J3-17" },
  { idx: 2,  num: 3,  gpio: 33, header: "J2-12" },
  { idx: 3,  num: 4,  gpio: 47, header: "J2-13" },
  { idx: 4,  num: 5,  gpio: 48, header: "J2-14" },
  { idx: 5,  num: 6,  gpio: 3,  header: "J3-14" },
  { idx: 6,  num: 7,  gpio: 38, header: "J3-11" },
  { idx: 7,  num: 8,  gpio: 39, header: "J3-10" },
  { idx: 8,  num: 9,  gpio: 40, header: "J3-9" },
  { idx: 9,  num: 10, gpio: 41, header: "J3-8" },
  { idx: 10, num: 11, gpio: 42, header: "J3-7" },
  { idx: 11, num: 12, gpio: 44, header: "J2-5" },
];

export const PURPOSES = [
  { id: "off", label: "Выключен" },
  { id: "burglary", label: "Охранный (130)" },
  { id: "panic", label: "Тревожная кнопка (120)" },
  { id: "fire", label: "Пожар (110)" },
  { id: "tamper", label: "Тампер (137)" },
  { id: "aux24", label: "24ч тревога (150)" },
  { id: "leak", label: "Протечка (154)" },
  { id: "ac_loss", label: "Пропадание 220В (301)" },
  { id: "arm_key", label: "Ключ охраны (409)" },
  { id: "custom", label: "Свой код CID" },
];

export const CONTACTS = [
  { id: "nc", label: "Норм. замкнутый (NC)", analogOnly: false },
  { id: "no", label: "Норм. разомкнутый (NO)", analogOnly: false },
];

const PURPOSE_SET = new Set(PURPOSES.map((p) => p.id));
const CONTACT_SET = new Set(CONTACTS.map((c) => c.id));

export function defaultInput(idx) {
  return {
    purpose: "off",
    contact: "nc",
    zone: idx + 1,
    part: 1,
    debounce_ms: 300,
    restore: true,
    min_s: 30,
    code: 0,
  };
}

export function defaultCfg(object = 1, base_id = 1) {
  return {
    object,
    base_id,
    test_min: 30,
    retries: 4,
    batt_mv: 3500,
    screen_s: 60,
    inputs: Array.from({ length: INPUT_COUNT }, (_, i) => defaultInput(i)),
  };
}

export function cloneCfg(cfg) {
  let src = Array.isArray(cfg.inputs) ? cfg.inputs : [];
  // Если подключили прибор с прежней прошивкой на 14 входов, пропускаем исключённые GPIO15/16 (индексы 2 и 3).
  if (src.length === 14) {
    src = [...src.slice(0, 2), ...src.slice(4)];
  }
  const inputs = Array.from({ length: INPUT_COUNT }, (_, i) =>
    src[i] ? { ...src[i] } : defaultInput(i)
  );
  return {
    object: cfg.object,
    base_id: cfg.base_id ?? 1,
    test_min: cfg.test_min,
    retries: cfg.retries,
    batt_mv: cfg.batt_mv,
    screen_s: cfg.screen_s,
    inputs,
  };
}

export function parseStrictInt(raw) {
  const s = String(raw ?? "").trim();
  if (!/^-?\d+$/.test(s)) return NaN;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : NaN;
}

function intInRange(v, min, max) {
  return Number.isInteger(v) && v >= min && v <= max;
}

export function validateCfg(cfg) {
  if (!cfg || typeof cfg !== "object") return { ok: false, error: "Нет объекта настроек." };
  if (!intInRange(cfg.object, 1, 9999)) {
    return { ok: false, field: "object", error: "Номер объекта должен быть от 1 до 9999." };
  }
  if (!intInRange(cfg.base_id ?? 1, 0, 255)) {
    return { ok: false, field: "base_id", error: "ID базовой станции должен быть от 0 до 255." };
  }
  if (!intInRange(cfg.test_min, 1, 1440)) {
    return { ok: false, field: "test_min", error: "Период теста — от 1 до 1440 минут." };
  }
  if (!intInRange(cfg.retries, 1, 8)) {
    return { ok: false, field: "retries", error: "Число быстрых повторов — от 1 до 8." };
  }
  if (!intInRange(cfg.batt_mv, 0, 10000)) {
    return { ok: false, field: "batt_mv", error: "Порог батареи — от 0 до 10000 мВ (0 — выкл.)." };
  }
  if (!intInRange(cfg.screen_s, 0, 65535)) {
    return { ok: false, field: "screen_s", error: "Время экрана — от 0 до 65535 с." };
  }
  if (!Array.isArray(cfg.inputs) || cfg.inputs.length !== INPUT_COUNT) {
    return { ok: false, field: "inputs", error: `Ожидается ровно ${INPUT_COUNT} входов.` };
  }

  const armParts = new Map();
  for (let i = 0; i < INPUT_COUNT; i++) {
    const inp = cfg.inputs[i];
    const num = i + 1;
    if (!inp || typeof inp !== "object") {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: неверные данные.` };
    }
    if (!PURPOSE_SET.has(inp.purpose)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: неизвестное назначение.` };
    }
    if (!CONTACT_SET.has(inp.contact)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: неизвестный тип контакта.` };
    }
    if (inp.purpose === "off") {
      // Прошивка проверяет типы полей даже у выключенных входов (cfgproto.cpp:parseInput).
      if (
        !intInRange(inp.zone, 0, 65535) ||
        !intInRange(inp.part, 0, 255) ||
        !intInRange(inp.debounce_ms, 0, 65535) ||
        typeof inp.restore !== "boolean" ||
        !intInRange(inp.min_s, 0, 65535) ||
        (inp.code !== undefined && !intInRange(inp.code, 0, 65535))
      ) {
        return { ok: false, field: `input_${num}`, error: `Вход ${num}: неверные типы полей выключенного входа.` };
      }
      continue;
    }

    if (!intInRange(inp.zone, 1, 999)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: зона должна быть от 1 до 999.` };
    }
    if (!intInRange(inp.part, 0, 99)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: раздел должен быть от 0 до 99.` };
    }
    if (!intInRange(inp.debounce_ms, 50, 5000)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: антидребезг — от 50 до 5000 мс.` };
    }
    if (typeof inp.restore !== "boolean") {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: restore должен быть true/false.` };
    }
    if (!intInRange(inp.min_s, 0, 3600)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: мин. интервал — от 0 до 3600 с.` };
    }
    if (inp.purpose === "custom" && !intInRange(inp.code, 100, 999)) {
      return { ok: false, field: `input_${num}`, error: `Вход ${num}: свой код CID должен быть от 100 до 999.` };
    }
    if (inp.purpose === "arm_key") {
      if (armParts.has(inp.part)) {
        const first = armParts.get(inp.part);
        return {
          ok: false,
          field: `input_${num}`,
          error: `В разделе ${inp.part} не может быть двух ключей охраны (входы ${first} и ${num}).`,
        };
      }
      armParts.set(inp.part, num);
    }
  }

  return { ok: true };
}

/**
 * Определяет упрощённый режим охраны для быстрого переключателя:
 * - always: нет входов arm_key
 * - high: один arm_key с контактом nc (высокий уровень = под охраной)
 * - low: один arm_key с контактом no (низкий уровень / GND = под охраной)
 * - custom: несколько ключей или контакт eol/eol2
 */
export function detectArmMode(cfg) {
  const keys = [];
  for (let i = 0; i < cfg.inputs.length; i++) {
    if (cfg.inputs[i].purpose === "arm_key") {
      keys.push({ idx: i, input: i + 1, contact: cfg.inputs[i].contact, part: cfg.inputs[i].part });
    }
  }
  if (keys.length === 0) return { mode: "always", input: 3 };
  if (keys.length === 1 && keys[0].contact === "nc") {
    return { mode: "high", input: keys[0].input, part: keys[0].part };
  }
  if (keys.length === 1 && keys[0].contact === "no") {
    return { mode: "low", input: keys[0].input, part: keys[0].part };
  }
  return { mode: "custom", input: keys[0].input, keys };
}

/**
 * Применяет выбранный режим охраны к копии cfg.
 * mode: "always" | "high" | "low", inputNum: 1..7.
 */
export function applyArmMode(cfg, mode, inputNum = 3) {
  const next = cloneCfg(cfg);
  for (let i = 0; i < next.inputs.length; i++) {
    if (next.inputs[i].purpose === "arm_key") {
      next.inputs[i].purpose = "off";
    }
  }
  if (mode === "high" || mode === "low") {
    const idx = inputNum - 1;
    if (idx < 0 || idx >= INPUT_COUNT) {
      throw new Error("номер входа-ключа 1…7");
    }
    next.inputs[idx].purpose = "arm_key";
    next.inputs[idx].contact = mode === "high" ? "nc" : "no";
  }
  return next;
}

export function validateBaseProvision({ baseId, rr, line }) {
  if (!intInRange(baseId, 0, 255)) {
    return { ok: false, field: "base_id", error: "ID базовой станции должен быть от 0 до 255." };
  }
  if (!intInRange(rr, 0, 99)) {
    return { ok: false, field: "rr", error: "Номер приёмника RR должен быть от 0 до 99." };
  }
  if (!intInRange(line, 0, 9)) {
    return { ok: false, field: "line", error: "Номер линии L должен быть от 0 до 9." };
  }
  return { ok: true };
}

export function loopLabel(state) {
  switch (state) {
    case "normal": return "норма";
    case "alarm": return "ТРЕВОГА";
    case "open": return "ОБРЫВ";
    case "short": return "КЗ";
    default: return state || "—";
  }
}

export function explainError(err, reply = {}) {
  if (!err) return "Неизвестная ошибка прибора.";
  if (err === "queue_not_empty") {
    const n = reply.queued ?? "?";
    return (
      `В очереди прибора есть ${n} недоставленных событий от прежнего номера объекта или прежней сети. ` +
      `Дождитесь доставки (очередь = 0) либо повторите запись с очисткой очереди.`
    );
  }
  if (err === "not_empty") {
    return (
      "Во flash базового прибора осталась очередь событий от прежней настройки. " +
      "Базовый настраивается только на чистой плате — прошейте его с полной очисткой flash."
    );
  }
  if (err === "provisioned") return "Базовый прибор уже настроен. Для перенастройки сотрите и прошейте плату заново.";
  if (err === "bad_net") return "Неверный код сети или код сети не соответствует секретному ключу.";
  if (err === "bad_secret") return "Неверный секретный ключ сети (проверьте опечатки).";
  if (err === "empty") return "Прибор ещё не настроен.";
  if (err === "store") return "Ошибка записи во flash-память прибора.";
  if (err === "unknown_cmd") return "Команда не подходит для прошивки на этой плате (проверьте роль: объектовый / базовый).";
  if (err === "too_long") return "Запрос слишком длинный.";
  if (err === "bad_json") return "Неверный формат запроса.";
  if (err.startsWith("bad_cfg:")) {
    const field = err.slice("bad_cfg:".length);
    return `Прибор отклонил настройку (${field}). Проверьте значения полей.`;
  }
  return `Ошибка прибора: ${err}`;
}
