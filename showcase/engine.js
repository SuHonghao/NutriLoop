/* NutriLoop Showcase · Exact Client-Side Port of core/nrv_validator.py & core/nutrition_explainer.py */
(function (global) {
  'use strict';

  const NAMES = { energy_row: '能量', protein_row: '蛋白质', sodium_row: '钠' };
  const LABELS = ['energy_row', 'protein_row', 'sodium_row'];
  const UNITS = { energy_row: 'kJ', protein_row: 'g', sodium_row: 'mg' };
  // GB 28050 Appendix A Reference Values
  const NRV = { energy_row: 8400, protein_row: 60, sodium_row: 2000 };
  const BASES = ['100g', '100mL', 'serving'];
  const DELTA_LIMIT = 2;
  const NOTICE = '能量、蛋白质和钠三项读数不能用于判断过敏风险或疾病适宜性。';

  const KJ_SET = new Set(['kj', '千焦']);
  const KCAL_SET = new Set(['kcal', '千卡']);
  const G_SET = new Set(['g', '克']);
  const MG_SET = new Set(['mg', '毫克']);

  // Exact ROUND_HALF_UP integer rounding using scaled BigInt arithmetic to avoid float drift
  function parseScaledBigInt(numStr, scaleDigits) {
    const clean = String(numStr).trim();
    const m = clean.match(/^(\d+)(?:\.(\d+))?$/);
    if (!m) return null;
    const intPart = m[1];
    const fracPart = (m[2] || '').padEnd(scaleDigits, '0').slice(0, scaleDigits);
    return BigInt(intPart + fracPart);
  }

  function divRoundHalfUp(numeratorBig, denominatorBig) {
    const q = numeratorBig / denominatorBig;
    const r = numeratorBig % denominatorBig;
    return (r * 2n >= denominatorBig) ? Number(q + 1n) : Number(q);
  }

  function theoreticalNRV(valueScaled1e6, label) {
    // valueScaled1e6 is value * 1_000_000n; NRV% = RoundHalfUp(value * 100 / NRV[label])
    const num = valueScaled1e6 * 100n;
    const den = BigInt(NRV[label]) * 1000000n;
    return divRoundHalfUp(num, den);
  }

  function formatScaled1e6(valBig) {
    const intPart = valBig / 1000000n;
    const fracPart = String(valBig % 1000000n).padStart(6, '0').replace(/0+$/, '');
    return fracPart ? `${intPart}.${fracPart}` : `${intPart}`;
  }

  function formatDisplayPortion(exactFloat) {
    if (exactFloat === 0) return '0';
    const abs = Math.abs(exactFloat);
    const decimals = abs < 0.01 ? 5 : 3;
    const factor = Math.pow(10, decimals);
    const rounded = Math.round((exactFloat + Number.EPSILON) * factor) / factor;
    return String(rounded);
  }

  function compactUnit(u) {
    return String(u || '').replace(/\s+/g, '').toLowerCase();
  }

  function parseRowText(rawText, label) {
    let s = String(rawText || '').normalize('NFKC').trim();
    // Remove whitespace between CJK characters without merging adjacent numbers
    s = s.replace(/([\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])/g, '$1');

    let amount = null;
    let unit = null;
    let percent = null;
    let named = null;

    const pctMatch = s.match(/(?<![0-9.])([0-9]{1,10})\s*%\s*$/);
    if (pctMatch) {
      percent = parseInt(pctMatch[1], 10);
      s = s.slice(0, pctMatch.index).replace(/\+\s*$/, '').replace(/^[\s,:;|、/]+|[\s,:;|、/]+$/g, '');
    }
    if (s.includes('%')) {
      return { amount: null, unit: null, percent: null, named: null, ambiguous: true };
    }

    for (const title of Object.values(NAMES)) {
      if (s.startsWith(title)) {
        named = title;
        s = s.slice(title.length).replace(/^[\s,:;|、/]+|[\s,:;|、/]+$/g, '');
        break;
      }
    }

    if (!named) {
      const prefix = s.match(/^[\u4e00-\u9fffA-Za-z]{1,16}(?=[\s:,|]*[0-9])/);
      if (prefix) {
        named = prefix[0];
        s = s.slice(prefix[0].length).replace(/^[\s,:;|、/]+|[\s,:;|、/]+$/g, '');
      }
    }

    const pairRe = /^([0-9]{1,12}(?:\.[0-9]{1,10})?)\s*([a-zA-Z\u4e00-\u9fff](?:\s*[a-zA-Z\u4e00-\u9fff]){0,8})$/;
    const numOnlyRe = /^[0-9]{1,12}(?:\.[0-9]{1,10})?$/;
    const unitOnlyRe = /^[a-zA-Z\u4e00-\u9fff ]{1,12}$/;

    const pair = s.match(pairRe);
    if (pair) {
      amount = pair[1];
      unit = pair[2];
    } else if (numOnlyRe.test(s)) {
      amount = s;
    } else if (unitOnlyRe.test(s)) {
      unit = s;
    } else if (label === 'energy_row' && s) {
      const tokenRe = /([0-9]{1,12}(?:\.[0-9]{1,10})?)\s*([a-zA-Z\u4e00-\u9fff](?:\s*[a-zA-Z\u4e00-\u9fff]){0,8})/g;
      const tokens = [...s.matchAll(tokenRe)];
      const stripped = s.replace(tokenRe, '').replace(/[\s,:;|、/()]/g, '');
      if (tokens.length === 2 && !stripped) {
        let [a, b] = tokens;
        if (KCAL_SET.has(compactUnit(a[2]))) [a, b] = [b, a];
        if (KJ_SET.has(compactUnit(a[2])) && KCAL_SET.has(compactUnit(b[2]))) {
          return { amount: a[1], unit: a[2], percent, named, ambiguous: false };
        }
      }
      return { amount: null, unit: null, percent, named, ambiguous: true };
    } else if (s) {
      return { amount: null, unit: null, percent, named, ambiguous: true };
    }

    return { amount, unit, percent, named, ambiguous: false };
  }

  function normalizeAmount(label, amount, rawUnit) {
    if (amount === null || rawUnit === null) {
      return { scaled: null, fromKcal: false, sodiumG: false };
    }
    const u = compactUnit(rawUnit);
    const baseScaled = parseScaledBigInt(amount, 6);
    if (baseScaled === null) return { scaled: null, fromKcal: false, sodiumG: false };

    if (label === 'energy_row') {
      if (KJ_SET.has(u)) return { scaled: baseScaled, fromKcal: false, sodiumG: false };
      if (KCAL_SET.has(u)) {
        // kcal * 4.184
        return { scaled: (baseScaled * 4184n) / 1000n, fromKcal: true, sodiumG: false };
      }
    }
    if (label === 'protein_row' && G_SET.has(u)) {
      return { scaled: baseScaled, fromKcal: false, sodiumG: false };
    }
    if (label === 'sodium_row') {
      if (MG_SET.has(u)) return { scaled: baseScaled, fromKcal: false, sodiumG: false };
      if (G_SET.has(u)) return { scaled: baseScaled * 1000n, fromKcal: false, sodiumG: true };
    }
    return { scaled: null, fromKcal: false, sodiumG: false };
  }

  function isConfident(val, threshold) {
    return typeof val === 'number' && Number.isFinite(val) && val >= threshold && val <= 1;
  }

  function validateOne(label, group, basis, thresholds, useDelta) {
    const row = group.length === 1 ? group[0] : {};
    const confirmed = row.confirmed === true;
    const text = String(row.text || '');
    const parsed = parseRowText(text, label);
    const norm = normalizeAmount(label, parsed.amount, parsed.unit);
    const calculated = norm.scaled !== null ? theoreticalNRV(norm.scaled, label) : null;
    const delta = (calculated !== null && parsed.percent !== null)
      ? Math.abs(calculated - parsed.percent)
      : null;

    const info = {
      row_label: label,
      name: NAMES[label],
      text,
      basis,
      bbox: row.bbox || null,
      det_conf: row.det_conf ?? null,
      rec_conf: row.rec_conf ?? null,
      confirmed,
      raw_value: parsed.amount,
      raw_unit: parsed.unit,
      value: norm.scaled !== null ? formatScaled1e6(norm.scaled) : null,
      value_scaled: norm.scaled,
      unit: norm.scaled !== null ? UNITS[label] : null,
      percent: parsed.percent,
      unit_ok: norm.scaled !== null && (!norm.sodiumG || confirmed),
      calculated,
      is_converted_from_kcal: norm.fromKcal,
      is_converted_from_g: norm.sodiumG,
      delta,
      count: group.length,
      status: 'RED',
      codes: [],
      reasons: []
    };

    const flag = (code, reason) => {
      info.codes.push(code);
      info.reasons.push(reason);
    };

    if (!BASES.includes(basis)) {
      flag('basis', '请核对表头计量基准和对应列');
    }
    if (group.length === 0) {
      flag('missing', `缺少${NAMES[label]}行，请从整图补录或重拍`);
    } else if (group.length > 1) {
      flag('duplicate', `${NAMES[label]}有多个框，请对照整图确认唯一一行`);
    } else if (parsed.ambiguous) {
      flag('ambiguous', '读数格式或列对应不明，请核对单列含量与百分比');
      if (parsed.percent === null) flag('missing_percent', '缺少明确的 NRV 百分比');
    } else {
      if (parsed.amount === null) flag('missing_value', '缺少含量');
      if (parsed.unit === null) flag('missing_unit', '缺少单位');
      if (parsed.percent === null) flag('missing_percent', '缺少 NRV 百分比');
    }

    if (info.codes.length > 0) return info;

    if (parsed.named && parsed.named !== NAMES[label]) {
      flag('name_mismatch', `识别的行名与${NAMES[label]}框不符，请核对原图`);
    }
    if (norm.scaled === null) {
      flag('unit_mismatch', `${NAMES[label]}的单位无法可靠换算为 ${UNITS[label]}`);
    }
    if (norm.sodiumG && !confirmed) {
      flag('sodium_g', '钠的单位读为克，可能漏读毫克中的“毫”或 mg 的 m，请核对原图');
    }
    if (!confirmed) {
      if (!isConfident(row.det_conf, thresholds.det)) {
        flag('low_det', '检测置信度缺失或偏低');
      }
      if (!isConfident(row.rec_conf, thresholds.rec)) {
        flag('low_rec', '识别置信度缺失或偏低');
      }
      if (row.user_error || row.reported_error || ['wrong', 'incorrect', 'error', '有误'].includes(row.user_verdict)) {
        flag('user_error', '用户已报错，请对照图片核实');
      }
    }
    if (row.label_suspect || ['label_suspect', 'label_issue'].includes(row.user_verdict)) {
      flag('label_suspect', '标签疑点，暂停整表解读');
    }
    if (norm.scaled === 0n && parsed.percent !== 0) {
      flag('zero', '含量为零，但印制的百分比非零');
    }
    if (useDelta && delta !== null && delta > DELTA_LIMIT) {
      flag('delta', `计算为 ${calculated}%，与印制的 ${parsed.percent}% 相差 ${delta} 个百分点`);
    }

    info.status = info.codes.length > 0 ? 'YELLOW' : 'GREEN';
    return info;
  }

  function validate(rows, basis, thresholds = { det: 0.5, rec: 0.7 }, useDelta = true) {
    const groups = { energy_row: [], protein_row: [], sodium_row: [] };
    for (const r of rows || []) {
      if (groups[r.row_label]) groups[r.row_label].push(r);
    }
    const out = {};
    for (const k of LABELS) {
      out[k] = validateOne(k, groups[k], basis, thresholds, useDelta);
    }
    return out;
  }

  // Exact regex guard mirroring core/nutrition_explainer.py::_guard
  function guardCloudResponse(candidateObj, values) {
    if (!candidateObj || typeof candidateObj.text !== 'string') {
      return { text: null, reason: 'invalid_json' };
    }
    const text = candidateObj.text.trim();
    if (text.length === 0 || text.length > 120 || /\d\s+\d/.test(text)) {
      return { text: null, reason: 'unsafe_response' };
    }
    let s = text.normalize('NFKC').replace(/\s+/g, '');
    s = s.replace(/^(?:本次摄入|本次食用量|按本次食用量|本次),?/, '');
    s = s.replace(/[。;]+$/, '');
    const parts = s.split(/[。;、]|,(?=能量|蛋白质|钠)/).filter(Boolean);
    if (parts.length < 1 || parts.length > 3) {
      return { text: null, reason: 'unsafe_response' };
    }
    const seen = new Set();
    const aliases = { kJ: '(?:kJ|千焦)', g: '(?:g|克)', mg: '(?:mg|毫克)' };
    for (const part of parts) {
      const key = LABELS.find((k) => part.startsWith(NAMES[k]));
      if (!key || seen.has(key)) return { text: null, reason: 'unsafe_response' };
      seen.add(key);
      const item = values[key];
      const escapedVal = item.value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const amountPat = `${escapedVal}${aliases[item.unit]}`;
      const ratioPat = `占(?:${NAMES[key]})?(?:营养素参考值|参考值|NRV)的?${item.percent}%`;
      const fullRe = new RegExp(`^${NAMES[key]}(?:${amountPat}(?:,?${ratioPat})?|${ratioPat})$`);
      if (!fullRe.test(part)) {
        return { text: null, reason: 'unsafe_response' };
      }
    }
    return { text, reason: null };
  }

  function explain(checks, opts) {
    const {
      basis = '100g',
      servingSize = null,
      servingUnit = 'g',
      portion = 50,
      focus = null,
      solid = true,
      cloudMode = 'local' // 'local' | 'cloud_ok' | 'cloud_tamper' | 'cloud_timeout'
    } = opts || {};

    const blocked = LABELS.filter((k) => !checks[k] || checks[k].status !== 'GREEN');
    if (blocked.length > 0 || !BASES.includes(basis)) {
      return {
        ok: false,
        status: 409,
        blocked,
        detail: `409 Conflict：还有项目需要核实（${blocked.map((k) => NAMES[k]).join('、')}），已阻断解读与云端请求`
      };
    }

    const portionNum = Number(portion);
    if (!Number.isFinite(portionNum) || portionNum <= 0 || portionNum > 100000) {
      return { ok: false, status: 422, blocked: [], detail: '食用量必须是大于 0 且不超过 100000 的有效数字' };
    }

    const denom = basis === 'serving' ? Number(servingSize || 100) : 100;
    const portionUnit = basis === 'serving' ? servingUnit : (basis === '100mL' ? 'mL' : 'g');
    const portionScaled = parseScaledBigInt(portionNum.toFixed(4).replace(/\.?0+$/, ''), 6);
    const denomScaled = parseScaledBigInt(denom.toFixed(4).replace(/\.?0+$/, ''), 6);

    const values = {};
    for (const k of LABELS) {
      const readingScaled = checks[k].value_scaled; // * 1e6
      const exactFloat = (Number(readingScaled) / 1e6) * portionNum / denom;
      // Exact percent from unrounded product: reading * portion * 100 / (denom * NRV)
      const num = readingScaled * portionScaled * 100n;
      const den = denomScaled * BigInt(NRV[k]) * 1000000n;
      const pct = divRoundHalfUp(num, den);
      values[k] = {
        value: formatDisplayPortion(exactFloat),
        unit: UNITS[k],
        percent: pct
      };
    }

    let proteinNote = null;
    if (solid && basis === '100g') {
      const p100 = Number(checks.protein_row.value_scaled) / 1e6;
      if (p100 >= 12) {
        proteinNote = '按每 100 g 固体食品计，达到高蛋白质的含量门槛（GB 28050 附录 C ≥ 12 g/100 g）。';
      } else if (p100 >= 6) {
        proteinNote = '按每 100 g 固体食品计，达到蛋白质来源的含量门槛（GB 28050 附录 C ≥ 6 g/100 g）。';
      }
    }

    const order = [...LABELS].sort((a, b) => (NAMES[a] === focus ? -1 : NAMES[b] === focus ? 1 : 0));
    const localText = '本次摄入' + order.map(
      (k) => `${NAMES[k]}${values[k].value}${UNITS[k]}，占参考值${values[k].percent}%`
    ).join('。') + '。';

    if (cloudMode === 'local') {
      return {
        ok: true,
        source: 'local',
        text: localText,
        protein_note: proteinNote,
        notice: NOTICE,
        values,
        portion: String(portionNum),
        portion_unit: portionUnit,
        reason: 'not_configured',
        guard_detail: '默认演示库模式：不发送图片或原文，直接由本地 Decimal 算术生成确定性解读。'
      };
    }

    if (cloudMode === 'cloud_timeout') {
      return {
        ok: true,
        source: 'local',
        text: localText,
        protein_note: proteinNote,
        notice: NOTICE,
        values,
        portion: String(portionNum),
        portion_unit: portionUnit,
        reason: 'timeout',
        timed_out: true,
        guard_detail: '触发 _bounded_call 3.0s 硬超时熔断（timeout）→ 已丢弃迟到响应并无缝回退本地计算说明。'
      };
    }

    if (cloudMode === 'cloud_tamper') {
      const fakeCloud = {
        text: `本次摄入钠999mg，占参考值50%，建议高血压人群谨慎食用。`
      };
      const checked = guardCloudResponse(fakeCloud, values);
      return {
        ok: true,
        source: 'local',
        text: localText,
        protein_note: proteinNote,
        notice: NOTICE,
        values,
        portion: String(portionNum),
        portion_unit: portionUnit,
        reason: checked.reason,
        tampered_sample: fakeCloud.text,
        guard_detail: `_guard 拦截成功（${checked.reason}）：检测到云端虚构数值与越界健康建议「${fakeCloud.text}」，已强制回退本地模板！`
      };
    }

    // cloud_ok
    const validCloud = {
      text: '本次摄入' + order.map(
        (k) => `${NAMES[k]}${values[k].value}${UNITS[k]}，占营养素参考值的${values[k].percent}%`
      ).join('；') + '。'
    };
    const checked = guardCloudResponse(validCloud, values);
    return {
      ok: true,
      source: checked.text ? 'cloud' : 'local',
      text: checked.text || localText,
      protein_note: proteinNote,
      notice: NOTICE,
      values,
      portion: String(portionNum),
      portion_unit: portionUnit,
      reason: checked.reason,
      guard_detail: '_guard 逐句正则校验通过：云端润色短句中所有营养素名、数值、单位、百分比与本地计算 100% 一致。'
    };
  }

  global.NutriEngine = {
    NAMES,
    LABELS,
    UNITS,
    NRV,
    DELTA_LIMIT,
    NOTICE,
    validate,
    explain,
    guardCloudResponse
  };
})(window);
