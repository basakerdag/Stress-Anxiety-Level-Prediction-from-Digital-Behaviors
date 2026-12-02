export const MODEL_MODE = 'api';
export const MODEL_API_URL = 'http://127.0.0.1:8000';

// stress_model.py içindeki CES ve personal_lr özellikleri için arayüz meta verileri
const FEATURE_META = {
  // CES (günlük) özellikleri
  unlock_min: { section: 'Ekran & Kullanım', unit: 'dk', min: 0, max: 960, step: 15, showHours: true },
  unlock_count: { section: 'Ekran & Kullanım', unit: 'kez', min: 0, max: 300, step: 5 },
  night_unlock_count: { section: 'Uyku & Gece', unit: 'kez', min: 0, max: 60, step: 1 },
  sleep_h: { section: 'Uyku & Gece', unit: 'sa', min: 0, max: 14, step: 0.5 },
  still_min: { section: 'Hareket & Konum', unit: 'dk', min: 0, max: 1440, step: 30, showHours: true },
  moving_min: { section: 'Hareket & Konum', unit: 'dk', min: 0, max: 600, step: 15, showHours: true },
  vehicle_min: { section: 'Hareket & Konum', unit: 'dk', min: 0, max: 480, step: 10, showHours: true },
  moving_frac: { section: 'Hareket & Konum', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  steps: { section: 'Hareket & Konum', unit: 'adım', min: 0, max: 25000, step: 500 },
  loc_dist_km: { section: 'Hareket & Konum', unit: 'km', min: 0, max: 100, step: 1 },
  loc_visits: { section: 'Hareket & Konum', unit: 'yer', min: 0, max: 20, step: 1 },
  conv_min: { section: 'Sosyal & Ortam', unit: 'dk', min: 0, max: 480, step: 10, showHours: true },
  conv_count: { section: 'Sosyal & Ortam', unit: 'kez', min: 0, max: 100, step: 2 },
  voice_ratio: { section: 'Sosyal & Ortam', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  noise_amp: { section: 'Sosyal & Ortam', unit: 'seviye', min: 0, max: null, step: null },
  light_mean: { section: 'Sosyal & Ortam', unit: 'lux', min: 0, max: null, step: null },
  calls: { section: 'Sosyal & Ortam', unit: 'arama', min: 0, max: 40, step: 1 },
  sms: { section: 'Sosyal & Ortam', unit: 'mesaj', min: 0, max: 100, step: 2 },

  // personal_lr (24 sa / 3 sa) özellikleri
  locked_min_24h: { section: 'Ekran & Kullanım', unit: 'dk', min: 0, max: 1440, step: 30, showHours: true },
  unlock_count_24h: { section: 'Ekran & Kullanım', unit: 'kez', min: 0, max: 300, step: 5 },
  night_unlock_count_24h: { section: 'Uyku & Gece', unit: 'kez', min: 0, max: 60, step: 1 },
  sleep_proxy_h_24h: { section: 'Uyku & Gece', unit: 'sa', min: 0, max: 14, step: 0.5 },
  dark_min_24h: { section: 'Uyku & Gece', unit: 'dk', min: 0, max: 1440, step: 30, showHours: true },
  charge_min_24h: { section: 'Ekran & Kullanım', unit: 'dk', min: 0, max: 1440, step: 30, showHours: true },
  act_moving_frac_24h: { section: 'Hareket & Konum', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  aud_voice_frac_24h: { section: 'Sosyal & Ortam', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  aud_noise_frac_24h: { section: 'Sosyal & Ortam', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  conv_min_24h: { section: 'Sosyal & Ortam', unit: 'dk', min: 0, max: 480, step: 10, showHours: true },
  conv_count_24h: { section: 'Sosyal & Ortam', unit: 'kez', min: 0, max: 100, step: 2 },
  locked_min_3h: { section: 'Son 3 Saat', unit: 'dk', min: 0, max: 180, step: 5, showHours: true },
  unlock_count_3h: { section: 'Son 3 Saat', unit: 'kez', min: 0, max: 80, step: 1 },
  act_moving_frac_3h: { section: 'Son 3 Saat', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  aud_voice_frac_3h: { section: 'Son 3 Saat', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  aud_noise_frac_3h: { section: 'Son 3 Saat', unit: 'oran', min: 0, max: 1, step: 0.05, isRatio: true },
  conv_min_3h: { section: 'Son 3 Saat', unit: 'dk', min: 0, max: 180, step: 5, showHours: true },
};

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

const roundNice = (v, step) => {
  if (!Number.isFinite(v)) return 0;
  const decimals = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  return Number(v.toFixed(decimals));
};

function buildFieldSpec(raw) {
  const meta = FEATURE_META[raw.id] || {};
  const typical = Number.isFinite(raw.typical) ? raw.typical : 0;
  const spread = Number.isFinite(raw.spread) && raw.spread > 0 ? raw.spread : Math.max(Math.abs(typical) * 0.25, 1);

  const isRatio = meta.isRatio || (typical >= 0 && typical <= 1 && spread <= 0.5 && !meta.unit);
  const min = meta.min ?? 0;

  let max = meta.max;
  if (max == null) {
    max = isRatio ? 1 : Math.max(Math.ceil(typical + 3 * spread), 10);
  } else if (!isRatio) {
    max = Math.max(max, Math.ceil(typical + 2.5 * spread));
  }

  let step = meta.step;
  if (step == null) {
    const range = max - min;
    if (isRatio || range <= 2) step = 0.05;
    else if (range <= 20) step = 0.5;
    else if (range <= 100) step = 1;
    else if (range <= 500) step = 5;
    else if (range <= 2000) step = 15;
    else step = Math.max(10, Math.round(range / 50));
  }

  return {
    key: raw.id,
    label: raw.label || raw.id,
    unit: meta.unit ?? (isRatio ? 'oran' : ''),
    section: meta.section || 'Diğer Özellikler',
    min,
    max,
    step,
    typical: roundNice(typical, step),
    spread: roundNice(spread, step),
    showHours: Boolean(meta.showHours),
    isRatio,
  };
}

export function buildPresetsFromFields(fields) {
  const normal = {};
  const calm = {};
  const busy = {};

  // Sakin günde artması beklenen vs azalması beklenen özellik ipuçları
  const higherIsCalmer = new Set([
    'sleep_h', 'sleep_proxy_h_24h', 'steps', 'moving_min', 'moving_frac',
    'act_moving_frac_24h', 'act_moving_frac_3h', 'loc_dist_km', 'conv_min',
    'conv_min_24h', 'conv_count', 'conv_count_24h', 'voice_ratio', 'aud_voice_frac_24h',
  ]);
  const higherIsBusier = new Set([
    'unlock_min', 'unlock_count', 'unlock_count_24h', 'night_unlock_count',
    'night_unlock_count_24h', 'still_min', 'aud_noise_frac_24h', 'noise_amp',
  ]);

  for (const f of fields) {
    normal[f.key] = roundNice(clamp(f.typical, f.min, f.max), f.step);

    if (higherIsCalmer.has(f.key)) {
      calm[f.key] = roundNice(clamp(f.typical + 0.8 * f.spread, f.min, f.max), f.step);
      busy[f.key] = roundNice(clamp(f.typical - 1.1 * f.spread, f.min, f.max), f.step);
    } else if (higherIsBusier.has(f.key)) {
      calm[f.key] = roundNice(clamp(f.typical - 0.8 * f.spread, f.min, f.max), f.step);
      busy[f.key] = roundNice(clamp(f.typical + 1.2 * f.spread, f.min, f.max), f.step);
    } else {
      calm[f.key] = normal[f.key];
      busy[f.key] = normal[f.key];
    }
  }

  return {
    'Tipik gün (Normal)': normal,
    'Sakin gün': calm,
    'Yoğun / Sınav günü': busy,
  };
}

export async function fetchModelMetadata() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const [healthRes, featRes] = await Promise.all([
      fetch(`${MODEL_API_URL}/health`, { signal: controller.signal }),
      fetch(`${MODEL_API_URL}/features`, { signal: controller.signal }),
    ]);
    if (!healthRes.ok) throw new Error(`/health HTTP ${healthRes.status}`);
    if (!featRes.ok) throw new Error(`/features HTTP ${featRes.status}`);

    const health = await healthRes.json();
    const rawFeatures = await featRes.json();
    if (!Array.isArray(rawFeatures) || rawFeatures.length === 0) {
      throw new Error('Modelden özellik listesi alınamadı.');
    }

    const fields = rawFeatures.map(buildFieldSpec);
    const defaults = {};
    for (const f of fields) defaults[f.key] = f.typical;

    return {
      modelName: health.model || 'bilinmiyor',
      fields,
      defaults,
      presets: buildPresetsFromFields(fields),
    };
  } finally {
    clearTimeout(timeout);
  }
}

export async function predictFromModel(values, context = {}, baseline = null) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    const payload = {
      features: {
        ...values,
        hour: Number.isFinite(context.hour) ? context.hour : new Date().getHours(),
        is_weekend: context.is_weekend ? 1 : 0,
      },
      baseline,
    };

    const response = await fetch(`${MODEL_API_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`Tahmin sunucusu HTTP ${response.status} döndürdü.`);
    }

    const data = await response.json();
    if (!Number.isFinite(data.score) || data.score < 0 || data.score > 100) {
      throw new Error('Geçersiz stres skoru alındı (0-100 aralığında bekleniyordu).');
    }

    const factors = Array.isArray(data.factors)
      ? data.factors
          .filter(f => typeof f.feature === 'string' && Number.isFinite(f.contribution))
          .map(f => ({
            key: f.feature,
            label: f.label || f.feature,
            score: Number(f.contribution),
            share: Number.isFinite(f.share) ? Number(f.share) : 0,
            direction: f.direction || (f.contribution >= 0 ? 'artırıyor' : 'azaltıyor'),
          }))
      : [];

    return {
      stress: Math.round(data.score),
      baseScore: Number.isFinite(data.base_score) ? Math.round(data.base_score) : null,
      anxiety: null, // Model sadece stres tahmini için eğitilmiştir
      level: data.level || '',
      message: data.message || '',
      note: data.note || '',
      factors,
      source: 'MODEL_API',
    };
  } finally {
    clearTimeout(timeout);
  }
}