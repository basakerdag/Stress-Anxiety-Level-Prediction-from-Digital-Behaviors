import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  SafeAreaView,
  View,
  Text,
  ScrollView,
  Pressable,
  StatusBar,
  TextInput,
  Platform,
  Alert,
  ActivityIndicator,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { Ionicons } from '@expo/vector-icons';
import { fetchModelMetadata, predictFromModel, MODEL_API_URL } from './src/modelAdapter';

const light = {
  bg: '#F5F7FC', card: '#FFFFFF', ink: '#18243C', sub: '#64708A', border: '#E4E8F2',
  accent: '#6C63F5', accentSoft: '#EFEEFF', green: '#24A57C', amber: '#E6951E', red: '#E25568',
  errBg: '#FFF1F3', errBorder: '#F7C1C9',
};
const dark = {
  bg: '#101626', card: '#1B2538', ink: '#F1F4FF', sub: '#A0AEC5', border: '#303B50',
  accent: '#9D95FF', accentSoft: '#302E55', green: '#51D2A8', amber: '#F8BC5D', red: '#FF8795',
  errBg: '#3A1D26', errBorder: '#6E2E3E',
};

const scoreColor = (n, c) => (n < 40 ? c.green : n < 60 ? c.amber : c.red);
const fallbackLevel = n => (n < 40 ? 'normalin altında' : n < 60 ? 'normal civarında' : 'normalin üstünde');

const screens = [
  { key: 'Home', label: 'Özet', icon: 'home-outline' },
  { key: 'Behavior', label: 'Girdiler', icon: 'options-outline' },
  { key: 'Analysis', label: 'Analiz', icon: 'analytics-outline' },
  { key: 'History', label: 'Geçmiş', icon: 'time-outline' },
];

const formatVal = (v, step = 1) => {
  if (!Number.isFinite(v)) return '0';
  if (step < 0.1) return Number(v).toFixed(2);
  if (step < 1) return Number(v).toFixed(1);
  return String(Math.round(v));
};

const formatDisplay = f => v => {
  const base = `${formatVal(v, f.step)}${f.unit ? ` ${f.unit}` : ''}`;
  if (f.showHours) return `${base} (${(v / 60).toFixed(1)} sa)`;
  if (f.isRatio) return `%${Math.round(v * 100)}`;
  return base;
};

// Cümle içinde parantez karmaşası olmadan sade birim gösterimi
const formatInline = (f, v) => {
  if (f.showHours) return v >= 60 ? `${(v / 60).toFixed(1)} sa` : `${Math.round(v)} dk`;
  if (f.isRatio) return `%${Math.round(v * 100)}`;
  return `${formatVal(v, f.step)}${f.unit ? ` ${f.unit}` : ''}`;
};

// Her SHAP özelliği için insan tarafından okunabilir minik açıklama cümlesi üretir
const explainFactor = (f, fieldMap, snapValues, snapContext) => {
  const pct = Math.round((f.share || 0) * 100);
  const isUp = f.score >= 0;
  const effectWord = isUp ? 'artırdı' : 'azalttı';

  if (pct < 1) {
    return `${f.label}, mevcut tahmini belirgin düzeyde etkilemedi (<%1).`;
  }

  if (f.key === 'is_weekend') {
    const dayText = snapContext?.is_weekend ? 'Hafta sonu' : 'Hafta içi';
    return `${dayText} bağlamı, stres tahminini %${pct} oranında ${effectWord}.`;
  }

  if (f.key === 'hour') {
    const h = snapContext?.hour;
    if (Number.isFinite(h)) {
      return `Günün saati (${String(h).padStart(2, '0')}:00), stres tahminini %${pct} oranında ${effectWord}.`;
    }
    return `Günün saati, stres tahminini %${pct} oranında ${effectWord}.`;
  }

  const field = fieldMap[f.key];
  const cur = snapValues?.[f.key];

  if (field && Number.isFinite(cur)) {
    const diff = cur - field.typical;
    const tol = Math.max((field.spread || 0) * 0.15, (field.step || 1) * 0.5);
    const curStr = formatInline(field, cur);
    const typStr = formatInline(field, field.typical);

    if (diff > tol) {
      return `${f.label} normalin üzerinde (${curStr}; tipik ${typStr}) olduğu için stres tahminini %${pct} oranında ${effectWord}.`;
    }
    if (diff < -tol) {
      return `${f.label} normalin altında (${curStr}; tipik ${typStr}) kaldığı için stres tahminini %${pct} oranında ${effectWord}.`;
    }
    return `${f.label} normale yakın (${curStr}) seyretti; modele katkısı %${pct} (${isUp ? 'artırıcı' : 'azaltıcı'}).`;
  }

  return `${f.label}, mevcut stres tahminini %${pct} oranında ${effectWord}.`;
};

// Kartın üstündeki genel XAI özet cümlesini oluşturur
const buildXaiSummary = factors => {
  if (!Array.isArray(factors) || factors.length === 0) return '';
  const up = factors.filter(f => f.score > 0 && Math.round((f.share || 0) * 100) >= 1);
  const down = factors.filter(f => f.score < 0 && Math.round((f.share || 0) * 100) >= 1);

  const parts = [];
  if (up.length > 0) {
    const topUp = up[0];
    const p1 = Math.round((topUp.share || 0) * 100);
    if (up.length > 1 && Math.round((up[1].share || 0) * 100) >= 10) {
      const p2 = Math.round((up[1].share || 0) * 100);
      parts.push(`Skoru en çok yukarı çeken etkenler ${topUp.label} (%${p1}) ve ${up[1].label} (%${p2}) oldu.`);
    } else {
      parts.push(`Skoru en çok yukarı çeken etken ${topUp.label} (%${p1}) oldu.`);
    }
  }
  if (down.length > 0) {
    const topDown = down[0];
    const pDown = Math.round((topDown.share || 0) * 100);
    parts.push(`Buna karşılık ${topDown.label} (%${pDown}) skoru aşağı çekerek dengeleyici etki gösterdi.`);
  }
  return parts.join(' ');
};

export default function App() {
  const [theme, setTheme] = useState('light');
  const [tab, setTab] = useState('Home');
  const [modelInfo, setModelInfo] = useState(null);
  const [loadingMeta, setLoadingMeta] = useState(true);
  const [errorMsg, setErrorMsg] = useState('');

  const [values, setValues] = useState({});
  const [drafts, setDrafts] = useState({});
  const [context, setContext] = useState({
    hour: new Date().getHours(),
    is_weekend: [0, 6].includes(new Date().getDay()),
  });

  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [ready, setReady] = useState(false);
  const [running, setRunning] = useState(false);

  const c = theme === 'dark' ? dark : light;

  const fieldMap = useMemo(
    () => Object.fromEntries((modelInfo?.fields || []).map(f => [f.key, f])),
    [modelInfo]
  );

  const loadBackend = useCallback(async () => {
    setLoadingMeta(true);
    setErrorMsg('');
    try {
      const meta = await fetchModelMetadata();
      setModelInfo(meta);
      setValues(prev => {
        const next = { ...meta.defaults };
        for (const f of meta.fields) {
          if (Number.isFinite(prev[f.key])) next[f.key] = prev[f.key];
        }
        return next;
      });
    } catch (e) {
      setErrorMsg(
        `API sunucusuna (${MODEL_API_URL}) bağlanılamadı: ${e.message || e}. ` +
        `stress_project klasöründe uvicorn api.main:app --port 8000 komutunun çalıştığından emin ol.`
      );
    } finally {
      setLoadingMeta(false);
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const raw = await AsyncStorage.getItem('mindpulse.api.v2');
        if (raw) {
          const x = JSON.parse(raw);
          if (x.values) setValues(x.values);
          if (Array.isArray(x.history)) setHistory(x.history);
          if (x.theme) setTheme(x.theme);
          if (x.result) setResult(x.result);
        }
      } catch (e) {}
      finally {
        setReady(true);
      }
    })();
  }, []);

  useEffect(() => {
    if (ready) loadBackend();
  }, [ready, loadBackend]);

  useEffect(() => {
    if (ready) {
      AsyncStorage.setItem('mindpulse.api.v2', JSON.stringify({ values, history, theme, result })).catch(() => {});
    }
  }, [ready, values, history, theme, result]);

  const sections = useMemo(() => {
    if (!modelInfo) return [];
    const seen = [];
    for (const f of modelInfo.fields) {
      if (!seen.includes(f.section)) seen.push(f.section);
    }
    return seen;
  }, [modelInfo]);

  const change = (key, val) => {
    setValues(v => ({ ...v, [key]: val }));
  };

  const applyPreset = presetValues => {
    setDrafts({});
    setValues({ ...presetValues });
  };

  const run = async () => {
    if (running || !modelInfo) return;
    setRunning(true);
    setErrorMsg('');
    try {
      const r = await predictFromModel(values, context);
      const enriched = {
        ...r,
        inputValues: { ...values },
        inputContext: { ...context },
      };
      setResult(enriched);
      setHistory(h => [
        {
          id: String(Date.now()),
          date: new Date().toLocaleString('tr-TR'),
          stress: r.stress,
          level: r.level || fallbackLevel(r.stress),
          model: modelInfo.modelName,
          values: { ...values },
        },
        ...h,
      ].slice(0, 40));
      setTab('Analysis');
    } catch (e) {
      setErrorMsg(`Tahmin alınamadı: ${e.message || e}`);
    } finally {
      setRunning(false);
    }
  };

  const clearHistory = () => {
    if (Platform.OS === 'web') {
      if (window.confirm('Kaydedilmiş analiz geçmişini temizlemek istiyor musun?')) {
        setHistory([]);
      }
      return;
    }
    Alert.alert('Geçmişi temizle?', 'Yerel olarak kaydedilen analizler silinecek.', [
      { text: 'İptal', style: 'cancel' },
      { text: 'Temizle', style: 'destructive', onPress: () => setHistory([]) },
    ]);
  };

  const card = (children, style = {}, key = undefined) => (
    <View
      key={key}
      style={{ backgroundColor: c.card, borderColor: c.border, borderWidth: 1, borderRadius: 20, padding: 18, marginBottom: 14, ...style }}
    >
      {children}
    </View>
  );

  const title = (s, sub) => (
    <View style={{ marginBottom: 18 }}>
      <Text style={{ fontSize: 26, fontWeight: '800', color: c.ink, letterSpacing: -0.5 }}>{s}</Text>
      {sub ? <Text style={{ color: c.sub, marginTop: 5, fontSize: 13, lineHeight: 20 }}>{sub}</Text> : null}
    </View>
  );

  const pill = (s, active, onPress) => (
    <Pressable
      key={s}
      onPress={onPress}
      style={{
        paddingHorizontal: 14, paddingVertical: 9, borderRadius: 22,
        backgroundColor: active ? c.accent : c.card,
        borderWidth: 1, borderColor: active ? c.accent : c.border,
        marginRight: 8, marginBottom: 8,
      }}
    >
      <Text style={{ color: active ? '#fff' : c.ink, fontWeight: '600', fontSize: 12 }}>{s}</Text>
    </Pressable>
  );

  const bar = (value, max, color) => (
    <View style={{ height: 9, backgroundColor: c.border, borderRadius: 8, overflow: 'hidden', flex: 1 }}>
      <View
        style={{
          width: `${Math.min(100, Math.max(0, (value / (max || 1)) * 100))}%`,
          height: 9,
          backgroundColor: color || c.accent,
          borderRadius: 8,
        }}
      />
    </View>
  );

  const scoreRing = (n, labelText, lvl) => (
    <View style={{ alignItems: 'center' }}>
      <View
        style={{
          width: 146, height: 146, borderRadius: 73, borderWidth: 12,
          borderColor: scoreColor(n, c), alignItems: 'center', justifyContent: 'center',
          backgroundColor: c.card,
        }}
      >
        <Text style={{ fontSize: 42, fontWeight: '800', color: c.ink }}>{n}</Text>
        <Text style={{ fontSize: 11, color: c.sub }}>/ 100</Text>
      </View>
      <Text style={{ fontWeight: '800', fontSize: 16, color: c.ink, marginTop: 12 }}>{labelText}</Text>
      <Text style={{ color: scoreColor(n, c), fontWeight: '700', marginTop: 4, textTransform: 'capitalize' }}>
        {lvl || fallbackLevel(n)}
      </Text>
    </View>
  );

  const button = (text, onPress, outline = false, disabled = false) => (
    <Pressable
      onPress={disabled ? undefined : onPress}
      style={{
        backgroundColor: outline ? c.card : c.accent,
        borderColor: c.accent, borderWidth: 1, padding: 14, borderRadius: 14,
        alignItems: 'center', marginTop: 8, opacity: disabled ? 0.6 : 1,
      }}
    >
      <Text style={{ color: outline ? c.accent : '#fff', fontWeight: '800' }}>{text}</Text>
    </Pressable>
  );

  const renderConnectionBanner = () => {
    if (loadingMeta) {
      return card(
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
          <ActivityIndicator color={c.accent} />
          <Text style={{ color: c.ink, fontWeight: '600' }}>Model API bağlantısı kontrol ediliyor...</Text>
        </View>
      );
    }
    if (errorMsg) {
      return card(
        <>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
            <Ionicons name="alert-circle-outline" size={20} color={c.red} />
            <Text style={{ color: c.red, fontWeight: '800' }}>Bağlantı / Tahmin Hatası</Text>
          </View>
          <Text style={{ color: c.ink, marginTop: 8, fontSize: 13, lineHeight: 19 }}>{errorMsg}</Text>
          {button('API Bağlantısını Yenile', loadBackend, true)}
        </>,
        { backgroundColor: c.errBg, borderColor: c.errBorder }
      );
    }
    if (modelInfo) {
      return card(
        <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
            <View style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: c.green }} />
            <Text style={{ color: c.ink, fontWeight: '700', fontSize: 13 }}>
              Model bağlı: {modelInfo.modelName} ({modelInfo.fields.length} özellik)
            </Text>
          </View>
          <Text style={{ color: c.sub, fontSize: 11 }}>{MODEL_API_URL}</Text>
        </View>
      );
    }
    return null;
  };

  const renderHome = () => {
    const highlightFields = (modelInfo?.fields || []).filter(f =>
      ['unlock_min', 'sleep_h', 'steps', 'sleep_proxy_h_24h', 'locked_min_24h', 'unlock_count_24h'].includes(f.key)
    ).slice(0, 3);

    return (
      <>
        {title('MindPulse Web Paneli', 'Eğitilmiş stres modeline doğrudan bağlı canlı tahmin arayüzü.')}
        {renderConnectionBanner()}
        {card(
          <>
            <Text style={{ fontSize: 12, fontWeight: '800', color: c.accent, marginBottom: 14 }}>SON STRES TAHMİNİ</Text>
            {result ? (
              <>
                {scoreRing(result.stress, 'Stres Düzeyi', result.level)}
                {result.message ? (
                  <Text style={{ textAlign: 'center', color: c.ink, fontSize: 13, lineHeight: 20, marginTop: 14 }}>
                    {result.message}
                  </Text>
                ) : null}
                <Text style={{ textAlign: 'center', color: c.sub, fontSize: 11, marginTop: 8 }}>
                  {result.note || 'Skor kişinin kendi normaline göredir, tıbbi tanı değildir.'}
                </Text>
              </>
            ) : (
              <View style={{ alignItems: 'center', paddingVertical: 18 }}>
                <Text style={{ color: c.sub, textAlign: 'center', marginBottom: 10 }}>
                  Henüz model çalıştırılmadı. Girdiler sekmesinden değerleri ayarlayıp tahmin alabilirsin.
                </Text>
                {button('Değerleri Ayarla →', () => setTab('Behavior'))}
              </View>
            )}
          </>
        )}

        {highlightFields.length > 0 && card(
          <>
            <Text style={{ fontSize: 16, fontWeight: '800', color: c.ink }}>Mevcut Girdi Özeti</Text>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginTop: 16, gap: 8 }}>
              {highlightFields.map(f => (
                <View key={f.key} style={{ alignItems: 'center', flex: 1 }}>
                  <Text style={{ fontSize: 16, fontWeight: '800', color: c.accent }}>
                    {formatDisplay(f)(values[f.key] ?? f.typical)}
                  </Text>
                  <Text style={{ fontSize: 11, color: c.sub, marginTop: 4, textAlign: 'center' }}>{f.label}</Text>
                </View>
              ))}
            </View>
          </>
        )}

        {card(
          <>
            <Text style={{ fontWeight: '800', color: c.ink }}>Tema</Text>
            <View style={{ flexDirection: 'row', marginTop: 12 }}>
              {pill('☀️ Açık', theme === 'light', () => setTheme('light'))}
              {pill('🌙 Koyu', theme === 'dark', () => setTheme('dark'))}
            </View>
          </>
        )}
      </>
    );
  };

  const renderBehavior = () => {
    if (!modelInfo) {
      return (
        <>
          {title('Davranış Girdileri', 'Model özellikleri yükleniyor...')}
          {renderConnectionBanner()}
        </>
      );
    }

    return (
      <>
        {title('Davranış Girdileri', 'Değerleri +/- butonlarıyla veya kutuya doğrudan yazarak ayarla ve modele gönder.')}
        {renderConnectionBanner()}

        <View style={{ flexDirection: 'row', flexWrap: 'wrap', marginBottom: 8 }}>
          {Object.entries(modelInfo.presets).map(([name, vals]) =>
            pill(name, false, () => applyPreset(vals))
          )}
        </View>

        {card(
          <>
            <Text style={{ fontSize: 15, fontWeight: '800', color: c.ink, marginBottom: 12 }}>Bağlam (Opsiyonel)</Text>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
              <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
                <Text style={{ color: c.sub, fontSize: 13 }}>Gün tipi:</Text>
                {pill('Hafta içi', !context.is_weekend, () => setContext(x => ({ ...x, is_weekend: false })))}
                {pill('Hafta sonu', context.is_weekend, () => setContext(x => ({ ...x, is_weekend: true })))}
              </View>
              <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
                <Text style={{ color: c.sub, fontSize: 13 }}>Saat (0-23):</Text>
                <TextInput
                  value={String(context.hour)}
                  keyboardType="numeric"
                  onChangeText={t => {
                    const n = parseInt(t, 10);
                    setContext(x => ({ ...x, hour: Number.isFinite(n) ? Math.max(0, Math.min(23, n)) : 0 }));
                  }}
                  style={{
                    width: 58, paddingHorizontal: 10, paddingVertical: 6, borderRadius: 10,
                    borderWidth: 1, borderColor: c.border, color: c.ink, textAlign: 'center', fontWeight: '700',
                  }}
                />
              </View>
            </View>
          </>
        )}

        {sections.map(section =>
          card(
            <>
              <Text style={{ fontSize: 17, fontWeight: '800', color: c.ink, marginBottom: 16 }}>{section}</Text>
              {modelInfo.fields.filter(f => f.section === section).map(f => {
                const cur = Number.isFinite(values[f.key]) ? values[f.key] : f.typical;
                const inputText = drafts[f.key] !== undefined ? drafts[f.key] : formatVal(cur, f.step);

                return (
                  <View key={f.key} style={{ marginBottom: 18 }}>
                    <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                      <View style={{ flex: 1 }}>
                        <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700' }}>{f.label}</Text>
                        <Text style={{ color: c.sub, fontSize: 11, marginTop: 2 }}>
                          Normal: {formatDisplay(f)(f.typical)}
                        </Text>
                      </View>
                      <Text style={{ color: c.accent, fontSize: 13, fontWeight: '800' }}>
                        {formatDisplay(f)(cur)}
                      </Text>
                    </View>

                    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
                      <Pressable
                        onPress={() => {
                          setDrafts(d => { const n = { ...d }; delete n[f.key]; return n; });
                          change(f.key, Math.max(f.min, Number((cur - f.step).toFixed(2))));
                        }}
                        style={{ backgroundColor: c.accentSoft, width: 36, height: 36, borderRadius: 10, alignItems: 'center', justifyContent: 'center' }}
                      >
                        <Ionicons name="remove" size={18} color={c.accent} />
                      </Pressable>

                      {bar(cur - f.min, f.max - f.min)}

                      <Pressable
                        onPress={() => {
                          setDrafts(d => { const n = { ...d }; delete n[f.key]; return n; });
                          change(f.key, Math.min(f.max, Number((cur + f.step).toFixed(2))));
                        }}
                        style={{ backgroundColor: c.accentSoft, width: 36, height: 36, borderRadius: 10, alignItems: 'center', justifyContent: 'center' }}
                      >
                        <Ionicons name="add" size={18} color={c.accent} />
                      </Pressable>

                      <TextInput
                        value={inputText}
                        keyboardType="numeric"
                        onChangeText={t => {
                          const clean = t.replace(',', '.');
                          setDrafts(d => ({ ...d, [f.key]: clean }));
                          if (/^-?\d+(\.\d+)?$/.test(clean)) {
                            const parsed = Number(clean);
                            if (Number.isFinite(parsed)) {
                              change(f.key, Math.max(f.min, Math.min(f.max, parsed)));
                            }
                          }
                        }}
                        onBlur={() => {
                          setDrafts(d => { const n = { ...d }; delete n[f.key]; return n; });
                        }}
                        style={{
                          width: 78, height: 36, paddingHorizontal: 8, borderRadius: 10,
                          borderWidth: 1, borderColor: c.border, color: c.ink,
                          backgroundColor: c.bg, textAlign: 'center', fontWeight: '700', fontSize: 13,
                        }}
                      />
                    </View>
                  </View>
                );
              })}
            </>,
            {},
            section
          )
        )}

        {button(running ? 'Model hesaplıyor...' : 'Model ile Analiz Et →', run, false, running)}
      </>
    );
  };

  const renderAnalysis = () => {
    if (!result) {
      return (
        <>
          {title('Model Analizi', 'Henüz tahmin çalıştırılmadı.')}
          {card(
            <View style={{ alignItems: 'center', paddingVertical: 24 }}>
              <Text style={{ color: c.sub, marginBottom: 12 }}>Önce girdi değerlerini belirleyip modeli çalıştır.</Text>
              {button('Girdilere Git', () => setTab('Behavior'))}
            </View>
          )}
        </>
      );
    }

    const maxAbs = Math.max(...result.factors.map(f => Math.abs(f.score)), 0.05);
    const snapValues = result.inputValues || values;
    const snapContext = result.inputContext || context;
    const xaiSummary = buildXaiSummary(result.factors);

    return (
      <>
        {title('Model Analizi', 'Açıklanabilir Yapay Zeka (XAI) katmanıyla doğrusal SHAP analizi.')}
        {renderConnectionBanner()}

        {card(
          <>
            {scoreRing(result.stress, 'Stres Skoru', result.level)}
            {result.baseScore !== null && (
              <Text style={{ textAlign: 'center', color: c.sub, fontSize: 12, marginTop: 8 }}>
                Baz skor: {result.baseScore} / 100
              </Text>
            )}
            {result.message ? (
              <View style={{ backgroundColor: c.accentSoft, borderRadius: 14, padding: 14, marginTop: 14 }}>
                <Text style={{ color: c.ink, fontSize: 13, lineHeight: 20, fontWeight: '600' }}>{result.message}</Text>
              </View>
            ) : null}
            <Text style={{ textAlign: 'center', color: c.sub, fontSize: 11, marginTop: 10 }}>
              {result.note}
            </Text>
          </>
        )}

        {card(
          <>
            <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
              <Text style={{ fontSize: 17, fontWeight: '800', color: c.ink }}>Özellik Katkıları (Doğrusal SHAP)</Text>
              <View style={{ backgroundColor: c.accentSoft, paddingHorizontal: 10, paddingVertical: 4, borderRadius: 12 }}>
                <Text style={{ color: c.accent, fontSize: 11, fontWeight: '800' }}>XAI Katmanı</Text>
              </View>
            </View>
            <Text style={{ color: c.sub, fontSize: 12, marginTop: 5, marginBottom: 14, lineHeight: 18 }}>
              Kara kutu tahmini yerine, hangi davranışın skoru neden ve yüzde kaç etkilediğini gösterir. Kırmızı artırıcı, yeşil dengeleyici etkidir.
            </Text>

            {xaiSummary ? (
              <View
                style={{
                  backgroundColor: c.bg,
                  borderLeftWidth: 3,
                  borderLeftColor: c.accent,
                  borderRadius: 12,
                  padding: 12,
                  marginBottom: 18,
                }}
              >
                <Text style={{ color: c.accent, fontSize: 11, fontWeight: '800', marginBottom: 4 }}>
                  NEDEN BU SKOR ÇIKTI?
                </Text>
                <Text style={{ color: c.ink, fontSize: 13, lineHeight: 19 }}>{xaiSummary}</Text>
              </View>
            ) : null}

            {result.factors.slice(0, 10).map(f => {
              const isUp = f.score >= 0;
              const pct = Math.round((f.share || 0) * 100);
              const sentence = explainFactor(f, fieldMap, snapValues, snapContext);

              return (
                <View
                  key={f.key}
                  style={{
                    marginBottom: 16,
                    paddingBottom: 14,
                    borderBottomWidth: 1,
                    borderBottomColor: c.border,
                  }}
                >
                  <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, gap: 8 }}>
                    <Text style={{ color: c.ink, fontSize: 13, fontWeight: '700', flex: 1 }}>{f.label}</Text>
                    <Text style={{ color: isUp ? c.red : c.green, fontWeight: '800', fontSize: 12 }}>
                      {isUp ? '+' : ''}{f.score.toFixed(3)} ({pct}%)
                    </Text>
                  </View>
                  {bar(Math.abs(f.score), maxAbs, isUp ? c.red : c.green)}
                  <Text style={{ color: c.sub, fontSize: 12, lineHeight: 17, marginTop: 7 }}>
                    {sentence}
                  </Text>
                </View>
              );
            })}
          </>
        )}

        {card(
          <>
            <Text style={{ fontSize: 16, fontWeight: '800', color: c.ink }}>Çalışan Model Hattı</Text>
            {[
              '1 · Kişi-merkezli Z-skoru normalizasyonu (popülasyon / kişisel baz)',
              '2 · MinMaxScaler ölçeklendirme',
              '3 · Lojistik Regresyon tahmini',
              '4 · Tam doğrusal SHAP log-odds açıklama katmanı (XAI)',
            ].map((step, i) => (
              <View key={step} style={{ paddingVertical: 10, borderBottomWidth: i === 3 ? 0 : 1, borderBottomColor: c.border, flexDirection: 'row', alignItems: 'center', gap: 9 }}>
                <Ionicons name="checkmark-circle-outline" size={18} color={c.accent} />
                <Text style={{ color: c.ink, fontSize: 13, flex: 1 }}>{step}</Text>
              </View>
            ))}
          </>
        )}

        {button('Girdileri Düzenle', () => setTab('Behavior'), true)}
      </>
    );
  };

  const renderHistory = () => (
    <>
      {title('Geçmiş', 'Model API üzerinden yapılan kayıtlı analizlerin.')}
      {history.length === 0 ? (
        card(
          <View style={{ alignItems: 'center', paddingVertical: 32 }}>
            <Ionicons name="time-outline" size={44} color={c.accent} />
            <Text style={{ color: c.ink, fontWeight: '800', marginTop: 12 }}>Henüz kayıt yok</Text>
            {button('İlk Analizi Başlat', () => setTab('Behavior'))}
          </View>
        )
      ) : (
        <>
          {card(
            <>
              <Text style={{ fontWeight: '800', color: c.ink, marginBottom: 14 }}>Son stres skorları</Text>
              <View style={{ height: 120, flexDirection: 'row', alignItems: 'flex-end', gap: 7 }}>
                {history.slice(0, 12).reverse().map(h => (
                  <View
                    key={h.id}
                    style={{ flex: 1, height: `${Math.max(6, h.stress)}%`, backgroundColor: scoreColor(h.stress, c), borderRadius: 6 }}
                  />
                ))}
              </View>
              <Text style={{ color: c.sub, fontSize: 11, marginTop: 8 }}>Eskiden → yeniye</Text>
            </>
          )}
          {history.map(h =>
            card(
              <View style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                <View>
                  <Text style={{ color: c.ink, fontWeight: '800' }}>{h.date}</Text>
                  <Text style={{ color: c.sub, marginTop: 4, fontSize: 12 }}>Model: {h.model}</Text>
                </View>
                <View style={{ alignItems: 'flex-end' }}>
                  <Text style={{ color: scoreColor(h.stress, c), fontWeight: '800', fontSize: 16 }}>Stres {h.stress}</Text>
                  <Text style={{ color: c.sub, marginTop: 3, fontSize: 12 }}>{h.level}</Text>
                </View>
              </View>,
              {},
              h.id
            )
          )}
          {button('Geçmişi Temizle', clearHistory, true)}
        </>
      )}
    </>
  );

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: c.bg, paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight : 0 }}>
      <StatusBar barStyle={theme === 'dark' ? 'light-content' : 'dark-content'} backgroundColor={c.bg} />
      <View style={{ width: '100%', maxWidth: 740, alignSelf: 'center', flex: 1 }}>
        <View style={{ paddingHorizontal: 20, paddingVertical: 14, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
            <View style={{ backgroundColor: c.accent, borderRadius: 13, padding: 9 }}>
              <Ionicons name="pulse" size={22} color="#fff" />
            </View>
            <View>
              <Text style={{ color: c.ink, fontSize: 20, fontWeight: '900', letterSpacing: -0.5 }}>MindPulse</Text>
              <Text style={{ color: c.sub, fontSize: 10 }}>STRESS MODEL WEB PANEL</Text>
            </View>
          </View>
          <Pressable
            onPress={() => setTheme(t => (t === 'light' ? 'dark' : 'light'))}
            style={{ backgroundColor: c.card, padding: 10, borderRadius: 13, borderWidth: 1, borderColor: c.border }}
          >
            <Ionicons name={theme === 'dark' ? 'sunny-outline' : 'moon-outline'} size={20} color={c.ink} />
          </Pressable>
        </View>

        <ScrollView key={tab} contentContainerStyle={{ paddingHorizontal: 20, paddingTop: 8, paddingBottom: 32 }} keyboardShouldPersistTaps="handled">
          {tab === 'Home' ? renderHome() : tab === 'Behavior' ? renderBehavior() : tab === 'Analysis' ? renderAnalysis() : renderHistory()}
        </ScrollView>

        <View style={{ backgroundColor: c.card, borderTopWidth: 1, borderColor: c.border, flexDirection: 'row', paddingTop: 10, paddingBottom: 12 }}>
          {screens.map(s => (
            <Pressable key={s.key} onPress={() => setTab(s.key)} style={{ flex: 1, alignItems: 'center', gap: 4 }}>
              <Ionicons
                name={tab === s.key ? s.icon.replace('-outline', '') : s.icon}
                size={22}
                color={tab === s.key ? c.accent : c.sub}
              />
              <Text style={{ fontSize: 11, fontWeight: tab === s.key ? '800' : '600', color: tab === s.key ? c.accent : c.sub }}>
                {s.label}
              </Text>
            </Pressable>
          ))}
        </View>
      </View>
    </SafeAreaView>
  );
}