import React, { useEffect, useState } from 'react';
import { Trash2, Plus } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
  Cell,
} from 'recharts';
import { apiGet, apiPost, FundMeta, TickerMeta } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';
import { WadaPalette } from '../theme/wadaPalettes';

interface Holding {
  symbol: string;
  asset_type: 'BIST' | 'TEFAS';
  weight: number;
}

const DEFAULT_HOLDINGS: Holding[] = [
  { symbol: 'ASELS', asset_type: 'BIST', weight: 25 },
  { symbol: 'THYAO', asset_type: 'BIST', weight: 20 },
  { symbol: 'BIMAS', asset_type: 'BIST', weight: 15 },
  { symbol: 'AFO', asset_type: 'TEFAS', weight: 20 },
  { symbol: 'PPN', asset_type: 'TEFAS', weight: 20 },
];

const LS_KEY = 'bist_cloudrun_portfolio_v1';

interface Props {
  tickers: TickerMeta[];
  funds: FundMeta[];
  palette: WadaPalette;
}

export const PortfolioView: React.FC<Props> = ({ tickers, funds, palette }) => {
  const [holdings, setHoldings] = useState<Holding[]>(() => {
    try {
      const raw = localStorage.getItem(LS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore
    }
    return DEFAULT_HOLDINGS;
  });
  const [templates, setTemplates] = useState<Record<string, Holding[]>>({});
  const [capital, setCapital] = useState(250000);
  const [newKind, setNewKind] = useState<'BIST' | 'TEFAS'>('BIST');
  const [newSym, setNewSym] = useState('TUPRS');
  const [newWeight, setNewWeight] = useState(15);
  const [res, setRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const hoverCursorFill = palette.isLight ? 'rgba(31, 58, 82, 0.08)' : 'rgba(136, 179, 206, 0.10)';
  const totalWeight = Math.round(holdings.reduce((acc, h) => acc + Number(h.weight || 0), 0));

  useEffect(() => {
    apiGet<{ templates: Record<string, any[]> }>('/api/v1/portfolio/templates')
      .then((d) => setTemplates(d.templates || {}))
      .catch(() => {});
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify(holdings));
    } catch {
      // ignore
    }
    if (!holdings.length) {
      setRes(null);
      return;
    }
    setLoading(true);
    apiPost<any>('/api/v1/portfolio/analyze', {
      holdings,
      portfolio_value_tl: capital,
      max_single_weight: 0.4,
      use_live_network: true,
    })
      .then((d) => setRes(d))
      .catch(() => setRes(null))
      .finally(() => setLoading(false));
  }, [holdings, capital]);

  function clampWeight(val: number): number {
    if (!Number.isFinite(val)) return 1;
    return Math.min(100, Math.max(1, Math.round(val)));
  }

  function addAsset() {
    if (!newSym) return;
    const safeW = clampWeight(newWeight);
    setNewWeight(safeW);
    setHoldings((prev) => {
      const exists = prev.find((h) => h.symbol === newSym && h.asset_type === newKind);
      if (exists) {
        return prev.map((h) => (h.symbol === newSym && h.asset_type === newKind ? { ...h, weight: safeW } : h));
      }
      return [...prev, { symbol: newSym, asset_type: newKind, weight: safeW }];
    });
  }

  function normalizeWeights() {
    if (!holdings.length || totalWeight <= 0) return;
    const scaled = holdings.map((h) => ({
      ...h,
      weight: Math.max(1, Math.round((h.weight / totalWeight) * 100)),
    }));
    const diff = 100 - scaled.reduce((a, b) => a + b.weight, 0);
    if (scaled.length > 0 && diff !== 0) {
      scaled[0].weight = Math.max(1, scaled[0].weight + diff);
    }
    setHoldings(scaled);
  }

  const optWeights = res?.optimization?.max_sharpe?.weights_pct || {};
  const weightChartData = (res?.holdings || []).map((h: any) => ({
    symbol: h.symbol,
    current: Number(h.weight_pct || 0),
    optimal: Number(optWeights[h.symbol] || 0),
  }));

  const exposureData = Object.entries(res?.exposure?.exposures_pct || {})
    .filter(([, v]) => Number(v) > 0.1)
    .map(([name, val]) => ({ name, val: Number(val) }));

  const stressData = (res?.risk?.stress_scenarios || []).map((s: any) => ({
    name: s.name,
    impact: Number(s.impact_pct || 0),
    tl: Number(s.impact_tl || 0),
  }));

  return (
    <div>
      <PageHeaderWithGuide
        title="Birleşik Portföy Optimizasyon & Risk Masası"
        subtitle="1-tık hazır şablonlar, Mevcut vs Markowitz Max-Sharpe dağılımı, efektif döviz/TL maruziyeti, VaR/CVaR ve 4 kriz stres testi."
        steps={[
          { title: '1. 1-Tık Hazır Şablonlar', body: 'Sıfırdan uğraşmadan tek tıkla Dengeli, İhracat Liderleri veya %0 Stopaj sepetini yükleyebilirsiniz.' },
          { title: '2. Hedef Ağırlık (%) Kontrolü', body: 'Her varlık için 1–100 arasında yüzde ağırlık girebilir, tek tıkla toplamı %100\'e eşitleyebilirsiniz.' },
          { title: '3. Yerel Kalıcılık', body: 'Sepetiniz tarayıcınızda otomatik saklanır; Cloud Run yeniden başlasa bile kaybolmaz.' },
        ]}
      />

      {Object.keys(templates).length > 0 && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
          {Object.entries(templates).map(([name, items]) => (
            <button
              key={name}
              className="btn"
              onClick={() =>
                setHoldings(
                  items.map((x: any) => ({
                    symbol: x.symbol,
                    asset_type: x.asset_type === 'TEFAS' ? 'TEFAS' : 'BIST',
                    weight: clampWeight(Number(x.weight) <= 1 ? Number(x.weight) * 100 : Number(x.weight)),
                  })),
                )
              }
            >
              Şablon: {name}
            </button>
          ))}
        </div>
      )}

      <div className="grid-3" style={{ alignItems: 'start' }}>
        <div className="card">
          <div style={{ fontWeight: 700, marginBottom: 10 }}>Varlık Ekle & Sepet</div>
          <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
            <button className={newKind === 'BIST' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => { setNewKind('BIST'); setNewSym('TUPRS'); }}>BIST Hisse</button>
            <button className={newKind === 'TEFAS' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => { setNewKind('TEFAS'); setNewSym('IIH'); }}>TEFAS Fon</button>
          </div>
          <div className="kpi-label">Varlık Seçimi</div>
          <select className="select" value={newSym} onChange={(e) => setNewSym(e.target.value)} style={{ marginBottom: 10 }}>
            {newKind === 'BIST'
              ? tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)
              : funds.map((f) => <option key={f.code} value={f.code}>{f.code} — {f.name}</option>)}
          </select>

          <div className="kpi-label">Hedef Ağırlık (% · 1–100)</div>
          <div style={{ display: 'flex', gap: 8, marginBottom: 10 }}>
            <input
              className="input"
              type="number"
              min={1}
              max={100}
              value={newWeight}
              onChange={(e) => setNewWeight(clampWeight(Number(e.target.value)))}
            />
            <button className="btn btn-primary" onClick={addAsset}><Plus size={14} /> Ekle</button>
          </div>

          <div className="kpi-label">Portföy Tutarı (TL)</div>
          <input className="input" type="number" step={25000} min={10000} value={capital} onChange={(e) => setCapital(Math.max(10000, Number(e.target.value) || 10000))} style={{ marginBottom: 12 }} />

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, fontSize: '0.78rem' }}>
            <span style={{ color: totalWeight === 100 ? 'var(--wada-pos)' : 'var(--wada-warn)', fontWeight: 700 }}>
              Toplam Ağırlık: %{totalWeight}
            </span>
            {totalWeight !== 100 && holdings.length > 0 && (
              <button className="btn" style={{ padding: '3px 8px', fontSize: '0.73rem' }} onClick={normalizeWeights}>
                %100'e Eşitle
              </button>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {holdings.map((h, i) => (
              <div key={`${h.symbol}_${i}`} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '6px 10px', borderRadius: 8, background: 'var(--wada-bg)', border: '1px solid var(--wada-border)' }}>
                <span style={{ fontSize: '0.84rem' }}>
                  <b style={{ color: 'var(--wada-accent-hi)' }}>[{h.asset_type}]</b> <b>{h.symbol}</b> · %{h.weight}
                </span>
                <button
                  className="btn"
                  style={{ padding: '4px 7px' }}
                  onClick={() => setHoldings((prev) => prev.filter((_, idx) => idx !== i))}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div style={{ gridColumn: 'span 2', display: 'flex', flexDirection: 'column', gap: 14 }}>
          {loading && <div className="card">Markowitz kovaryans ve VaR/CVaR hesaplanıyor...</div>}
          {res && !loading && (
            <>
              <div className="grid-4">
                <div className="kpi-card">
                  <div className="kpi-label">Yıllık Getiri / Sharpe</div>
                  <div className="kpi-value">%{Number(res.risk.annual_return_pct).toFixed(1)}</div>
                  <div className="kpi-delta" style={{ color: 'var(--wada-sec)' }}>Sharpe: {Number(res.risk.sharpe).toFixed(2)}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Enflasyon Üstü Reel</div>
                  <div className="kpi-value">%{Number(res.risk.real_return_metrics.real_vs_cpi_pct).toFixed(1)}</div>
                  <div className="kpi-delta" style={{ color: res.risk.real_return_metrics.alpha_vs_ppf_pct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                    PPF Alpha: {res.risk.real_return_metrics.alpha_vs_ppf_pct >= 0 ? '+' : ''}{Number(res.risk.real_return_metrics.alpha_vs_ppf_pct).toFixed(1)}%
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">1G %95 VaR</div>
                  <div className="kpi-value">%{Number(res.risk.var_95_1d_pct).toFixed(2)}</div>
                  <div className="kpi-delta" style={{ color: 'var(--wada-neg)' }}>-{Math.round(res.risk.var_95_1d_tl).toLocaleString('tr-TR')} TL</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">1A %95 CVaR (Stres)</div>
                  <div className="kpi-value">%{Number(res.risk.cvar_95_1m_pct).toFixed(1)}</div>
                  <div className="kpi-delta" style={{ color: 'var(--wada-neg)' }}>-{Math.round(res.risk.cvar_95_1m_tl).toLocaleString('tr-TR')} TL</div>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div style={{ fontWeight: 700, marginBottom: 8 }}>Mevcut vs Max-Sharpe Optimal (%)</div>
                  <div style={{ width: '100%', height: 280 }}>
                    <ResponsiveContainer>
                      <BarChart data={weightChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                        <XAxis dataKey="symbol" tick={{ fill: palette.textSec, fontSize: 11 }} />
                        <YAxis tick={{ fill: palette.textMuted, fontSize: 10 }} unit="%" />
                        <Tooltip
                          cursor={{ fill: hoverCursorFill }}
                          contentStyle={{ background: palette.surface, border: `1px solid ${palette.borderStrong}`, borderRadius: 8, color: palette.text }}
                        />
                        <Legend />
                        <Bar dataKey="current" name="Mevcut (%)" fill={palette.accentHi} radius={[4, 4, 0, 0]} />
                        <Bar dataKey="optimal" name="Optimal (%)" fill={palette.pos} radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div style={{ fontWeight: 700, marginBottom: 8 }}>
                    Efektif Maruziyet (Döviz %{Math.round(res.exposure.fx_exposure_pct)} · TL %{Math.round(res.exposure.tl_exposure_pct)})
                  </div>
                  <div style={{ width: '100%', height: 280 }}>
                    <ResponsiveContainer>
                      <BarChart data={exposureData} layout="vertical" margin={{ left: 20, right: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                        <XAxis type="number" tick={{ fill: palette.textMuted, fontSize: 10 }} unit="%" />
                        <YAxis type="category" dataKey="name" tick={{ fill: palette.textSec, fontSize: 11 }} width={135} />
                        <Tooltip
                          cursor={{ fill: hoverCursorFill }}
                          contentStyle={{ background: palette.surface, border: `1px solid ${palette.borderStrong}`, borderRadius: 8, color: palette.text }}
                        />
                        <Bar dataKey="val" name="Ağırlık (%)" radius={[0, 4, 4, 0]}>
                          {exposureData.map((_, idx) => <Cell key={idx} fill={palette.series[idx % palette.series.length]} />)}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 8 }}>4 Kurumsal Kriz Stres Testi — Beklenen Portföy Tepkisi (%)</div>
                <div style={{ width: '100%', height: 230 }}>
                  <ResponsiveContainer>
                    <BarChart data={stressData} layout="vertical" margin={{ left: 20, right: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                      <XAxis type="number" tick={{ fill: palette.textMuted, fontSize: 10 }} unit="%" />
                      <YAxis type="category" dataKey="name" tick={{ fill: palette.textSec, fontSize: 11 }} width={190} />
                      <Tooltip
                        cursor={{ fill: hoverCursorFill }}
                        contentStyle={{ background: palette.surface, border: `1px solid ${palette.borderStrong}`, borderRadius: 8, color: palette.text }}
                      />
                      <Bar dataKey="impact" name="Etki (%)" radius={[0, 4, 4, 0]}>
                        {stressData.map((s: any, idx: number) => <Cell key={idx} fill={s.impact >= 0 ? palette.pos : palette.neg} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
