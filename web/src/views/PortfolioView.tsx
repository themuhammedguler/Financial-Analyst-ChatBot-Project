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
  amountTl: number;
}

const DEFAULT_HOLDINGS: Holding[] = [
  { symbol: 'ASELS', asset_type: 'BIST', amountTl: 62500 },
  { symbol: 'THYAO', asset_type: 'BIST', amountTl: 50000 },
  { symbol: 'BIMAS', asset_type: 'BIST', amountTl: 37500 },
  { symbol: 'AFO', asset_type: 'TEFAS', amountTl: 50000 },
  { symbol: 'PPN', asset_type: 'TEFAS', amountTl: 50000 },
];

const LS_KEY = 'bist_cloudrun_portfolio_v2';
const LS_KEY_V1 = 'bist_cloudrun_portfolio_v1';

interface Props {
  tickers: TickerMeta[];
  funds: FundMeta[];
  palette: WadaPalette;
}

export const PortfolioView: React.FC<Props> = ({ tickers, funds, palette }) => {
  const [holdings, setHoldings] = useState<Holding[]>(() => {
    try {
      const rawV2 = localStorage.getItem(LS_KEY);
      if (rawV2) {
        const parsed = JSON.parse(rawV2);
        if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0].amountTl === 'number') {
          return parsed;
        }
      }
      const rawV1 = localStorage.getItem(LS_KEY_V1);
      if (rawV1) {
        const parsed = JSON.parse(rawV1);
        if (Array.isArray(parsed) && parsed.length > 0) {
          const sumW = parsed.reduce((a: number, x: any) => a + Number(x.weight || 0), 0) || 100;
          return parsed.map((x: any) => ({
            symbol: String(x.symbol),
            asset_type: x.asset_type === 'TEFAS' ? 'TEFAS' : 'BIST',
            amountTl: Math.max(1000, Math.round((Number(x.weight || 20) / sumW) * 250000)),
          }));
        }
      }
    } catch {
      // ignore
    }
    return DEFAULT_HOLDINGS;
  });
  const [templates, setTemplates] = useState<Record<string, any[]>>({});
  const [selectedTemplate, setSelectedTemplate] = useState('');
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [newKind, setNewKind] = useState<'BIST' | 'TEFAS'>('BIST');
  const [newSym, setNewSym] = useState('TUPRS');
  const [newAmountTl, setNewAmountTl] = useState(50000);
  const [res, setRes] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const hoverCursorFill = palette.isLight ? 'rgba(31, 58, 82, 0.08)' : 'rgba(136, 179, 206, 0.10)';
  const totalTl = holdings.reduce((acc, h) => acc + Math.max(0, Number(h.amountTl || 0)), 0);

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
    if (!holdings.length || totalTl <= 0) {
      setRes(null);
      return;
    }
    setLoading(true);
    const apiHoldings = holdings.map((h) => ({
      symbol: h.symbol,
      asset_type: h.asset_type,
      weight: Math.max(0.001, h.amountTl / totalTl),
    }));
    apiPost<any>('/api/v1/portfolio/analyze', {
      holdings: apiHoldings,
      portfolio_value_tl: totalTl,
      max_single_weight: 0.4,
      use_live_network: true,
    })
      .then((d) => setRes(d))
      .catch(() => setRes(null))
      .finally(() => setLoading(false));
  }, [holdings, totalTl]);

  function sanitizeTl(val: number): number {
    if (!Number.isFinite(val)) return 1000;
    return Math.max(1000, Math.round(val));
  }

  function applyTemplate(name: string) {
    setSelectedTemplate(name);
    const items = templates[name];
    if (!items || !items.length) return;
    const baseTotal = totalTl > 0 ? totalTl : 250000;
    const sumW = items.reduce((a: number, x: any) => a + Number(x.weight || 0), 0) || 1;
    setHoldings(
      items.map((x: any) => ({
        symbol: String(x.symbol),
        asset_type: x.asset_type === 'TEFAS' ? 'TEFAS' : 'BIST',
        amountTl: sanitizeTl((Number(x.weight || 0) / sumW) * baseTotal),
      })),
    );
    setEditingIdx(null);
  }

  function addAsset() {
    if (!newSym) return;
    const safeTl = sanitizeTl(newAmountTl);
    setNewAmountTl(safeTl);
    setSelectedTemplate('');
    setHoldings((prev) => {
      const idx = prev.findIndex((h) => h.symbol === newSym && h.asset_type === newKind);
      if (idx >= 0) {
        return prev.map((h, i) => (i === idx ? { ...h, amountTl: h.amountTl + safeTl } : h));
      }
      return [...prev, { symbol: newSym, asset_type: newKind, amountTl: safeTl }];
    });
  }

  function updateHoldingTl(idx: number, nextTl: number) {
    setSelectedTemplate('');
    const safe = sanitizeTl(nextTl);
    setHoldings((prev) => prev.map((h, i) => (i === idx ? { ...h, amountTl: safe } : h)));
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
        subtitle="Hazır portföy şablonları, TL bazlı pozisyon yönetimi, Markowitz Max-Sharpe dağılımı, efektif döviz/TL maruziyeti, VaR/CVaR ve 4 kriz stres testi."
        steps={[
          { title: '1. Hazır Şablon Seçimi', body: 'Açılır listeden tek tıkla Dengeli, İhracat Liderleri veya %0 Stopaj sepetini yükleyebilirsiniz.', targetId: 'guide-portfolio-templates' },
          { title: '2. TL Bazlı Pozisyon Yönetimi', body: 'Her hisse veya fon için yatırdığınız TL tutarını girin; herhangi bir varlığa tıklayıp tutarını anında değiştirebilirsiniz.', targetId: 'guide-portfolio-holdings' },
          { title: '3. Markowitz, Maruziyet & Kriz Stres Testleri', body: 'Mevcut sepetinizi Max-Sharpe optimal dağılımı, efektif döviz/TL ağırlığı ve 4 kurumsal kriz senaryosuyla test edin.', targetId: 'guide-portfolio-analytics' },
        ]}
      />

      <div className="grid-3" style={{ alignItems: 'start' }}>
        <div className="card">
          <div style={{ fontWeight: 700, marginBottom: 10 }}>Sepet & Pozisyon Yönetimi</div>

          {Object.keys(templates).length > 0 && (
            <div id="guide-portfolio-templates" style={{ marginBottom: 12 }}>
              <div className="kpi-label">Hazır Portföy Şablonu Seç</div>
              <select
                className="select select-prominent"
                value={selectedTemplate}
                onChange={(e) => applyTemplate(e.target.value)}
              >
                <option value="">Özel Sepet (Mevcut)</option>
                {Object.keys(templates).map((name) => (
                  <option key={name} value={name}>{name}</option>
                ))}
              </select>
            </div>
          )}

          <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
            <button className={newKind === 'BIST' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => { setNewKind('BIST'); setNewSym('TUPRS'); }}>BIST Hisse</button>
            <button className={newKind === 'TEFAS' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => { setNewKind('TEFAS'); setNewSym('IIH'); }}>TEFAS Fon</button>
          </div>
          <div className="kpi-label">Varlık Seçimi</div>
          <select className="select select-prominent" value={newSym} onChange={(e) => setNewSym(e.target.value)} style={{ marginBottom: 10 }}>
            {newKind === 'BIST'
              ? tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)
              : funds.map((f) => <option key={f.code} value={f.code}>{f.code} — {f.name}</option>)}
          </select>

          <div className="kpi-label">Yatırım Tutarı (TL)</div>
          <div style={{ display: 'flex', gap: 8, marginBottom: 6 }}>
            <input
              className="input"
              type="number"
              step={5000}
              min={1000}
              value={newAmountTl}
              onChange={(e) => setNewAmountTl(Math.max(1000, Number(e.target.value) || 1000))}
            />
            <button className="btn btn-primary" onClick={addAsset}><Plus size={14} /> Ekle</button>
          </div>
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginBottom: 12 }}>
            {[10000, 25000, 50000, 100000].map((amt) => (
              <button
                key={amt}
                type="button"
                className="btn"
                style={{ padding: '3px 8px', fontSize: '0.73rem' }}
                onClick={() => setNewAmountTl(amt)}
              >
                {amt.toLocaleString('tr-TR')} TL
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, padding: '8px 10px', borderRadius: 8, background: 'var(--wada-elevated)', border: '1px solid var(--wada-border)' }}>
            <div>
              <div style={{ fontSize: '0.71rem', color: 'var(--wada-text-muted)', fontWeight: 600 }}>Toplam Portföy</div>
              <div className="tabular" style={{ fontSize: '1rem', fontWeight: 800 }}>{totalTl.toLocaleString('tr-TR')} TL</div>
            </div>
            <span className="pill" style={{ background: 'var(--wada-accent-bg)', color: 'var(--wada-pos)' }}>%100.0</span>
          </div>

          <div style={{ fontSize: '0.72rem', color: 'var(--wada-text-muted)', marginBottom: 6 }}>
            Tutarı değiştirmek için herhangi bir varlığa tıklayın:
          </div>

          <div id="guide-portfolio-holdings" style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {holdings.map((h, i) => {
              const pct = totalTl > 0 ? (h.amountTl / totalTl) * 100 : 0;
              const isEditing = editingIdx === i;
              return (
                <div
                  key={`${h.symbol}_${i}`}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    background: isEditing ? 'var(--wada-elevated)' : 'var(--wada-bg)',
                    border: isEditing ? '1.5px solid var(--wada-accent)' : '1px solid var(--wada-border)',
                  }}
                >
                  <div
                    style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', cursor: 'pointer' }}
                    onClick={() => setEditingIdx(isEditing ? null : i)}
                  >
                    <div style={{ fontSize: '0.84rem' }}>
                      <b style={{ color: 'var(--wada-accent-hi)' }}>[{h.asset_type}]</b> <b>{h.symbol}</b>
                      <div className="tabular" style={{ fontSize: '0.77rem', color: 'var(--wada-text-sec)', marginTop: 2 }}>
                        {h.amountTl.toLocaleString('tr-TR')} TL · <b>%{pct.toFixed(1)}</b>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: '4px 7px' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingIdx(null);
                        setHoldings((prev) => prev.filter((_, idx) => idx !== i));
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>

                  {isEditing && (
                    <div style={{ display: 'flex', gap: 6, marginTop: 8, alignItems: 'center' }}>
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                        onClick={() => updateHoldingTl(i, h.amountTl - 10000)}
                      >
                        -10B
                      </button>
                      <input
                        className="input"
                        type="number"
                        step={5000}
                        min={1000}
                        value={h.amountTl}
                        onChange={(e) => updateHoldingTl(i, Number(e.target.value))}
                        style={{ padding: '5px 8px', fontSize: '0.82rem' }}
                      />
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: '4px 8px', fontSize: '0.75rem' }}
                        onClick={() => updateHoldingTl(i, h.amountTl + 10000)}
                      >
                        +10B
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div id="guide-portfolio-analytics" style={{ gridColumn: 'span 2', display: 'flex', flexDirection: 'column', gap: 14 }}>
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
