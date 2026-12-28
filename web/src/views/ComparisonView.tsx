import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import { apiGet, TickerMeta } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';
import { WadaPalette } from '../theme/wadaPalettes';

interface Props {
  tickers: TickerMeta[];
  palette: WadaPalette;
}

function parseMetricNum(val: any): number | null {
  const s = String(val ?? '').trim();
  if (!s || s === 'N/A' || s === '—' || s === '-') return null;
  const cleaned = s.replace(/[%xX,]/g, '').replace(/[^\d.+-]/g, '');
  const n = parseFloat(cleaned);
  return Number.isFinite(n) ? n : null;
}

function isBadMetric(metricName: string, num: number): boolean {
  const m = metricName.toLowerCase();
  if (m.includes('f/k')) return num <= 0 || num > 35;
  if (m.includes('pd/dd')) return num <= 0 || num > 8;
  if (m.includes('roe') || m.includes('net kâr marjı') || m.includes('favök marjı')) return num < 0;
  if (m.includes('büyüme') || m.includes('getiri')) return num < 0;
  if (m.includes('net borç')) return num > 3.5;
  if (m.includes('altman')) return num < 1.81;
  return false;
}

function getComparisonCellClass(metricName: string, tickerCol: string, cellVal: any, winnerTicker: string): string {
  const num = parseMetricNum(cellVal);
  if (num === null) return '';
  if (isBadMetric(metricName, num)) return 'cell-bad';
  if (winnerTicker && winnerTicker !== 'Berabere' && winnerTicker === tickerCol) return 'cell-win';
  return '';
}

export const ComparisonView: React.FC<Props> = ({ tickers, palette }) => {
  const [symA, setSymA] = useState('THYAO');
  const [symB, setSymB] = useState('PGSUS');
  const [symC, setSymC] = useState('');
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const queryStr = [symA, symB, symC].filter(Boolean).join(',');

  useEffect(() => {
    setLoading(true);
    apiGet<any>(`/api/v1/compare?tickers=${encodeURIComponent(queryStr)}`)
      .then((res) => setData(res))
      .catch(() => setData(null))
      .finally(() => setLoading(false));
  }, [queryStr]);

  const activeSyms: string[] = data?.tickers || [symA, symB];
  const radarData = data
    ? ['Kârlılık', 'Finansal Sağlık', 'Büyüme Katalizörleri', 'Piyasa Duygusu', 'Risk Dayanıklılığı'].map((axis) => {
        const row: Record<string, any> = { axis };
        for (const s of activeSyms) row[s] = data.radar?.[s]?.[axis] ?? 50;
        return row;
      })
    : [];

  const lineDates = data?.relative_series?.[activeSyms[0]] || [];
  const lineData = lineDates.map((pt: any, i: number) => {
    const row: Record<string, any> = { date: pt.date };
    for (const s of activeSyms) {
      row[s] = data?.relative_series?.[s]?.[i]?.value ?? null;
    }
    return row;
  });

  return (
    <div>
      <PageHeaderWithGuide
        title="Çift / Üçlü Şirket Kıyaslama (Sektör Düellosu)"
        subtitle="2 veya 3 BIST 100 şirketini 10 kriterlik skorbord, 5D sağlık radarı ve 6 aylık baz-100 getiri yarışı ile yan yana kıyaslayın."
        steps={[
          { title: '1. Hızlı 2\'li veya 3\'lü Presetler & Seçiciler', body: 'Tek tıkla Havacılık, Bankacılık veya Perakende 3\'lüsünü yükleyebilir ya da dilediğiniz 3 hisseyi seçebilirsiniz.', targetId: 'guide-compare-selectors' },
          { title: '2. 5D Sağlık Radarı & 6 Aylık Getiri Yarışı', body: 'Şirketlerin 5 finansal eksendeki dengesini ve son 6 aydaki baz-100 göreli performans yarışını yan yana görürsünüz.', targetId: 'guide-compare-charts' },
          { title: '3. 10 Kriterlik Düello Skorbordu', body: 'F/K, PD/DD, ROE, Net Marj, FAVÖK Marjı, Borçluluk ve Altman Z\'de lider değerler yeşil, riskli eşik altı değerler kırmızı vurgulanır.', targetId: 'guide-compare-scoreboard' },
        ]}
      />

      <div id="guide-compare-selectors">
        {data?.presets_2 && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
          {data.presets_2.map((p: any) => (
            <button key={p.label} className="btn" onClick={() => { setSymA(p.tickers[0]); setSymB(p.tickers[1]); setSymC(''); }}>
              {p.tickers[0]} vs {p.tickers[1]}
            </button>
          ))}
          {data.presets_3?.map((p: any) => (
            <button key={p.label} className="btn" onClick={() => { setSymA(p.tickers[0]); setSymB(p.tickers[1]); setSymC(p.tickers[2]); }}>
              {p.label}
            </button>
          ))}
        </div>
      )}

      <div className="grid-3" style={{ marginBottom: 14 }}>
        <select className="select select-prominent" value={symA} onChange={(e) => setSymA(e.target.value)}>
          {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
        </select>
        <select className="select select-prominent" value={symB} onChange={(e) => setSymB(e.target.value)}>
          {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
        </select>
        <select className="select select-prominent" value={symC} onChange={(e) => setSymC(e.target.value)}>
          <option value="">Yok (2'li Düello)</option>
          {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
        </select>
      </div>
      </div>

      {loading && <div className="card">Şirket düellosu verileri hazırlanıyor...</div>}

      {data && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {data.warnings?.map((w: string, i: number) => (
            <div key={i} className="card" style={{ borderLeft: '4px solid var(--wada-warn)', fontSize: '0.84rem' }}>{w}</div>
          ))}

          <div className="grid-3">
            {data.snapshots.map((s: any, idx: number) => (
              <div key={s.ticker} className="card-elevated" style={{ borderTop: `3px solid ${palette.series[idx]}` }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span style={{ fontSize: '1.15rem', fontWeight: 800, color: palette.series[idx] }}>{s.ticker}</span>
                  <span className="pill" style={{ background: 'var(--wada-bg)', border: `1px solid ${palette.series[idx]}`, color: 'var(--wada-text)' }}>
                    {s.accounting_standard} · {s.latest_period}
                  </span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--wada-text-muted)', marginBottom: 8 }}>{s.company_name}</div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', fontWeight: 700 }}>
                  <span>{s.price ? `${Number(s.price).toFixed(2)} TL` : '—'}</span>
                  <span>ROE: %{Number(s.roe_pct).toFixed(1)}</span>
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--wada-text-muted)', marginTop: 4 }}>
                  F/K: {s.pe_ratio ? `${Number(s.pe_ratio).toFixed(2)}x` : '—'} · PD/DD: {s.pb_ratio ? `${Number(s.pb_ratio).toFixed(2)}x` : '—'}
                </div>
              </div>
            ))}
          </div>

          <div id="guide-compare-charts" className="grid-2">
            <div className="card">
              <div style={{ fontWeight: 700, marginBottom: 8 }}>5 Boyutlu Finansal Sağlık Radarı</div>
              <div style={{ width: '100%', height: 320 }}>
                <ResponsiveContainer>
                  <RadarChart data={radarData}>
                    <PolarGrid stroke={palette.border} />
                    <PolarAngleAxis dataKey="axis" tick={{ fill: palette.textSec, fontSize: 11 }} />
                    <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: palette.textMuted, fontSize: 10 }} />
                    {activeSyms.map((s, idx) => (
                      <Radar key={s} name={s} dataKey={s} stroke={palette.series[idx]} fill={palette.series[idx]} fillOpacity={0.2} />
                    ))}
                    <Legend />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div style={{ fontWeight: 700, marginBottom: 8 }}>6 Aylık Göreli Getiri Yarışı (Baz = 100)</div>
              <div style={{ width: '100%', height: 320 }}>
                <ResponsiveContainer>
                  <LineChart data={lineData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                    <XAxis dataKey="date" tick={{ fill: palette.textMuted, fontSize: 10 }} minTickGap={24} />
                    <YAxis tick={{ fill: palette.textMuted, fontSize: 10 }} domain={['auto', 'auto']} />
                    <Tooltip
                      cursor={{ stroke: palette.borderStrong, strokeDasharray: '4 4' }}
                      contentStyle={{ background: palette.surface, border: `1px solid ${palette.borderStrong}`, borderRadius: 8, color: palette.text }}
                    />
                    <Legend />
                    {activeSyms.map((s, idx) => (
                      <Line key={s} type="monotone" dataKey={s} stroke={palette.series[idx]} strokeWidth={2.2} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div id="guide-compare-scoreboard" className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <b>10 Kriterlik Head-to-Head Karar Matrisi</b>
              <span className="pill" style={{ background: 'var(--wada-accent-bg)', color: 'var(--wada-accent-hi)' }}>
                Öne Çıkan: {data.scoreboard.overall_winner} ({data.scoreboard.wins_a} – {data.scoreboard.wins_b}{activeSyms.length === 3 ? ` – ${data.scoreboard.wins_c}` : ''})
              </span>
            </div>
            <div className="table-wrap">
              <table className="wada-table">
                <thead>
                  <tr>{Object.keys(data.scoreboard.rows[0] || {}).map((c) => <th key={c}>{c}</th>)}</tr>
                </thead>
                <tbody>
                  {data.scoreboard.rows.map((r: any, idx: number) => {
                    const cols = Object.keys(r);
                    const metricName = String(r[cols[0]] ?? '');
                    const winner = String(r['Üstün'] ?? '');
                    return (
                      <tr key={idx}>
                        {cols.map((colKey, cIdx) => {
                          const val = r[colKey];
                          const isTickerCol = activeSyms.includes(colKey);
                          const cls = isTickerCol ? getComparisonCellClass(metricName, colKey, val, winner) : '';
                          return (
                            <td key={cIdx} className={cls}>
                              {String(val)}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
