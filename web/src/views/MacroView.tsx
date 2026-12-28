import React, { useEffect, useState } from 'react';
import { apiPost, TickerMeta } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';

interface Props {
  tickers: TickerMeta[];
  activeTicker: string;
  onSelectTicker: (ticker: string) => void;
}

export const MacroView: React.FC<Props> = ({ tickers, activeTicker, onSelectTicker }) => {
  const [fx, setFx] = useState(20);
  const [rate, setRate] = useState(500);
  const [oil, setOil] = useState(15);
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    apiPost<any>('/api/v1/macro/simulate', {
      ticker: activeTicker,
      fx_shock_pct: fx,
      rate_shock_bps: rate,
      oil_shock_pct: oil,
    })
      .then((res) => setData(res))
      .catch(() => setData(null))
      .finally(() => setLoading(false));
  }, [activeTicker, fx, rate, oil]);

  const sim = data?.simulation;
  const presets = data?.presets || {};

  return (
    <div>
      <PageHeaderWithGuide
        title="BIST Makroekonomik 'What-If' Şok & Bilanço Stres Simülatörü"
        subtitle="USD/TRY döviz kuru, TCMB politika faizi ve Brent petrol şoklarında Net Kâr, FAVÖK, ROE ve BIST Dayanıklılık Ligini anlık simüle edin."
        steps={[
          { title: '1. Hazır Rejimler & Kaydırıcılar', body: 'Hazır makro senaryolardan birini seçebilir veya 3 kaydırıcıyla kendi şok kombinasyonunuzu kurabilirsiniz.' },
          { title: '2. 3 Kanal Geçişkenlik Ayrıştırması', body: 'Toplam kâr etkisinin ne kadarının Kur, ne kadarının Faiz ve Emtia kanalından geldiğini doğru yön renkleriyle görürsünüz.' },
        ]}
      />

      {Object.keys(presets).length > 0 && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
          {Object.entries(presets).map(([name, cfg]: [string, any]) => (
            <button
              key={name}
              className="btn"
              onClick={() => {
                setFx(Number(cfg.fx_shock_pct || 0));
                setRate(Number(cfg.rate_shock_bps || 0));
                setOil(Number(cfg.oil_shock_pct || 0));
              }}
            >
              {name}
            </button>
          ))}
        </div>
      )}

      <div className="card" style={{ marginBottom: 14 }}>
        <div className="grid-4" style={{ alignItems: 'center' }}>
          <div>
            <div className="kpi-label">Şirket</div>
            <select className="select" value={activeTicker} onChange={(e) => onSelectTicker(e.target.value)}>
              {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
            </select>
          </div>
          <div>
            <div className="kpi-label">USD/TRY Kur Şoku: <b>{fx >= 0 ? '+' : ''}{fx}%</b></div>
            <input type="range" min={-20} max={50} step={2} value={fx} onChange={(e) => setFx(Number(e.target.value))} style={{ width: '100%' }} />
          </div>
          <div>
            <div className="kpi-label">TCMB Faiz Şoku: <b>{rate >= 0 ? '+' : ''}{rate} bps</b></div>
            <input type="range" min={-1000} max={1000} step={50} value={rate} onChange={(e) => setRate(Number(e.target.value))} style={{ width: '100%' }} />
          </div>
          <div>
            <div className="kpi-label">Brent / Emtia Şoku: <b>{oil >= 0 ? '+' : ''}{oil}%</b></div>
            <input type="range" min={-30} max={50} step={5} value={oil} onChange={(e) => setOil(Number(e.target.value))} style={{ width: '100%' }} />
          </div>
        </div>
      </div>

      {loading && <div className="card">Makro şok simülasyonu hesaplanıyor...</div>}

      {sim && !loading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Simüle Net Dönem Kârı</div>
              <div className="kpi-value">{Number(sim.simulated.net_profit_billion_tl).toFixed(2)} Mr TL</div>
              <div className="kpi-delta" style={{ color: sim.deltas.net_profit_change_pct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                {sim.deltas.net_profit_change_pct >= 0 ? '+' : ''}{Number(sim.deltas.net_profit_change_pct).toFixed(2)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Simüle FAVÖK</div>
              <div className="kpi-value">{Number(sim.simulated.ebitda_billion_tl).toFixed(2)} Mr TL</div>
              <div className="kpi-delta" style={{ color: sim.deltas.ebitda_change_pct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                {sim.deltas.ebitda_change_pct >= 0 ? '+' : ''}{Number(sim.deltas.ebitda_change_pct).toFixed(2)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Simüle DuPont ROE</div>
              <div className="kpi-value">%{Number(sim.simulated.roe_pct).toFixed(1)}</div>
              <div className="kpi-delta" style={{ color: sim.deltas.roe_delta_pct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                {sim.deltas.roe_delta_pct >= 0 ? '+' : ''}{Number(sim.deltas.roe_delta_pct).toFixed(1)} puan
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Simüle Dayanıklılık Skoru</div>
              <div className="kpi-value">{Number(sim.simulated.z_score).toFixed(2)}</div>
              <div className="kpi-delta" style={{ color: 'var(--wada-text-muted)' }}>{sim.resilience_badge}</div>
            </div>
          </div>

          <div className="card" style={{ borderLeft: `4px solid ${sim.badge_color}` }}>
            <b>{sim.resilience_badge} ({sim.deltas.net_profit_change_pct >= 0 ? '+' : ''}{Number(sim.deltas.net_profit_change_pct).toFixed(2)}%)</b>
            <div style={{ fontSize: '0.84rem', color: 'var(--wada-text-sec)', marginTop: 4 }}>{sim.verdict}</div>
          </div>

          <div className="grid-3">
            {[
              { title: 'Döviz Kuru Kanalı (USD/TRY)', shock: `${fx >= 0 ? '+' : ''}${fx}%`, obj: sim.scenarios.usd_try },
              { title: 'Faiz & Finansman Kanalı', shock: `${rate >= 0 ? '+' : ''}${rate} bps`, obj: sim.scenarios.interest_rate },
              { title: 'Emtia & Enerji Kanalı (Brent)', shock: `${oil >= 0 ? '+' : ''}${oil}%`, obj: sim.scenarios.brent_oil },
            ].map((ch) => {
              const imp = Number(ch.obj.impact_pct || 0);
              const col = imp > 0.05 ? 'var(--wada-pos)' : imp < -0.05 ? 'var(--wada-neg)' : 'var(--wada-warn)';
              return (
                <div key={ch.title} className="card" style={{ borderTop: `3px solid ${col}` }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 6 }}>
                    <b>{ch.title}</b>
                    <span style={{ color: 'var(--wada-text-muted)' }}>Şok: {ch.shock}</span>
                  </div>
                  <div className="tabular" style={{ fontSize: '1.15rem', fontWeight: 800, color: col, marginBottom: 6 }}>
                    {imp >= 0 ? '+' : ''}{imp.toFixed(2)}% Net Kâr Etkisi
                  </div>
                  <div style={{ fontSize: '0.79rem', color: 'var(--wada-text-sec)' }}>{ch.obj.driver}</div>
                </div>
              );
            })}
          </div>

          {data.leaderboard?.length > 0 && (
            <div className="card">
              <div style={{ fontWeight: 700, marginBottom: 10 }}>Aynı Makro Şok Altında BIST Dayanıklılık Ligi</div>
              <div className="table-wrap">
                <table className="wada-table">
                  <thead>
                    <tr><th>Hisse</th><th>Sektör</th><th>Baz Net Kâr</th><th>Simüle Net Kâr</th><th>Değişim</th><th>Simüle ROE</th><th>Sınıf</th></tr>
                  </thead>
                  <tbody>
                    {data.leaderboard.map((r: any) => (
                      <tr key={r.ticker} style={{ cursor: 'pointer' }} onClick={() => onSelectTicker(r.ticker)}>
                        <td><b style={{ color: 'var(--wada-accent-hi)' }}>{r.ticker}</b></td>
                        <td>{r.sector}</td>
                        <td>{Number(r.base_np_billion_tl).toFixed(2)} Mr</td>
                        <td>{Number(r.sim_np_billion_tl).toFixed(2)} Mr</td>
                        <td style={{ color: r.np_change_pct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)', fontWeight: 700 }}>
                          {r.np_change_pct >= 0 ? '+' : ''}{Number(r.np_change_pct).toFixed(2)}%
                        </td>
                        <td>%{Number(r.sim_roe_pct).toFixed(1)}</td>
                        <td>{r.resilience_badge}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
