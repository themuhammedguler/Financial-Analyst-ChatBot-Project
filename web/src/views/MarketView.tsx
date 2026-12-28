import React, { useEffect, useState } from 'react';
import { FileDown, RotateCcw } from 'lucide-react';
import { apiGet, TickerMeta } from '../api/client';
import { CandleChart } from '../components/CandleChart';
import { PageHeaderWithGuide } from '../components/PageGuide';
import { WadaPalette } from '../theme/wadaPalettes';

interface Props {
  tickers: TickerMeta[];
  activeTicker: string;
  onSelectTicker: (ticker: string) => void;
  palette: WadaPalette;
}

export const MarketView: React.FC<Props> = ({ tickers, activeTicker, onSelectTicker, palette }) => {
  const [period, setPeriod] = useState<'1mo' | '3mo' | '6mo' | '1y' | '2y' | '5y'>('1y');
  const [currency, setCurrency] = useState<'TRY' | 'USD'>('TRY');
  const [showKapPins, setShowKapPins] = useState(true);
  const [subTab, setSubTab] = useState<'chart' | 'dupont' | 'xray'>('chart');
  const [chartResetSeq, setChartResetSeq] = useState(0);
  const [bundle, setBundle] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    apiGet<any>(`/api/v1/market/${activeTicker}?period=${period}&currency=${currency}`)
      .then((res) => setBundle(res))
      .catch(() => setBundle(null))
      .finally(() => setLoading(false));
  }, [activeTicker, period, currency]);

  const m = bundle?.metrics || {};
  const usdRate = Number(bundle?.macro?.usd_try || 35);
  const isUsd = currency === 'USD' && usdRate > 0;
  const rawPx = Number(m.current_price || 0);
  const chgPct = Number(m.change_pct || 0);
  const pxText = rawPx > 0 ? (isUsd ? `$${(rawPx / usdRate).toFixed(2)}` : `${rawPx.toFixed(2)} TL`) : 'N/A';

  return (
    <div>
      <PageHeaderWithGuide
        title="BIST Canlı Piyasa, Sektörel Z/Z'' & 3 Dönem Bilanço Analizi"
        subtitle="TradingView Lightweight Charts mum grafiği, tam boy SMA 200, KAP olay pinleri, Görsel DuPont Çarpım Ağacı, 4'lü Tuzak Radarı ve 3 Dönem KAP Röntgeni."
        steps={[
          { title: '1. TradingView Mum & Tam Boy SMA 200', body: 'Arka planda 2 yıllık seriyle hesaplanan kesintisiz SMA 200 ve üzerine gelince detay gösteren KAP olay pinleri.', targetId: 'guide-market-chart', onEnter: () => setSubTab('chart') },
          { title: '2. DuPont Çarpım Ağacı & Sektörel Z/Z\'\'', body: 'ROE\'nin sağlıklı operasyonel kârdan mı borç şişirmesinden mi geldiğini ve havacılık/hizmet için Altman Z\'\' skorunu görürsünüz.', targetId: 'guide-market-dupont', onEnter: () => setSubTab('dupont') },
          { title: '3. 1-Sayfa PDF & KAP Röntgeni', body: 'Sekme çubuğunun sağındaki PDF bağlantısından A4 araştırma raporu indirebilir, 3. sekmede 2024–2026 KAP röntgenini inceleyebilirsiniz.', targetId: 'guide-market-xray', onEnter: () => setSubTab('xray') },
        ]}
      />

      <div className="grid-4" style={{ marginBottom: 14, alignItems: 'end' }}>
        <div style={{ gridColumn: 'span 2' }}>
          <div className="kpi-label">İncelenecek Hisse</div>
          <select className="select select-prominent" value={activeTicker} onChange={(e) => onSelectTicker(e.target.value)}>
            {tickers.map((t) => (
              <option key={t.ticker} value={t.ticker}>
                {t.ticker} — {t.name} ({t.sector})
              </option>
            ))}
          </select>
        </div>
        <div>
          <div className="kpi-label">Zaman Aralığı</div>
          <select className="select select-prominent" value={period} onChange={(e) => setPeriod(e.target.value as any)}>
            <option value="1mo">1 Ay</option>
            <option value="3mo">3 Ay</option>
            <option value="6mo">6 Ay</option>
            <option value="1y">1 Yıl</option>
            <option value="2y">2 Yıl</option>
            <option value="5y">5 Yıl</option>
          </select>
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button className={currency === 'TRY' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => setCurrency('TRY')}>TL (₺)</button>
          <button className={currency === 'USD' ? 'btn btn-primary' : 'btn'} style={{ flex: 1 }} onClick={() => setCurrency('USD')}>USD ($)</button>
        </div>
      </div>

      {loading && <div className="card">Canlı piyasa verileri ve KAP röntgeni yükleniyor...</div>}

      {bundle && !loading && (
        <>
          <div className="grid-4" style={{ marginBottom: 14 }}>
            <div className="kpi-card">
              <div className="kpi-label">Son Kapanış ({currency})</div>
              <div className="kpi-value">{pxText}</div>
              <div className="kpi-delta" style={{ color: chgPct >= 0 ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                {chgPct >= 0 ? '+' : ''}{chgPct.toFixed(2)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Piyasa Değeri</div>
              <div className="kpi-value">{m.market_cap_str || 'N/A'}</div>
              <div className="kpi-delta" style={{ color: 'var(--wada-text-muted)' }}>{bundle.sector}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">F/K & PD/DD</div>
              <div className="kpi-value">
                {m.pe_ratio ? `${Number(m.pe_ratio).toFixed(2)}x` : 'N/A'} / {m.pb_ratio ? `${Number(m.pb_ratio).toFixed(2)}x` : 'N/A'}
              </div>
              <div className="kpi-delta" style={{ color: 'var(--wada-text-muted)' }}>Tek Doğruluk Kaynağı</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">14 Günlük RSI</div>
              <div className="kpi-value">{m.rsi_14 ? Number(m.rsi_14).toFixed(1) : 'N/A'}</div>
              {bundle.real_return ? (() => {
                const alpha = Number(bundle.real_return.alpha_vs_ppf_pct || 0);
                const isPos = alpha >= 0;
                return (
                  <div className="kpi-delta" style={{ color: isPos ? 'var(--wada-pos)' : 'var(--wada-neg)' }}>
                    PPF Alpha: {isPos ? '+' : ''}{alpha.toFixed(1)}% · {isPos ? "Risksiz PPF'yi aştı" : "Risksiz PPF'nin gerisinde"}
                  </div>
                );
              })() : (
                <div className="kpi-delta" style={{ color: 'var(--wada-text-muted)' }}>Canlı Teknik</div>
              )}
            </div>
          </div>

          <div className="tabs" style={{ alignItems: 'center' }}>
            <button className={subTab === 'chart' ? 'tab-btn active' : 'tab-btn'} onClick={() => setSubTab('chart')}>
              1. Fiyat & KAP Pinli Mum Grafiği
            </button>
            <button className={subTab === 'dupont' ? 'tab-btn active' : 'tab-btn'} onClick={() => setSubTab('dupont')}>
              2. DuPont Ağacı, Sektörel Z/Z'' & Tuzak Radarı
            </button>
            <button className={subTab === 'xray' ? 'tab-btn active' : 'tab-btn'} onClick={() => setSubTab('xray')}>
              3. KAP Röntgeni (3 Dönem), YoY & Temettü
            </button>
            <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
              {subTab === 'chart' && (
                <button
                  type="button"
                  className="btn"
                  title="Grafik yakınlaştırma ve kaydırmayı sıfırla"
                  onClick={() => setChartResetSeq((n) => n + 1)}
                  style={{
                    padding: '4px 10px',
                    fontSize: '0.75rem',
                    color: 'var(--wada-text-muted)',
                    borderColor: 'var(--wada-border)',
                    background: 'transparent',
                  }}
                >
                  <RotateCcw size={13} /> Sıfırla
                </button>
              )}
              <a
                className="btn"
                href={`/api/v1/reports/${activeTicker}/one-page-pdf`}
                target="_blank"
                rel="noreferrer"
                title="1-Sayfa A4 PDF Araştırma Raporu İndir"
                style={{
                  padding: '4px 10px',
                  fontSize: '0.75rem',
                  color: 'var(--wada-text-muted)',
                  borderColor: 'var(--wada-border)',
                  background: 'transparent',
                }}
              >
                <FileDown size={13} /> PDF
              </a>
            </div>
          </div>

          {subTab === 'chart' && (
            <div id="guide-market-chart" className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <span style={{ fontWeight: 700 }}>{bundle.ticker} — {bundle.company_name} ({period.toUpperCase()} · {currency})</span>
                <label style={{ fontSize: '0.8rem', color: 'var(--wada-text-sec)', display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input type="checkbox" checked={showKapPins} onChange={(e) => setShowKapPins(e.target.checked)} />
                  KAP Olay Pinlerini Göster
                </label>
              </div>
              <CandleChart
                candles={bundle.candles || []}
                volumes={bundle.volumes || []}
                sma20={bundle.sma20 || []}
                sma50={bundle.sma50 || []}
                sma200={bundle.sma200 || []}
                kapEvents={bundle.kap_events || []}
                showKapPins={showKapPins}
                palette={palette}
                resetTrigger={chartResetSeq}
              />
            </div>
          )}

          {subTab === 'dupont' && bundle.dupont && (
            <div id="guide-market-dupont" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
                  <b>{bundle.ticker} — Gerçek KAP DuPont ROE Çarpım Ağacı ({bundle.dupont.kap_period} · {bundle.dupont.accounting_standard})</b>
                  <span className="pill" style={{ border: `1px solid ${bundle.dupont.growth_quality_color}`, color: bundle.dupont.growth_quality_color }}>
                    {bundle.dupont.growth_quality_tag}
                  </span>
                </div>
                <div className="dupont-tree">
                  <div className="kpi-card" style={{ borderTop: '3px solid var(--wada-pos)', textAlign: 'center' }}>
                    <div className="kpi-label">1. Net Kâr Marjı</div>
                    <div className="kpi-value">%{Number(bundle.dupont.net_profit_margin_pct).toFixed(1)}</div>
                  </div>
                  <div className="dupont-op">×</div>
                  <div className="kpi-card" style={{ borderTop: '3px solid var(--wada-sec)', textAlign: 'center' }}>
                    <div className="kpi-label">2. Aktif Devir</div>
                    <div className="kpi-value">{Number(bundle.dupont.asset_turnover).toFixed(2)}x</div>
                  </div>
                  <div className="dupont-op">=</div>
                  <div className="kpi-card" style={{ borderTop: '3px solid var(--wada-warn)', textAlign: 'center' }}>
                    <div className="kpi-label">Operasyonel ROA</div>
                    <div className="kpi-value">%{Number(bundle.dupont.roa_pct).toFixed(1)}</div>
                  </div>
                  <div className="dupont-op">×</div>
                  <div className="kpi-card" style={{ borderTop: '3px solid var(--wada-tert)', textAlign: 'center' }}>
                    <div className="kpi-label">3. Kaldıraç</div>
                    <div className="kpi-value">{Number(bundle.dupont.equity_multiplier).toFixed(2)}x</div>
                  </div>
                  <div className="dupont-op">=</div>
                  <div className="kpi-card" style={{ border: `1.5px solid ${bundle.dupont.growth_quality_color}`, textAlign: 'center' }}>
                    <div className="kpi-label">Özkaynak ROE</div>
                    <div className="kpi-value" style={{ color: bundle.dupont.growth_quality_color }}>%{Number(bundle.dupont.roe_pct).toFixed(1)}</div>
                    <div style={{ fontSize: '0.72rem', color: 'var(--wada-text-muted)' }}>
                      Op %{Math.round(bundle.dupont.operational_share_pct)} · Borç %{Math.round(bundle.dupont.leverage_share_pct)}
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid-2">
                <div className="card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <b>{bundle.altman.model_variant}</b>
                    <span className="pill" style={{ color: bundle.altman.zone_color, border: `1px solid ${bundle.altman.zone_color}` }}>
                      {bundle.altman.zone}
                    </span>
                  </div>
                  <div className="tabular" style={{ fontSize: '1.7rem', fontWeight: 800, color: bundle.altman.zone_color, marginBottom: 8 }}>
                    Skor = {Number(bundle.altman.z_score).toFixed(2)}
                  </div>
                  <p style={{ fontSize: '0.83rem', color: 'var(--wada-text-sec)', lineHeight: 1.5 }}>{bundle.altman.interpretation}</p>
                </div>

                <div className="card" style={{ borderTop: `3px solid ${bundle.traps.trap_count === 0 ? 'var(--wada-pos)' : 'var(--wada-neg)'}` }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <b>4'lü Bilanço Tuzak & CAPEX Radarı</b>
                    <b style={{ color: bundle.traps.verdict_color }}>Puan: {Math.round(bundle.traps.decision_score)}/100</b>
                  </div>
                  {bundle.traps.trap_count === 0 ? (
                    <div style={{ color: 'var(--wada-pos)', fontSize: '0.85rem', fontWeight: 600 }}>0 / 4 Tuzak — Temiz Bilanço Yapısı</div>
                  ) : (
                    <ul style={{ margin: '6px 0 0 16px', padding: 0, fontSize: '0.82rem', color: 'var(--wada-text-sec)' }}>
                      {bundle.traps.traps.map((t: any, i: number) => (
                        <li key={i} style={{ marginBottom: 4 }}><b style={{ color: 'var(--wada-neg)' }}>{t.title}:</b> {t.detail}</li>
                      ))}
                    </ul>
                  )}
                  {bundle.traps.capex_expansion && bundle.traps.capex_note && (
                    <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 8, background: 'var(--wada-sec-bg)', borderLeft: '3px solid var(--wada-sec)', fontSize: '0.8rem' }}>
                      {bundle.traps.capex_note}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {subTab === 'xray' && (
            <div id="guide-market-xray" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 6 }}>3 Dönem Resmi KAP Bilanço Röntgeni ({bundle.xray?.accounting_standard})</div>
                {bundle.xray?.ttm_status_note && (
                  <div style={{ fontSize: '0.78rem', color: 'var(--wada-sec)', marginBottom: 10 }}>
                    <b>TTM & Dönem Notu:</b> {bundle.xray.ttm_status_note}
                  </div>
                )}
                {bundle.xray?.table_rows?.length > 0 ? (
                  <div className="table-wrap">
                    <table className="wada-table">
                      <thead>
                        <tr>{Object.keys(bundle.xray.table_rows[0]).map((col) => <th key={col}>{col}</th>)}</tr>
                      </thead>
                      <tbody>
                        {bundle.xray.table_rows.map((row: any, rIdx: number) => (
                          <tr key={rIdx}>
                            {Object.values(row).map((val: any, cIdx: number) => <td key={cIdx}>{String(val)}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div style={{ color: 'var(--wada-text-muted)', fontSize: '0.84rem' }}>Çok dönemli KAP verisi bulunamadı.</div>
                )}
              </div>

              <div className="grid-2">
                {bundle.earnings_surprise && (
                  <div className="card" style={{ borderLeft: `4px solid ${bundle.earnings_surprise.surprise_badge_color}` }}>
                    <div style={{ fontWeight: 700, marginBottom: 6 }}>YoY Kâr Sürprizi: {bundle.earnings_surprise.surprise_category}</div>
                    <div style={{ fontSize: '0.84rem', color: 'var(--wada-text-sec)', marginBottom: 6 }}>
                      Net Kâr Büyümesi: <b>%{Number(bundle.earnings_surprise.net_profit_growth_pct).toFixed(1)}</b> · Hasılat Büyümesi: <b>%{Number(bundle.earnings_surprise.revenue_growth_pct).toFixed(1)}</b>
                    </div>
                    <div style={{ fontSize: '0.81rem', color: 'var(--wada-text-muted)' }}>{bundle.earnings_surprise.analyst_takeaway}</div>
                  </div>
                )}
                {bundle.dividend && (
                  <div className="card" style={{ borderLeft: `4px solid ${bundle.dividend.badge_color}` }}>
                    <div style={{ fontWeight: 700, marginBottom: 6 }}>Temettü & FCF Güvenliği: {bundle.dividend.category}</div>
                    <div style={{ fontSize: '0.84rem', color: 'var(--wada-text-sec)', marginBottom: 6 }}>
                      Skor: <b>{Math.round(bundle.dividend.dividend_safety_score)}/100</b> · Verim: <b>%{Number(bundle.dividend.yield_pct).toFixed(2)}</b> · Dağıtım: <b>%{Number(bundle.dividend.payout_pct).toFixed(1)}</b>
                    </div>
                    <div style={{ fontSize: '0.81rem', color: 'var(--wada-text-muted)' }}>{bundle.dividend.takeaway}</div>
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
