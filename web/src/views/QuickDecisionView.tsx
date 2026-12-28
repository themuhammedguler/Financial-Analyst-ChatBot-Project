import React, { useEffect, useState } from 'react';
import { apiGet } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';

interface QuickUniverse {
  macro: { cpi_annual_pct: number; ppf_annual_pct: number };
  stocks_by_ticker: Record<string, any>;
  funds_by_code: Record<string, any>;
  top_stocks: any[];
  avoid_stocks: any[];
  top_funds: any[];
  avoid_funds: any[];
}

interface Props {
  activeTicker: string;
  onSelectTicker: (ticker: string) => void;
}

export const QuickDecisionView: React.FC<Props> = ({ activeTicker, onSelectTicker }) => {
  const [data, setData] = useState<QuickUniverse | null>(null);
  const [error, setError] = useState('');
  const [kind, setKind] = useState<'stock' | 'fund'>('stock');
  const [pickedFund, setPickedFund] = useState('IIH');
  const [tab, setTab] = useState<'bist' | 'tefas'>('bist');

  useEffect(() => {
    apiGet<QuickUniverse>('/api/v1/quick-decision')
      .then((res) => setData(res))
      .catch((e) => setError(String(e)));
  }, []);

  const stockKeys = data ? Object.keys(data.stocks_by_ticker).sort() : [];
  const fundKeys = data ? Object.keys(data.funds_by_code).sort() : [];
  const currStock = data?.stocks_by_ticker[activeTicker] || (stockKeys.length ? data?.stocks_by_ticker[stockKeys[0]] : null);
  const currFund = data?.funds_by_code[pickedFund] || (fundKeys.length ? data?.funds_by_code[fundKeys[0]] : null);

  return (
    <div>
      <PageHeaderWithGuide
        title="Hızlı Karar & Fırsat Özeti (BIST 100 & TEFAS)"
        subtitle="Uzun rapor okumadan 0 saniyede 0–100 Analitik Güç Puanı, 4'lü Bilanço Tuzak Taraması ve Stopaj Sonrası Net Getiri liderleri."
        steps={[
          { title: '1. Neden Bu Terminal? (Fark Şeridi)', body: 'TradingView ve Google Finance yalnızca ham fiyat gösterir; bu ekran TMS 29 enflasyon muhasebesi, 4\'lü tuzak radarı ve stopaj netini 0 saniyede birleştirir.' },
          { title: '2. 3 Satırlık Net Karar Kartı', body: 'Herhangi bir BIST 100 hissesini veya TEFAS fonunu seçtiğinizde 0–100 Analitik Güç Puanını, varsa bilanço tuzağını ve PPF karşısındaki konumunu tek kartta görürsünüz.' },
          { title: '3. En Güçlü 5 & Uzak Durulacak 5', body: 'Sol tabloda tuzaksız reel ROE liderlerini, sağ tabloda zarar veya borç şişirmesi nedeniyle yüksek riskli 5 hisseyi görürsünüz.' },
        ]}
      />

      {error && <div className="card" style={{ borderColor: 'var(--wada-neg)', color: 'var(--wada-neg)' }}>{error}</div>}
      {!data && !error && <div className="card">100/100 BIST KAP ve TEFAS hızlı karar evreni yükleniyor...</div>}

      {data && (
        <>
          <div className="grid-4" style={{ marginBottom: 16 }}>
            <div className="card" style={{ borderTop: '3px solid var(--wada-accent-hi)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-accent-hi)' }}>TMS 29 vs BDDK Ayrımı</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--wada-text-sec)', marginTop: 4 }}>Enflasyondan arındırılmış reel ROE ile nominal banka kârını asla karıştırmaz.</div>
            </div>
            <div className="card" style={{ borderTop: '3px solid var(--wada-pos)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-pos)' }}>4'lü Bilanço Tuzak Radarı</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--wada-text-sec)', marginTop: 4 }}>Değer tuzağı, borç şişirmesi, likidite ve kâğıt üstü parasal kârı yakalar.</div>
            </div>
            <div className="card" style={{ borderTop: '3px solid var(--wada-sec)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-sec)' }}>Yatırım (CAPEX) Tespiti</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--wada-text-sec)', marginTop: 4 }}>Filo/fabrika yatırımı nedeniyle kâr yatayken büyüyen özkaynağı cezalandırmaz.</div>
            </div>
            <div className="card" style={{ borderTop: '3px solid var(--wada-warn)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-warn)' }}>Stopaj & PPF (%{data.macro.ppf_annual_pct.toFixed(1)}) Testi</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--wada-text-sec)', marginTop: 4 }}>Her hisse ve fonu risksiz PPF ve TÜFE (%{data.macro.cpi_annual_pct.toFixed(1)}) eşiğiyle sınar.</div>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 14, alignItems: 'end' }}>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className={kind === 'stock' ? 'btn btn-primary' : 'btn'} onClick={() => setKind('stock')}>BIST 100 Hissesi</button>
              <button className={kind === 'fund' ? 'btn btn-primary' : 'btn'} onClick={() => setKind('fund')}>TEFAS Yatırım Fonu</button>
            </div>
            <div>
              {kind === 'stock' ? (
                <select className="select" value={currStock?.ticker || ''} onChange={(e) => onSelectTicker(e.target.value)}>
                  {stockKeys.map((k) => (
                    <option key={k} value={k}>
                      {k} — {data.stocks_by_ticker[k].company_name} ({data.stocks_by_ticker[k].sector})
                    </option>
                  ))}
                </select>
              ) : (
                <select className="select" value={currFund?.code || ''} onChange={(e) => setPickedFund(e.target.value)}>
                  {fundKeys.map((k) => (
                    <option key={k} value={k}>
                      {k} — {data.funds_by_code[k].name} ({data.funds_by_code[k].category})
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          {kind === 'stock' && currStock && (
            <div className="card-elevated" style={{ borderLeft: `5px solid ${currStock.verdict_color}`, marginBottom: 18 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
                <div>
                  <span style={{ fontSize: '1.22rem', fontWeight: 800 }}>{currStock.ticker}</span>
                  <span style={{ fontSize: '0.88rem', color: 'var(--wada-text-sec)', marginLeft: 8 }}>
                    {currStock.company_name} · {currStock.latest_period}
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <span className="tabular" style={{ fontSize: '1.18rem', fontWeight: 800, color: currStock.verdict_color }}>
                    {Math.round(currStock.decision_score)} / 100
                  </span>
                  <span className="pill" style={{ background: 'var(--wada-bg)', color: currStock.verdict_color, border: `1px solid ${currStock.verdict_color}` }}>
                    {currStock.verdict_badge}
                  </span>
                </div>
              </div>
              <div style={{ fontSize: '0.86rem', color: 'var(--wada-text-sec)', lineHeight: 1.65 }}>
                <div>
                  <b>1. Kârlılık & Kalite:</b> {currStock.accounting_standard} ROE %{Number(currStock.roe_pct).toFixed(1)} · {currStock.growth_quality_tag}
                </div>
                <div>
                  <b>2. Dayanıklılık ({currStock.z_model}):</b> Skor <b>{Number(currStock.z_score).toFixed(2)}</b> ({currStock.z_zone}) · Net Marj <b>%{Number(currStock.net_margin_pct).toFixed(1)}</b> · Kaldıraç <b>{Number(currStock.leverage).toFixed(2)}x</b>
                </div>
                <div>
                  <b>3. Tuzak & Yatırım Taraması:</b>{' '}
                  {currStock.trap_count === 0
                    ? 'Hiçbir bilanço tuzağı tespit edilmedi (Temiz Bilanço).'
                    : currStock.traps.map((t: any) => `${t.title}: ${t.detail}`).join(' · ')}
                  {currStock.capex_expansion && currStock.capex_note ? ` | ${currStock.capex_note}` : ''}
                </div>
              </div>
            </div>
          )}

          {kind === 'fund' && currFund && (
            <div className="card-elevated" style={{ borderLeft: `5px solid ${currFund.verdict_color}`, marginBottom: 18 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
                <div>
                  <span style={{ fontSize: '1.22rem', fontWeight: 800 }}>{currFund.code}</span>
                  <span style={{ fontSize: '0.88rem', color: 'var(--wada-text-sec)', marginLeft: 8 }}>
                    {currFund.name} ({currFund.category})
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <span className="tabular" style={{ fontSize: '1.18rem', fontWeight: 800, color: currFund.verdict_color }}>
                    {Math.round(currFund.decision_score)} / 100
                  </span>
                  <span className="pill" style={{ background: 'var(--wada-bg)', color: currFund.verdict_color, border: `1px solid ${currFund.verdict_color}` }}>
                    {currFund.verdict_badge}
                  </span>
                </div>
              </div>
              <div style={{ fontSize: '0.86rem', color: 'var(--wada-text-sec)', lineHeight: 1.65 }}>
                <div>
                  <b>1. Stopaj Sonrası 1Y Net Getiri:</b> <b>%{Number(currFund.net_1y_pct).toFixed(1)}</b> (Brüt %{Number(currFund.gross_1y_pct).toFixed(1)} · Stopaj %{Number(currFund.stopaj_pct).toFixed(0)})
                </div>
                <div>
                  <b>2. Risk-Ayarlı Verimlilik:</b> Sharpe <b>{Number(currFund.sharpe).toFixed(2)}</b> · Volatilite <b>%{Number(currFund.volatility_pct).toFixed(1)}</b> · Max DD <b>%{Number(currFund.max_drawdown_pct).toFixed(1)}</b>
                </div>
                <div>
                  <b>3. PPF Fırsat Maliyeti:</b> PPF'ye göre <b>{Number(currFund.ppf_spread_pct) >= 0 ? '+' : ''}{Number(currFund.ppf_spread_pct).toFixed(1)} puan</b>
                </div>
              </div>
            </div>
          )}

          <div className="tabs">
            <button className={tab === 'bist' ? 'tab-btn active' : 'tab-btn'} onClick={() => setTab('bist')}>
              BIST 100 — En Güçlü 5 & Uzak Durulacak 5
            </button>
            <button className={tab === 'tefas' ? 'tab-btn active' : 'tab-btn'} onClick={() => setTab('tefas')}>
              TEFAS — En Verimli 5 & Zayıf 5
            </button>
          </div>

          {tab === 'bist' ? (
            <div className="grid-2">
              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 10, color: 'var(--wada-pos)' }}>En Güçlü 5 Tuzaksız BIST Hissesi</div>
                <div className="table-wrap">
                  <table className="wada-table">
                    <thead><tr><th>Hisse</th><th>Şirket</th><th>Puan</th><th>ROE</th><th>Net Marj</th></tr></thead>
                    <tbody>
                      {data.top_stocks.map((s) => (
                        <tr key={s.ticker} style={{ cursor: 'pointer' }} onClick={() => onSelectTicker(s.ticker)}>
                          <td><b style={{ color: 'var(--wada-accent-hi)' }}>{s.ticker}</b></td>
                          <td>{String(s.company_name).slice(0, 24)}</td>
                          <td><b>{Math.round(s.decision_score)}/100</b></td>
                          <td>%{Number(s.roe_pct).toFixed(1)}</td>
                          <td>%{Number(s.net_margin_pct).toFixed(1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 10, color: 'var(--wada-neg)' }}>Yüksek Bilanço Riskli 5 Hisse</div>
                <div className="table-wrap">
                  <table className="wada-table">
                    <thead><tr><th>Hisse</th><th>Puan</th><th>ROE</th><th>Risk / Tuzak Nedeni</th></tr></thead>
                    <tbody>
                      {data.avoid_stocks.map((s) => (
                        <tr key={s.ticker} style={{ cursor: 'pointer' }} onClick={() => onSelectTicker(s.ticker)}>
                          <td><b style={{ color: 'var(--wada-neg)' }}>{s.ticker}</b></td>
                          <td>{Math.round(s.decision_score)}/100</td>
                          <td>%{Number(s.roe_pct).toFixed(1)}</td>
                          <td>{s.traps?.[0]?.title || 'Negatif Kârlılık'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="grid-2">
              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 10, color: 'var(--wada-pos)' }}>Stopaj Sonrası En Verimli 5 TEFAS Fonu</div>
                <div className="table-wrap">
                  <table className="wada-table">
                    <thead><tr><th>Fon</th><th>Kategori</th><th>Stopaj</th><th>1Y Net</th><th>Sharpe</th></tr></thead>
                    <tbody>
                      {data.top_funds.map((f) => (
                        <tr key={f.code}>
                          <td><b style={{ color: 'var(--wada-accent-hi)' }}>{f.code}</b></td>
                          <td>{f.category}</td>
                          <td>%{Number(f.stopaj_pct).toFixed(0)}</td>
                          <td>%{Number(f.net_1y_pct).toFixed(1)}</td>
                          <td>{Number(f.sharpe).toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <div className="card">
                <div style={{ fontWeight: 700, marginBottom: 10, color: 'var(--wada-neg)' }}>PPF Karşısında Zayıf Kalan 5 Fon</div>
                <div className="table-wrap">
                  <table className="wada-table">
                    <thead><tr><th>Fon</th><th>Kategori</th><th>1Y Net</th><th>PPF Farkı</th></tr></thead>
                    <tbody>
                      {data.avoid_funds.map((f) => (
                        <tr key={f.code}>
                          <td><b style={{ color: 'var(--wada-neg)' }}>{f.code}</b></td>
                          <td>{f.category}</td>
                          <td>%{Number(f.net_1y_pct).toFixed(1)}</td>
                          <td>{Number(f.ppf_spread_pct) >= 0 ? '+' : ''}{Number(f.ppf_spread_pct).toFixed(1)} puan</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          <div style={{ fontSize: '0.75rem', color: 'var(--wada-text-muted)', marginTop: 14 }}>
            SPK Yasal Uyarısı: Bu ekrandaki puan ve sıralamalar 100/100 BIST KAP XBRL bilançoları ile TEFAS verilerinden otomatik üretilen objektif göstergelerdir; kişisel yatırım tavsiyesi değildir (YTD).
          </div>
        </>
      )}
    </div>
  );
};
