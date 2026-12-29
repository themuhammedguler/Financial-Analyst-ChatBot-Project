import React, { useEffect, useMemo, useState } from 'react';
import { ArrowUpDown, RotateCcw } from 'lucide-react';
import { apiGet } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';

interface ScreenerItem {
  ticker: string;
  company_name: string;
  sector: string;
  accounting_standard: string;
  latest_period: string;
  decision_score: number;
  verdict_badge: string;
  verdict_color: string;
  roe_pct: number;
  net_margin_pct: number;
  leverage: number;
  z_score: number;
  z_model: string;
  z_zone: string;
  pe_ratio: number | null;
  pb_ratio: number | null;
  trap_count: number;
  capex_expansion: boolean;
  growth_quality_tag: string;
}

interface ScreenerResponse {
  count: number;
  sectors: string[];
  items: ScreenerItem[];
}

type SortKey = 'decision_score' | 'roe_pct' | 'net_margin_pct' | 'pe_ratio' | 'pb_ratio' | 'z_score' | 'leverage';

interface Props {
  onSelectTicker: (ticker: string) => void;
}

export const ScreenerView: React.FC<Props> = ({ onSelectTicker }) => {
  const [data, setData] = useState<ScreenerResponse | null>(null);
  const [error, setError] = useState('');
  const [searchQ, setSearchQ] = useState('');
  const [sector, setSector] = useState('Tümü');
  const [standard, setStandard] = useState('Tümü');
  const [minScore, setMinScore] = useState(0);
  const [minRoe, setMinRoe] = useState(-100);
  const [maxPe, setMaxPe] = useState(200);
  const [onlyTrapFree, setOnlyTrapFree] = useState(false);
  const [onlyCapex, setOnlyCapex] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>('decision_score');
  const [sortDesc, setSortDesc] = useState(true);

  useEffect(() => {
    apiGet<ScreenerResponse>('/api/v1/screener')
      .then((res) => setData(res))
      .catch((e) => setError(String(e)));
  }, []);

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDesc((d) => !d);
    } else {
      setSortKey(key);
      setSortDesc(key !== 'pe_ratio' && key !== 'pb_ratio' && key !== 'leverage');
    }
  }

  function resetFilters() {
    setSearchQ('');
    setSector('Tümü');
    setStandard('Tümü');
    setMinScore(0);
    setMinRoe(-100);
    setMaxPe(200);
    setOnlyTrapFree(false);
    setOnlyCapex(false);
  }

  const filtered = useMemo(() => {
    const items = data?.items || [];
    const q = searchQ.trim().toLowerCase();
    return items
      .filter((it) => {
        if (q && !it.ticker.toLowerCase().includes(q) && !it.company_name.toLowerCase().includes(q)) return false;
        if (sector !== 'Tümü' && it.sector !== sector) return false;
        if (standard !== 'Tümü' && !it.accounting_standard.toUpperCase().includes(standard)) return false;
        if (Number(it.decision_score) < minScore) return false;
        if (Number(it.roe_pct) < minRoe) return false;
        if (maxPe < 200 && it.pe_ratio !== null && it.pe_ratio > maxPe) return false;
        if (onlyTrapFree && it.trap_count > 0) return false;
        if (onlyCapex && !it.capex_expansion) return false;
        return true;
      })
      .sort((a, b) => {
        const av = Number(a[sortKey] ?? (sortDesc ? -99999 : 99999));
        const bv = Number(b[sortKey] ?? (sortDesc ? -99999 : 99999));
        return sortDesc ? bv - av : av - bv;
      });
  }, [data, searchQ, sector, standard, minScore, minRoe, maxPe, onlyTrapFree, onlyCapex, sortKey, sortDesc]);

  return (
    <div>
      <PageHeaderWithGuide
        title="BIST 100 Kurumsal Tarayıcı (Screener)"
        subtitle=""
        steps={[
          { title: '1. Çoklu Finansal Filtreler', body: 'Sektör, TMS 29 / BDDK standardı, Analitik Puan, ROE, F/K, Tuzaksız Bilanço ve CAPEX yatırım filtreleriyle 100 şirketi anında eleyin.', targetId: 'guide-screener-filters' },
          { title: '2. Sıralanabilir Sonuç Tablosu', body: 'Sütun başlıklarına tıklayarak sıralayın; herhangi bir hisse satırına tıkladığınızda doğrudan canlı mum grafiği ve DuPont ekranına geçersiniz.', targetId: 'guide-screener-table' },
        ]}
      />

      {error && <div className="card" style={{ color: 'var(--wada-neg)' }}>{error}</div>}
      {!data && !error && <div className="card">100/100 BIST tarayıcı verileri hazırlanıyor...</div>}

      {data && (
        <>
          <div id="guide-screener-filters" className="card" style={{ marginBottom: 14 }}>
            <div className="grid-4" style={{ marginBottom: 12, alignItems: 'end' }}>
              <div>
                <div className="kpi-label">Hisse veya Şirket Ara</div>
                <input
                  className="input"
                  placeholder="ör. THYAO, ASELS, Banka..."
                  value={searchQ}
                  onChange={(e) => setSearchQ(e.target.value)}
                />
              </div>
              <div>
                <div className="kpi-label">Sektör</div>
                <select className="select select-prominent" value={sector} onChange={(e) => setSector(e.target.value)}>
                  <option value="Tümü">Tüm Sektörler</option>
                  {data.sectors.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
              </div>
              <div>
                <div className="kpi-label">Muhasebe Standardı</div>
                <select className="select select-prominent" value={standard} onChange={(e) => setStandard(e.target.value)}>
                  <option value="Tümü">Tümü (TMS 29 + BDDK)</option>
                  <option value="TMS">TMS 29 (Reel)</option>
                  <option value="BDDK">BDDK (Bankacılık)</option>
                </select>
              </div>
              <div>
                <div className="kpi-label">Min. Analitik Puan: <b>{minScore}</b></div>
                <input type="range" min={0} max={85} step={5} value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} style={{ width: '100%' }} />
              </div>
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center', justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center' }}>
                <label style={{ fontSize: '0.82rem', color: 'var(--wada-text-sec)', display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer', fontWeight: 600 }}>
                  <input type="checkbox" checked={onlyTrapFree} onChange={(e) => setOnlyTrapFree(e.target.checked)} />
                  Sadece Tuzaksız (0 Tuzak)
                </label>
                <label style={{ fontSize: '0.82rem', color: 'var(--wada-text-sec)', display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer', fontWeight: 600 }}>
                  <input type="checkbox" checked={onlyCapex} onChange={(e) => setOnlyCapex(e.target.checked)} />
                  Sadece CAPEX Yatırım Büyümesi
                </label>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--wada-text-muted)' }}>
                  <span>Min ROE (%):</span>
                  <input
                    className="input"
                    type="number"
                    value={minRoe}
                    onChange={(e) => setMinRoe(Number(e.target.value) || -100)}
                    style={{ width: 72, padding: '4px 8px' }}
                  />
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--wada-text-muted)' }}>
                  <span>Maks F/K:</span>
                  <input
                    className="input"
                    type="number"
                    value={maxPe}
                    onChange={(e) => setMaxPe(Number(e.target.value) || 200)}
                    style={{ width: 72, padding: '4px 8px' }}
                  />
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="pill" style={{ background: 'var(--wada-accent-bg)', color: 'var(--wada-accent-hi)' }}>
                  {filtered.length} / {data.count} Şirket
                </span>
                <button type="button" className="btn" style={{ padding: '5px 10px', fontSize: '0.78rem' }} onClick={resetFilters}>
                  <RotateCcw size={13} /> Sıfırla
                </button>
              </div>
            </div>
          </div>

          <div id="guide-screener-table" className="card">
            <div className="table-scroll-box" style={{ maxHeight: 560 }}>
              <table className="wada-table">
                <thead>
                  <tr>
                    <th>Hisse</th>
                    <th>Şirket</th>
                    <th>Sektör</th>
                    <th>Standart</th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('decision_score')}>Puan <ArrowUpDown size={11} /></th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('roe_pct')}>ROE <ArrowUpDown size={11} /></th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('net_margin_pct')}>Net Marj <ArrowUpDown size={11} /></th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('pe_ratio')}>F/K <ArrowUpDown size={11} /></th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('pb_ratio')}>PD/DD <ArrowUpDown size={11} /></th>
                    <th style={{ cursor: 'pointer' }} onClick={() => toggleSort('z_score')}>Z-Skoru <ArrowUpDown size={11} /></th>
                    <th>Durum</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r) => (
                    <tr key={r.ticker} style={{ cursor: 'pointer' }} onClick={() => onSelectTicker(r.ticker)}>
                      <td><b style={{ color: 'var(--wada-accent-hi)' }}>{r.ticker}</b></td>
                      <td>{r.company_name.slice(0, 26)}</td>
                      <td style={{ fontSize: '0.76rem' }}>{r.sector}</td>
                      <td style={{ fontSize: '0.75rem' }}>{r.accounting_standard}</td>
                      <td><b style={{ color: r.verdict_color }}>{Math.round(r.decision_score)}/100</b></td>
                      <td className={r.roe_pct < 0 ? 'cell-bad' : r.roe_pct >= 20 ? 'cell-win' : ''}>%{Number(r.roe_pct).toFixed(1)}</td>
                      <td className={r.net_margin_pct < 0 ? 'cell-bad' : ''}>%{Number(r.net_margin_pct).toFixed(1)}</td>
                      <td>{r.pe_ratio ? `${Number(r.pe_ratio).toFixed(1)}x` : '—'}</td>
                      <td>{r.pb_ratio ? `${Number(r.pb_ratio).toFixed(2)}x` : '—'}</td>
                      <td className={r.z_score < 1.81 ? 'cell-bad' : r.z_score >= 2.99 ? 'cell-win' : ''}>{Number(r.z_score).toFixed(2)}</td>
                      <td>
                        <span className="pill" style={{ background: 'var(--wada-bg)', border: `1px solid ${r.verdict_color}`, color: r.verdict_color, fontSize: '0.7rem' }}>
                          {r.trap_count === 0 ? 'Temiz' : `${r.trap_count} Tuzak`}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
