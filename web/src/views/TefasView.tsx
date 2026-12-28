import React, { useEffect, useState } from 'react';
import { X, ChevronDown } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
  Cell,
} from 'recharts';
import { apiGet, FundMeta, MacroSnapshot } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';
import { WadaPalette } from '../theme/wadaPalettes';

interface Props {
  funds: FundMeta[];
  macro?: MacroSnapshot;
  palette: WadaPalette;
}

export const TefasView: React.FC<Props> = ({ funds, macro, palette }) => {
  const [selected, setSelected] = useState<string[]>(['IIH', 'AFA', 'AFT', 'GRT']);
  const [comp, setComp] = useState<any>(null);
  const [onlyZeroTax, setOnlyZeroTax] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState('Tümü');
  const [searchFund, setSearchFund] = useState('');
  const [comboOpen, setComboOpen] = useState(false);

  useEffect(() => {
    if (!selected.length) return;
    apiGet<any>(`/api/v1/funds/compare?codes=${encodeURIComponent(selected.join(','))}`)
      .then((res) => setComp(res))
      .catch(() => setComp(null));
  }, [selected]);

  const cpi = Number(macro?.cpi_annual_pct ?? 30.6);
  const ppf = Number(macro?.ppf_annual_yield_pct ?? 46.1);
  const hoverCursorFill = palette.isLight ? 'rgba(31, 58, 82, 0.08)' : 'rgba(136, 179, 206, 0.10)';

  const categories = ['Tümü', ...Array.from(new Set(funds.map((f) => f.category))).sort()];
  const q = searchFund.trim().toLowerCase();
  const availableFunds = funds.filter(
    (f) =>
      !selected.includes(f.code) &&
      (!onlyZeroTax || Number(f.stopaj_pct) === 0) &&
      (categoryFilter === 'Tümü' || f.category === categoryFilter) &&
      (!q || f.code.toLowerCase().includes(q) || f.name.toLowerCase().includes(q)),
  );

  function addFundCode(code: string) {
    if (!code || selected.includes(code)) return;
    setSelected((prev) => [...prev, code]);
    setSearchFund('');
    setComboOpen(false);
  }

  function removeSelectedFund(code: string) {
    setSelected((prev) => (prev.length > 1 ? prev.filter((c) => c !== code) : prev));
  }

  const rows: any[] = comp?.codes ? comp.codes.map((c: string) => ({ code: c, ...comp.profiles[c] })) : [];
  const maxGross = rows.length ? Math.max(...rows.map((r) => Number(r.returns_tl?.['1y'] || 0))) : 0;
  const minStopaj = rows.length ? Math.min(...rows.map((r) => Number(r.stopaj_pct || 0))) : 0;
  const maxNet = rows.length ? Math.max(...rows.map((r) => Number(r.net_after_stopaj_1y_pct || 0))) : 0;
  const maxSharpe = rows.length ? Math.max(...rows.map((r) => Number(r.sharpe_ratio || 0))) : 0;
  const bestMaxDD = rows.length ? Math.max(...rows.map((r) => Number(r.max_drawdown_pct || 0))) : 0;

  function tefasCellClass(val: number, bestVal: number, isBad: boolean): string {
    if (isBad) return 'cell-bad';
    if (rows.length > 1 && Math.abs(val - bestVal) < 1e-6) return 'cell-win';
    return '';
  }

  const chartData = comp?.codes
    ? comp.codes.map((code: string) => {
        const p = comp.profiles[code];
        return {
          code: Number(p.stopaj_pct) === 0 ? `${code} (%0)` : code,
          net1y: Number(p.net_after_stopaj_1y_pct || 0),
          gross1y: Number(p.returns_tl?.['1y'] || 0),
          sharpe: Number(p.sharpe_ratio || 0),
        };
      })
    : [];

  return (
    <div>
      <PageHeaderWithGuide
        title="TEFAS Yatırım Fonları Kurumsal Analiz Terminali"
        subtitle="Stopaj sonrası gerçek 1 yıllık net getiri, PPF/TÜFE eşik kıyaslaması ve gizli örtüşme analizi."
        steps={[
          { title: '1. Birleşik Fon Arama & Seçici', body: 'Tek kutuda yazarak arayabilir veya listeden tıklayarak fonları anında kıyaslama sepetine ekleyebilirsiniz.', targetId: 'guide-tefas-picker' },
          { title: '2. Stopaj Sonrası Net Getiri vs PPF/TÜFE', body: 'Brüt getiri yerine stopaj kesintisi sonrası gerçek net getiriyi risksiz PPF ve Yıllık TÜFE çizgileriyle kıyaslar.', targetId: 'guide-tefas-chart' },
          { title: '3. Akıllı Renklendirmeli Kıyaslama Tablosu', body: 'Her sütundaki en iyi fon yeşil, enflasyon veya risk eşiğinin altında kalan zayıf değerler kırmızı vurgulanır.', targetId: 'guide-tefas-table' },
        ]}
      />

      <div id="guide-tefas-picker" className="card" style={{ marginBottom: 14 }}>
        <div className="grid-4" style={{ alignItems: 'end', marginBottom: 12 }}>
          <div style={{ gridColumn: 'span 2' }} className="combobox-wrap">
            <div className="kpi-label">Fon Ara veya Seç (Tıklayınca Eklenir)</div>
            <div style={{ position: 'relative' }}>
              <input
                className="input select-prominent"
                placeholder="Fon kodu veya adı yazın ya da listeden seçin (ör. GUH, MAC, IIH)..."
                value={searchFund}
                onFocus={() => setComboOpen(true)}
                onBlur={() => setTimeout(() => setComboOpen(false), 160)}
                onChange={(e) => { setSearchFund(e.target.value); setComboOpen(true); }}
                style={{ paddingRight: 34 }}
              />
              <ChevronDown
                size={16}
                style={{ position: 'absolute', right: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--wada-text-muted)', pointerEvents: 'none' }}
              />
            </div>
            {comboOpen && (
              <div className="combobox-dropdown">
                {availableFunds.length === 0 ? (
                  <div style={{ padding: '10px 12px', fontSize: '0.82rem', color: 'var(--wada-text-muted)' }}>
                    Eşleşen veya eklenebilecek fon bulunamadı.
                  </div>
                ) : (
                  availableFunds.slice(0, 30).map((f) => (
                    <button
                      key={f.code}
                      type="button"
                      className="combobox-item"
                      onMouseDown={(e) => { e.preventDefault(); addFundCode(f.code); }}
                    >
                      <span>
                        <b style={{ color: 'var(--wada-accent-hi)' }}>{f.code}</b> — {f.name.slice(0, 40)}
                      </span>
                      <span style={{ fontSize: '0.73rem', color: Number(f.stopaj_pct) === 0 ? 'var(--wada-pos)' : 'var(--wada-text-muted)', whiteSpace: 'nowrap' }}>
                        {Number(f.stopaj_pct) === 0 ? '%0 Stopaj' : f.category}
                      </span>
                    </button>
                  ))
                )}
              </div>
            )}
          </div>
          <div>
            <div className="kpi-label">Kategori</div>
            <select className="select select-prominent" value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)}>
              {categories.map((cat) => <option key={cat} value={cat}>{cat}</option>)}
            </select>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', height: 42 }}>
            <label style={{ fontSize: '0.84rem', color: 'var(--wada-text-sec)', display: 'flex', alignItems: 'center', gap: 7, cursor: 'pointer', fontWeight: 600 }}>
              <input type="checkbox" checked={onlyZeroTax} onChange={(e) => setOnlyZeroTax(e.target.checked)} />
              Sadece %0 Stopaj
            </label>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          {selected.map((code) => {
            const fMeta = funds.find((f) => f.code === code);
            return (
              <span key={code} className="fund-chip" title={fMeta?.name || code}>
                <span>{code}</span>
                {fMeta && Number(fMeta.stopaj_pct) === 0 && (
                  <span style={{ fontSize: '0.68rem', color: 'var(--wada-pos)' }}>%0</span>
                )}
                {selected.length > 1 && (
                  <button type="button" onClick={() => removeSelectedFund(code)} aria-label={`${code} kaldır`}>
                    <X size={13} />
                  </button>
                )}
              </span>
            );
          })}
        </div>
      </div>

      {comp && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {comp.diversification_note && (
            <div className="card" style={{ borderLeft: '4px solid var(--wada-sec)', fontSize: '0.85rem' }}>
              <b>Portföy Özeti:</b> {comp.diversification_note}
            </div>
          )}
          {comp.overlap_warnings?.map((w: string, i: number) => (
            <div key={i} className="card" style={{ borderLeft: '4px solid var(--wada-warn)', fontSize: '0.84rem' }}>{w}</div>
          ))}

          <div id="guide-tefas-chart" className="card">
            <div style={{ fontWeight: 700, marginBottom: 10 }}>
              Stopaj Sonrası 1Y Net Getiri (%) vs PPF (%{ppf.toFixed(1)}) & Yıllık TÜFE (%{cpi.toFixed(1)})
            </div>
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} margin={{ top: 18, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                  <XAxis dataKey="code" tick={{ fill: palette.textSec, fontSize: 12 }} />
                  <YAxis tick={{ fill: palette.textMuted, fontSize: 11 }} unit="%" />
                  <Tooltip
                    cursor={{ fill: hoverCursorFill }}
                    contentStyle={{ background: palette.surface, border: `1px solid ${palette.borderStrong}`, borderRadius: 8, color: palette.text }}
                  />
                  <ReferenceLine y={ppf} stroke={palette.sec} strokeDasharray="5 4" label={{ value: `PPF %${ppf.toFixed(1)}`, fill: palette.sec, fontSize: 11, position: 'top' }} />
                  <ReferenceLine y={cpi} stroke={palette.warn} strokeDasharray="3 3" label={{ value: `TÜFE %${cpi.toFixed(1)}`, fill: palette.warn, fontSize: 11, position: 'insideBottomRight' }} />
                  <Bar dataKey="net1y" name="1Y Stopaj Neti (%)" radius={[6, 6, 0, 0]}>
                    {chartData.map((d: any, idx: number) => (
                      <Cell key={idx} fill={d.net1y >= ppf ? palette.pos : d.net1y >= cpi ? palette.accentHi : palette.neg} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div id="guide-tefas-table" className="card">
            <div className="table-wrap">
              <table className="wada-table">
                <thead>
                  <tr><th>Fon</th><th>Kategori</th><th>Risk</th><th>1Y Brüt</th><th>Stopaj</th><th>1Y Net</th><th>Sharpe</th><th>Max DD</th></tr>
                </thead>
                <tbody>
                  {comp.codes.map((code: string) => {
                    const p = comp.profiles[code];
                    const gross = Number(p.returns_tl?.['1y'] || 0);
                    const stopaj = Number(p.stopaj_pct || 0);
                    const net1y = Number(p.net_after_stopaj_1y_pct || 0);
                    const sharpe = Number(p.sharpe_ratio || 0);
                    const maxDD = Number(p.max_drawdown_pct || 0);
                    return (
                      <tr key={code}>
                        <td><b style={{ color: 'var(--wada-accent-hi)' }}>{code}</b></td>
                        <td>{p.category}</td>
                        <td>{p.risk_level}/7</td>
                        <td className={tefasCellClass(gross, maxGross, gross < cpi)}>%{gross.toFixed(1)}</td>
                        <td className={tefasCellClass(stopaj, minStopaj, false)}>%{stopaj.toFixed(0)}</td>
                        <td className={tefasCellClass(net1y, maxNet, net1y < cpi)}>%{net1y.toFixed(1)}</td>
                        <td className={tefasCellClass(sharpe, maxSharpe, sharpe < 0.5)}>{sharpe.toFixed(2)}</td>
                        <td className={tefasCellClass(maxDD, bestMaxDD, maxDD < -25)}>%{maxDD.toFixed(1)}</td>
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
