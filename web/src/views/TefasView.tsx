import React, { useEffect, useState } from 'react';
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

  useEffect(() => {
    if (!selected.length) return;
    apiGet<any>(`/api/v1/funds/compare?codes=${encodeURIComponent(selected.join(','))}`)
      .then((res) => setComp(res))
      .catch(() => setComp(null));
  }, [selected]);

  const cpi = Number(macro?.cpi_annual_pct ?? 30.6);
  const ppf = Number(macro?.ppf_annual_yield_pct ?? 46.1);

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

  const filteredCatalog = funds.filter((f) => (!onlyZeroTax ? true : Number(f.stopaj_pct) === 0));

  function toggleFund(code: string) {
    setSelected((prev) =>
      prev.includes(code) ? (prev.length > 1 ? prev.filter((c) => c !== code) : prev) : [...prev.slice(-4), code],
    );
  }

  return (
    <div>
      <PageHeaderWithGuide
        title="TEFAS Yatırım Fonları Kurumsal Analiz Terminali"
        subtitle="Stopaj sonrası gerçek 1 yıllık net getiri, PPF/TÜFE eşik kıyaslaması, gizli örtüşme uyarısı ve %0 stopaj tarayıcısı."
        steps={[
          { title: '1. Stopaj Sonrası Net Getiri vs PPF/TÜFE', body: 'Brüt getiri yerine stopaj kesintisi sonrası elinize geçen net getiriyi doğrudan risksiz PPF ve Yıllık TÜFE çizgileriyle kıyaslar.' },
          { title: '2. Gizli Örtüşme & %0 Stopaj Tarayıcı', body: 'Aynı varlıkları tutan fonları uyarır ve vergi avantajlı %0 stopajlı hisse yoğun fonları tek tıkla süzer.' },
        ]}
      />

      <div className="card" style={{ marginBottom: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <b>Kıyaslanacak TEFAS Fonları (En fazla 5 fon seçin)</b>
          <label style={{ fontSize: '0.8rem', color: 'var(--wada-text-sec)', display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
            <input type="checkbox" checked={onlyZeroTax} onChange={(e) => setOnlyZeroTax(e.target.checked)} />
            Yalnızca %0 Stopajlı Fonlar
          </label>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {filteredCatalog.slice(0, 24).map((f) => {
            const active = selected.includes(f.code);
            return (
              <button
                key={f.code}
                className={active ? 'btn btn-primary' : 'btn'}
                style={{ padding: '5px 10px', fontSize: '0.78rem' }}
                onClick={() => toggleFund(f.code)}
                title={`${f.name} (${f.category})`}
              >
                {f.code} {Number(f.stopaj_pct) === 0 ? '(%0)' : ''}
              </button>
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

          <div className="card">
            <div style={{ fontWeight: 700, marginBottom: 10 }}>
              Stopaj Sonrası 1Y Net Getiri (%) vs PPF (%{ppf.toFixed(1)}) & Yıllık TÜFE (%{cpi.toFixed(1)})
            </div>
            <div style={{ width: '100%', height: 340 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} margin={{ top: 18, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={palette.border} />
                  <XAxis dataKey="code" tick={{ fill: palette.textSec, fontSize: 12 }} />
                  <YAxis tick={{ fill: palette.textMuted, fontSize: 11 }} unit="%" />
                  <Tooltip contentStyle={{ background: palette.surface, border: `1px solid ${palette.border}`, color: palette.text }} />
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

          <div className="card">
            <div className="table-wrap">
              <table className="wada-table">
                <thead>
                  <tr><th>Fon</th><th>Kategori</th><th>Risk</th><th>1Y Brüt</th><th>Stopaj</th><th>1Y Net</th><th>Sharpe</th><th>Max DD</th></tr>
                </thead>
                <tbody>
                  {comp.codes.map((code: string) => {
                    const p = comp.profiles[code];
                    return (
                      <tr key={code}>
                        <td><b style={{ color: 'var(--wada-accent-hi)' }}>{code}</b></td>
                        <td>{p.category}</td>
                        <td>{p.risk_level}/7</td>
                        <td>%{Number(p.returns_tl?.['1y'] || 0).toFixed(1)}</td>
                        <td>%{Number(p.stopaj_pct || 0).toFixed(0)}</td>
                        <td><b>%{Number(p.net_after_stopaj_1y_pct || 0).toFixed(1)}</b></td>
                        <td>{Number(p.sharpe_ratio || 0).toFixed(2)}</td>
                        <td style={{ color: 'var(--wada-neg)' }}>%{Number(p.max_drawdown_pct || 0).toFixed(1)}</td>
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
