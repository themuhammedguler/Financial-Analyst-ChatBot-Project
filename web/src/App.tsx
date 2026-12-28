import React, { useEffect, useState } from 'react';
import {
  Zap,
  MessageSquare,
  CandlestickChart,
  GitCompare,
  Activity,
  PieChart,
  ShieldAlert,
  Bell,
  Menu,
  X,
} from 'lucide-react';
import { apiGet, MetaResponse } from './api/client';
import {
  applyPaletteToDocument,
  loadSavedPaletteId,
  WADA_PALETTES,
  WadaPalette,
  WadaPaletteId,
} from './theme/wadaPalettes';
import { QuickDecisionView } from './views/QuickDecisionView';
import { AiChatView } from './views/AiChatView';
import { MarketView } from './views/MarketView';
import { ComparisonView } from './views/ComparisonView';
import { MacroView } from './views/MacroView';
import { TefasView } from './views/TefasView';
import { PortfolioView } from './views/PortfolioView';
import { KapWatchlistView } from './views/KapWatchlistView';

type RouteId =
  | 'quick'
  | 'chat'
  | 'market'
  | 'compare'
  | 'macro'
  | 'tefas'
  | 'portfolio'
  | 'kap';

const NAV_GROUPS: Array<{ title: string; items: Array<{ id: RouteId; label: string; icon: React.ReactNode }> }> = [
  {
    title: 'ARAŞTIRMA & ANALİZ',
    items: [
      { id: 'quick', label: 'Hızlı Karar & Fırsat Özeti', icon: <Zap size={15} /> },
      { id: 'chat', label: 'AI Analist Terminali', icon: <MessageSquare size={15} /> },
      { id: 'market', label: 'Fiyat & Mum Grafiği', icon: <CandlestickChart size={15} /> },
      { id: 'compare', label: 'Çift / Üçlü Kıyaslama', icon: <GitCompare size={15} /> },
    ],
  },
  {
    title: 'PİYASA & MAKRO',
    items: [
      { id: 'macro', label: 'Makro What-If Simülatörü', icon: <Activity size={15} /> },
      { id: 'kap', label: 'Canlı KAP & İzleme Listesi', icon: <Bell size={15} /> },
    ],
  },
  {
    title: 'PORTFÖY & FONLAR',
    items: [
      { id: 'tefas', label: 'TEFAS Fon Terminali', icon: <PieChart size={15} /> },
      { id: 'portfolio', label: 'Portföy Risk Simülatörü', icon: <ShieldAlert size={15} /> },
    ],
  },
];

export const App: React.FC = () => {
  const [route, setRoute] = useState<RouteId>('quick');
  const [mobileMenu, setMobileMenu] = useState(false);
  const [paletteId, setPaletteId] = useState<WadaPaletteId>(() => loadSavedPaletteId());
  const [palette, setPalette] = useState<WadaPalette>(() => applyPaletteToDocument(loadSavedPaletteId()));
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [activeTicker, setActiveTicker] = useState('THYAO');

  useEffect(() => {
    setPalette(applyPaletteToDocument(paletteId));
  }, [paletteId]);

  useEffect(() => {
    apiGet<MetaResponse>('/api/v1/meta/tickers')
      .then((res) => setMeta(res))
      .catch(() => {});
  }, []);

  const tickers = meta?.tickers || [
    { ticker: 'THYAO', name: 'Türk Hava Yolları A.O.', sector: 'Ulaştırma' },
    { ticker: 'ASELS', name: 'Aselsan Elektronik Sanayi', sector: 'Savunma' },
    { ticker: 'BIMAS', name: 'BİM Birleşik Mağazalar', sector: 'Perakende' },
    { ticker: 'TUPRS', name: 'Tüpraş', sector: 'Enerji' },
  ];
  const funds = meta?.funds || [];

  function navigate(next: RouteId) {
    setRoute(next);
    setMobileMenu(false);
  }

  return (
    <div className="app-shell">
      <div className="mobile-topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <img src="/brand/avatar.png" alt="Logo" style={{ width: 28, height: 28, borderRadius: '50%' }} />
          <b style={{ fontSize: '0.92rem' }}>BIST ANALYTICS</b>
        </div>
        <button className="btn" onClick={() => setMobileMenu((v) => !v)}>
          {mobileMenu ? <X size={16} /> : <Menu size={16} />}
        </button>
      </div>

      <aside className={mobileMenu ? 'sidebar open' : 'sidebar'}>
        <div className="brand-card">
          <img src="/brand/avatar.png" alt="BIST Finansal Analist Asistanı Logosu" />
          <div>
            <div style={{ fontWeight: 800, fontSize: '0.95rem', color: 'var(--wada-text)' }}>BIST ANALYTICS</div>
            <div style={{ fontSize: '0.72rem', color: 'var(--wada-accent-hi)', fontWeight: 600 }}>Cloud Run · 0 ms SPA</div>
          </div>
        </div>

        <nav style={{ flex: 1 }}>
          {NAV_GROUPS.map((grp) => (
            <div key={grp.title}>
              <div className="nav-group-label">{grp.title}</div>
              {grp.items.map((item) => (
                <button
                  key={item.id}
                  className={route === item.id ? 'nav-btn active' : 'nav-btn'}
                  onClick={() => navigate(item.id)}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div style={{ borderTop: '1px solid var(--wada-border)', paddingTop: 10 }}>
          <div className="nav-group-label" style={{ paddingTop: 0 }}>SANZO WADA RENK PALETİ</div>
          <select
            className="select"
            value={paletteId}
            onChange={(e) => setPaletteId(e.target.value as WadaPaletteId)}
            style={{ marginBottom: 7, fontSize: '0.78rem' }}
          >
            {Object.values(WADA_PALETTES).map((p) => (
              <option key={p.id} value={p.id}>
                {p.shortLabel}
              </option>
            ))}
          </select>
          <div style={{ display: 'flex', gap: 5, marginBottom: 8 }}>
            {palette.swatches.map((sw) => (
              <span
                key={sw}
                title={sw}
                style={{ flex: 1, height: 7, borderRadius: 4, background: sw, border: '1px solid var(--wada-border-strong)' }}
              />
            ))}
          </div>
          {meta?.macro && (
            <div style={{ fontSize: '0.72rem', color: 'var(--wada-text-muted)', lineHeight: 1.45 }}>
              USD/TRY: <b>{meta.macro.usd_try.toFixed(2)}</b> · PPF: <b>%{meta.macro.ppf_annual_yield_pct.toFixed(1)}</b>
            </div>
          )}
        </div>
      </aside>

      <main className="main-area">
        {route === 'quick' && (
          <QuickDecisionView
            activeTicker={activeTicker}
            onSelectTicker={(tk) => setActiveTicker(tk)}
          />
        )}
        {route === 'chat' && <AiChatView />}
        {route === 'market' && (
          <MarketView
            tickers={tickers}
            activeTicker={activeTicker}
            onSelectTicker={(tk) => setActiveTicker(tk)}
            palette={palette}
          />
        )}
        {route === 'compare' && <ComparisonView tickers={tickers} palette={palette} />}
        {route === 'macro' && (
          <MacroView
            tickers={tickers}
            activeTicker={activeTicker}
            onSelectTicker={(tk) => setActiveTicker(tk)}
          />
        )}
        {route === 'tefas' && <TefasView funds={funds} macro={meta?.macro} palette={palette} />}
        {route === 'portfolio' && <PortfolioView tickers={tickers} funds={funds} palette={palette} />}
        {route === 'kap' && (
          <KapWatchlistView
            tickers={tickers}
            onJumpToMarket={(tk) => {
              setActiveTicker(tk);
              setRoute('market');
            }}
          />
        )}
      </main>
    </div>
  );
};
