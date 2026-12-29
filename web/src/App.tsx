import React, { Suspense, lazy, useEffect, useState } from 'react';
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
  BarChart3,
  SlidersHorizontal,
} from 'lucide-react';
import { apiGet, apiPost, MetaResponse } from './api/client';
import {
  applyPaletteToDocument,
  loadSavedPaletteId,
  WADA_PALETTES,
  WadaPalette,
  WadaPaletteId,
} from './theme/wadaPalettes';
import { AiChatView } from './views/AiChatView';

const QuickDecisionView = lazy(() => import('./views/QuickDecisionView').then((m) => ({ default: m.QuickDecisionView })));
const ScreenerView = lazy(() => import('./views/ScreenerView').then((m) => ({ default: m.ScreenerView })));
const MarketView = lazy(() => import('./views/MarketView').then((m) => ({ default: m.MarketView })));
const ComparisonView = lazy(() => import('./views/ComparisonView').then((m) => ({ default: m.ComparisonView })));
const MacroView = lazy(() => import('./views/MacroView').then((m) => ({ default: m.MacroView })));
const TefasView = lazy(() => import('./views/TefasView').then((m) => ({ default: m.TefasView })));
const PortfolioView = lazy(() => import('./views/PortfolioView').then((m) => ({ default: m.PortfolioView })));
const KapWatchlistView = lazy(() => import('./views/KapWatchlistView').then((m) => ({ default: m.KapWatchlistView })));

type RouteId =
  | 'quick'
  | 'screener'
  | 'chat'
  | 'market'
  | 'compare'
  | 'macro'
  | 'tefas'
  | 'portfolio'
  | 'kap'
  | 'analytics';

const NAV_ITEMS: Array<{ id: Exclude<RouteId, 'analytics'>; label: string; icon: React.ReactNode }> = [
  { id: 'chat', label: 'AI Analist', icon: <MessageSquare size={16} /> },
  { id: 'quick', label: 'Hızlı Karar', icon: <Zap size={16} /> },
  { id: 'screener', label: 'BIST Tarayıcı', icon: <SlidersHorizontal size={16} /> },
  { id: 'market', label: 'Fiyat & Mum', icon: <CandlestickChart size={16} /> },
  { id: 'compare', label: 'Şirket Kıyaslama', icon: <GitCompare size={16} /> },
  { id: 'macro', label: 'Makro What-If', icon: <Activity size={16} /> },
  { id: 'kap', label: 'KAP & İzleme', icon: <Bell size={16} /> },
  { id: 'tefas', label: 'TEFAS Fonlar', icon: <PieChart size={16} /> },
  { id: 'portfolio', label: 'Portföy Risk Simülatörü', icon: <ShieldAlert size={16} /> },
];

export const App: React.FC = () => {
  const [route, setRoute] = useState<RouteId>(() =>
    window.location.hash === '#analytics' ? 'analytics' : 'chat',
  );
  const [mobileMenu, setMobileMenu] = useState(false);
  const [paletteId, setPaletteId] = useState<WadaPaletteId>(() => loadSavedPaletteId());
  const [palette, setPalette] = useState<WadaPalette>(() => applyPaletteToDocument(loadSavedPaletteId()));
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [activeTicker, setActiveTicker] = useState('THYAO');

  // Gizli Yönetici Ziyaretçi Analitiği Paneli (#analytics)
  const [analyticsKey, setAnalyticsKey] = useState('');
  const [analyticsData, setAnalyticsData] = useState<any>(null);
  const [analyticsErr, setAnalyticsErr] = useState('');

  useEffect(() => {
    setPalette(applyPaletteToDocument(paletteId));
  }, [paletteId]);

  useEffect(() => {
    apiGet<MetaResponse>('/api/v1/meta/tickers')
      .then((res) => setMeta(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const onHash = () => {
      if (window.location.hash === '#analytics') setRoute('analytics');
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // Sessiz & Gizlilik Dostu Ziyaretçi Analitiği Kaydı
  useEffect(() => {
    if (route === 'analytics') return;
    const params = new URLSearchParams(window.location.search);
    apiPost('/api/v1/analytics/visit', {
      route,
      referrer: document.referrer || '',
      utm_source: params.get('utm_source') || '',
    }).catch(() => {});
  }, [route]);

  async function loadAnalyticsSummary() {
    setAnalyticsErr('');
    try {
      const url = analyticsKey.trim()
        ? `/api/v1/analytics/summary?days=30&key=${encodeURIComponent(analyticsKey.trim())}`
        : '/api/v1/analytics/summary?days=30';
      const data = await apiGet<any>(url);
      setAnalyticsData(data);
    } catch (e: any) {
      setAnalyticsData(null);
      setAnalyticsErr(e?.message || 'Analitik özeti alınamadı.');
    }
  }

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
    if (next !== 'analytics' && window.location.hash === '#analytics') {
      window.history.replaceState(null, '', window.location.pathname);
    }
  }

  return (
    <div className="app-shell">
      <div className="mobile-topbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 9 }}>
          <img src="/brand/avatar.png" alt="Logo" style={{ width: 28, height: 28, borderRadius: '50%' }} />
          <b style={{ fontSize: '0.93rem', letterSpacing: '-0.01em' }}>BIST ANALYTICS</b>
        </div>
        <button className="btn" style={{ padding: '6px 10px' }} onClick={() => setMobileMenu((v) => !v)} aria-label="Menü">
          {mobileMenu ? <X size={17} /> : <Menu size={17} />}
        </button>
      </div>

      {mobileMenu && <div className="mobile-backdrop" onClick={() => setMobileMenu(false)} />}

      <aside className={mobileMenu ? 'sidebar open' : 'sidebar'}>
        <div className="brand-card">
          <img src="/brand/avatar.png" alt="BIST Finansal Analist Asistanı Logosu" />
          <div style={{ fontWeight: 800, fontSize: '0.98rem', color: 'var(--wada-text)', letterSpacing: '-0.01em' }}>
            BIST ANALYTICS
          </div>
        </div>

        <nav style={{ flex: 1 }}>
          {NAV_ITEMS.map((item) => (
            <React.Fragment key={item.id}>
              <button
                className={route === item.id ? 'nav-btn active' : 'nav-btn'}
                onClick={() => navigate(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>

              {item.id === 'portfolio' && meta?.macro && (
                <div className="sidebar-macro-panel">
                  <div className="sidebar-macro-row">
                    <span className="sidebar-macro-label">USD/TRY:</span>
                    <span className="sidebar-macro-val">{meta.macro.usd_try.toFixed(2)}</span>
                  </div>
                  <div className="sidebar-macro-row">
                    <span className="sidebar-macro-label">PPF:</span>
                    <span className="sidebar-macro-val" style={{ color: 'var(--wada-accent-hi)' }}>
                      %{meta.macro.ppf_annual_yield_pct.toFixed(1)}
                    </span>
                  </div>
                </div>
              )}
            </React.Fragment>
          ))}
        </nav>

        <div style={{ borderTop: '1px solid var(--wada-border)', paddingTop: 10 }}>
          <div className="nav-group-label" style={{ paddingTop: 0, paddingLeft: 4 }}>Tema Seçimi</div>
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
          <div style={{ display: 'flex', gap: 5 }}>
            {palette.swatches.map((sw) => (
              <span
                key={sw}
                title={sw}
                style={{ flex: 1, height: 6, borderRadius: 4, background: sw, border: '1px solid var(--wada-border-strong)' }}
              />
            ))}
          </div>
        </div>
      </aside>

      <main className="main-area">
        <Suspense fallback={<div className="card">Ekran yükleniyor...</div>}>
          {route === 'chat' && <AiChatView />}
          {route === 'quick' && (
            <QuickDecisionView
              activeTicker={activeTicker}
              onSelectTicker={(tk) => setActiveTicker(tk)}
            />
          )}
          {route === 'screener' && (
            <ScreenerView
              onSelectTicker={(tk) => {
                setActiveTicker(tk);
                setRoute('market');
              }}
            />
          )}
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
        </Suspense>
        {route === 'analytics' && (
          <div>
            <div className="page-header">
              <div>
                <h1 className="page-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <BarChart3 size={22} color="var(--wada-accent-hi)" /> Ziyaretçi Analitiği (Yönetici)
                </h1>
                <p className="page-sub">Son 30 günün tekil ziyaretçi, cihaz (Mobil/Masaüstü), ülke/şehir ve trafik kaynağı özeti.</p>
              </div>
            </div>
            <div className="card" style={{ marginBottom: 14, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <input
                className="input"
                type="password"
                placeholder="ADMIN_ANALYTICS_KEY (tanımlıysa girin)"
                value={analyticsKey}
                onChange={(e) => setAnalyticsKey(e.target.value)}
                style={{ maxWidth: 320 }}
              />
              <button className="btn btn-primary" onClick={loadAnalyticsSummary}>Verileri Getir</button>
            </div>
            {analyticsErr && <div className="card" style={{ color: 'var(--wada-neg)' }}>{analyticsErr}</div>}
            {analyticsData && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div className="grid-4">
                  <div className="kpi-card">
                    <div className="kpi-label">Toplam Görüntüleme (30G)</div>
                    <div className="kpi-value">{analyticsData.total_visits}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Tekil Ziyaretçi</div>
                    <div className="kpi-value">{analyticsData.unique_visitors}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Mobil / Masaüstü</div>
                    <div className="kpi-value" style={{ fontSize: '1.05rem' }}>
                      {analyticsData.by_device?.Mobil || 0} / {analyticsData.by_device?.['Masaüstü'] || 0}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">En Çok Gelen Kaynak</div>
                    <div className="kpi-value" style={{ fontSize: '1.05rem' }}>
                      {Object.keys(analyticsData.by_referrer || {})[0] || '—'}
                    </div>
                  </div>
                </div>
                <div className="grid-3">
                  <div className="card">
                    <b>Ülke Dağılımı</b>
                    <div style={{ marginTop: 8, fontSize: '0.84rem' }}>
                      {Object.entries(analyticsData.by_country || {}).map(([k, v]: any) => (
                        <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0' }}>
                          <span>{k}</span><b>{v}</b>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="card">
                    <b>Şehir Dağılımı</b>
                    <div style={{ marginTop: 8, fontSize: '0.84rem' }}>
                      {Object.entries(analyticsData.by_city || {}).map(([k, v]: any) => (
                        <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0' }}>
                          <span>{k}</span><b>{v}</b>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="card">
                    <b>Trafik Kaynağı (Referrer)</b>
                    <div style={{ marginTop: 8, fontSize: '0.84rem' }}>
                      {Object.entries(analyticsData.by_referrer || {}).map(([k, v]: any) => (
                        <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0' }}>
                          <span>{k}</span><b>{v}</b>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      <nav className="mobile-bottom-nav" aria-label="Mobil Navigasyon">
        <button className={route === 'chat' ? 'mobile-tab-item active' : 'mobile-tab-item'} onClick={() => navigate('chat')}>
          <MessageSquare size={18} />
          <span>AI</span>
        </button>
        <button className={route === 'quick' ? 'mobile-tab-item active' : 'mobile-tab-item'} onClick={() => navigate('quick')}>
          <Zap size={18} />
          <span>Karar</span>
        </button>
        <button className={route === 'market' ? 'mobile-tab-item active' : 'mobile-tab-item'} onClick={() => navigate('market')}>
          <CandlestickChart size={18} />
          <span>Piyasa</span>
        </button>
        <button className={route === 'portfolio' ? 'mobile-tab-item active' : 'mobile-tab-item'} onClick={() => navigate('portfolio')}>
          <ShieldAlert size={18} />
          <span>Portföy</span>
        </button>
        <button className={mobileMenu ? 'mobile-tab-item active' : 'mobile-tab-item'} onClick={() => setMobileMenu((v) => !v)}>
          <Menu size={18} />
          <span>Menü</span>
        </button>
      </nav>
    </div>
  );
};
