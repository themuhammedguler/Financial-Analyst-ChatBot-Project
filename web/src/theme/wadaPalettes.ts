export type WadaPaletteId = 'wada_294' | 'wada_172' | 'wada_145';

export interface WadaPalette {
  id: WadaPaletteId;
  label: string;
  shortLabel: string;
  isLight: boolean;
  swatches: [string, string, string, string];
  bg: string;
  sidebar: string;
  surface: string;
  elevated: string;
  border: string;
  borderStrong: string;
  accent: string;
  accentHi: string;
  accentBg: string;
  accentBorder: string;
  sec: string;
  secBg: string;
  tert: string;
  text: string;
  textSec: string;
  textMuted: string;
  onAccent: string;
  pos: string;
  neg: string;
  warn: string;
  series: string[];
}

export const WADA_PALETTES: Record<WadaPaletteId, WadaPalette> = {
  wada_294: {
    id: 'wada_294',
    label: 'Wada #294 — Aizome İndigo & Altın',
    shortLabel: 'Wada #294 · Aizome & Altın',
    isLight: false,
    swatches: ['#1A2130', '#DF9E5B', '#88B3CE', '#5FA885'],
    bg: '#111622',
    sidebar: '#151B28',
    surface: '#1A2130',
    elevated: '#222B3D',
    border: '#2B364B',
    borderStrong: '#3B4963',
    accent: '#C88746',
    accentHi: '#DF9E5B',
    accentBg: 'rgba(200, 135, 70, 0.16)',
    accentBorder: 'rgba(223, 158, 91, 0.48)',
    sec: '#88B3CE',
    secBg: 'rgba(136, 179, 206, 0.14)',
    tert: '#B89B96',
    text: '#F3EFE6',
    textSec: '#D0CCC2',
    textMuted: '#B8B4AC',
    onAccent: '#FFFFFF',
    pos: '#5FA885',
    neg: '#CF6056',
    warn: '#D9A44E',
    series: ['#DF9E5B', '#88B3CE', '#5FA885', '#B89B96', '#D9A44E', '#CF6056'],
  },
  wada_172: {
    id: 'wada_172',
    label: 'Wada #172 — Sıcak Bazalt & Terracotta',
    shortLabel: 'Wada #172 · Bazalt & Terracotta',
    isLight: false,
    swatches: ['#211F1D', '#D97A5C', '#8FB399', '#A9C6D9'],
    bg: '#151413',
    sidebar: '#1B1918',
    surface: '#211F1D',
    elevated: '#2B2825',
    border: '#36322E',
    borderStrong: '#4A443F',
    accent: '#C26346',
    accentHi: '#D97A5C',
    accentBg: 'rgba(194, 99, 70, 0.17)',
    accentBorder: 'rgba(217, 122, 92, 0.48)',
    sec: '#8FB399',
    secBg: 'rgba(143, 179, 153, 0.15)',
    tert: '#A9C6D9',
    text: '#F4EEE4',
    textSec: '#D4CCC0',
    textMuted: '#B8B4AC',
    onAccent: '#FFFFFF',
    pos: '#5FA885',
    neg: '#CF6056',
    warn: '#D6A04B',
    series: ['#D97A5C', '#8FB399', '#A9C6D9', '#D6A04B', '#C89F9C', '#CF6056'],
  },
  wada_145: {
    id: 'wada_145',
    label: 'Wada #145 — Washi Kağıdı & Çivit Mürekkep',
    shortLabel: 'Wada #145 · Washi Açık Tema',
    isLight: true,
    swatches: ['#F5EFE4', '#1F3A52', '#B85338', '#2E7D5B'],
    bg: '#F5EFE4',
    sidebar: '#ECE4D5',
    surface: '#FAF6EE',
    elevated: '#E4DAC8',
    border: '#D2C6B2',
    borderStrong: '#B5A58D',
    accent: '#1F3A52',
    accentHi: '#B85338',
    accentBg: 'rgba(31, 58, 82, 0.10)',
    accentBorder: 'rgba(31, 58, 82, 0.34)',
    sec: '#2D5F7C',
    secBg: 'rgba(45, 95, 124, 0.11)',
    tert: '#7A5C52',
    text: '#1B2026',
    textSec: '#363D46',
    textMuted: '#555D68',
    onAccent: '#FAF6EE',
    pos: '#2E7D5B',
    neg: '#B8443A',
    warn: '#A66E14',
    series: ['#1F3A52', '#B85338', '#2E7D5B', '#7A5C52', '#A66E14', '#B8443A'],
  },
};

const STORAGE_KEY = 'bist_wada_palette_id';

export function loadSavedPaletteId(): WadaPaletteId {
  try {
    const raw = localStorage.getItem(STORAGE_KEY) as WadaPaletteId | null;
    if (raw && raw in WADA_PALETTES) return raw;
  } catch {
    // ignore
  }
  return 'wada_294';
}

export function applyPaletteToDocument(id: WadaPaletteId): WadaPalette {
  const p = WADA_PALETTES[id] || WADA_PALETTES.wada_294;
  const r = document.documentElement.style;
  r.setProperty('--wada-bg', p.bg);
  r.setProperty('--wada-sidebar', p.sidebar);
  r.setProperty('--wada-surface', p.surface);
  r.setProperty('--wada-elevated', p.elevated);
  r.setProperty('--wada-border', p.border);
  r.setProperty('--wada-border-strong', p.borderStrong);
  r.setProperty('--wada-accent', p.accent);
  r.setProperty('--wada-accent-hi', p.accentHi);
  r.setProperty('--wada-accent-bg', p.accentBg);
  r.setProperty('--wada-accent-border', p.accentBorder);
  r.setProperty('--wada-sec', p.sec);
  r.setProperty('--wada-sec-bg', p.secBg);
  r.setProperty('--wada-tert', p.tert);
  r.setProperty('--wada-text', p.text);
  r.setProperty('--wada-text-sec', p.textSec);
  r.setProperty('--wada-text-muted', p.textMuted);
  r.setProperty('--wada-on-accent', p.onAccent);
  r.setProperty('--wada-pos', p.pos);
  r.setProperty('--wada-neg', p.neg);
  r.setProperty('--wada-warn', p.warn);
  document.documentElement.dataset.theme = p.isLight ? 'light' : 'dark';
  const themeMeta = document.querySelector('meta[name="theme-color"]');
  if (themeMeta) {
    themeMeta.setAttribute('content', p.bg);
  }
  try {
    localStorage.setItem(STORAGE_KEY, p.id);
  } catch {
    // ignore
  }
  return p;
}
