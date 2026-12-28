import React, { useEffect, useState } from 'react';
import { ExternalLink, Download, Upload, Plus, Trash2 } from 'lucide-react';
import { apiGet, apiPost, TickerMeta } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';

interface NoteItem {
  id: string;
  ticker: string;
  title: string;
  content: string;
  createdAt: string;
}

const WL_KEY = 'bist_cloudrun_watchlist_v1';
const NOTES_KEY = 'bist_cloudrun_notes_v1';

interface Props {
  tickers: TickerMeta[];
  onJumpToMarket: (ticker: string) => void;
}

export const KapWatchlistView: React.FC<Props> = ({ tickers, onJumpToMarket }) => {
  const [tab, setTab] = useState<'kap' | 'watchlist'>('kap');
  const [kapTicker, setKapTicker] = useState('Tümü');
  const [kapItems, setKapItems] = useState<any[]>([]);
  const [loadingKap, setLoadingKap] = useState(false);

  const [watchlist, setWatchlist] = useState<string[]>(() => {
    try {
      const r = localStorage.getItem(WL_KEY);
      if (r) return JSON.parse(r);
    } catch {}
    return ['ASELS', 'THYAO', 'BIMAS', 'TUPRS'];
  });
  const [addSym, setAddSym] = useState('GARAN');

  const [notes, setNotes] = useState<NoteItem[]>(() => {
    try {
      const r = localStorage.getItem(NOTES_KEY);
      if (r) return JSON.parse(r);
    } catch {}
    return [];
  });
  const [noteTitle, setNoteTitle] = useState('');
  const [noteBody, setNoteBody] = useState('');
  const [syncMsg, setSyncMsg] = useState('');

  useEffect(() => {
    try {
      localStorage.setItem(WL_KEY, JSON.stringify(watchlist));
      localStorage.setItem(NOTES_KEY, JSON.stringify(notes));
    } catch {}
  }, [watchlist, notes]);

  useEffect(() => {
    setLoadingKap(true);
    apiGet<{ items: any[] }>(`/api/v1/kap/feed?ticker=${encodeURIComponent(kapTicker)}&days_back=7&limit=25`)
      .then((res) => setKapItems(res.items || []))
      .catch(() => setKapItems([]))
      .finally(() => setLoadingKap(false));
  }, [kapTicker]);

  function downloadBackup() {
    const payload = {
      exported_at: new Date().toISOString(),
      watchlist,
      notes,
      portfolio: JSON.parse(localStorage.getItem('bist_cloudrun_portfolio_v1') || '[]'),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bist_calisma_alani_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleImport(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const txt = await file.text();
      const parsed = JSON.parse(txt);
      if (Array.isArray(parsed.watchlist)) setWatchlist(parsed.watchlist);
      if (Array.isArray(parsed.notes)) setNotes(parsed.notes);
      if (Array.isArray(parsed.portfolio)) localStorage.setItem('bist_cloudrun_portfolio_v1', JSON.stringify(parsed.portfolio));
      await apiPost('/api/v1/workspace/sync', { backup_json: txt }).catch(() => {});
      setSyncMsg('Yedek başarıyla geri yüklendi.');
    } catch {
      setSyncMsg('Geçersiz JSON yedek dosyası.');
    }
  }

  return (
    <div>
      <PageHeaderWithGuide
        title="Canlı KAP Akışı, İzleme Listesi & Çalışma Alanı Yedeği"
        subtitle="Resmi kap.org.tr bildirim akışı, tarayıcıda + Upstash Redis'te kalıcı izleme listesi, analist notları ve tek tık JSON yedekleme."
        steps={[
          { title: '1. Canlı KAP Özel Durum Akışı', body: 'BIST 100 şirketlerinin son 7 günlük özel durum, yeni iş ilişkisi ve bilanço bildirimlerini resmi KAP bağlantısıyla izleyin.', targetId: 'guide-kap-feed', onEnter: () => setTab('kap') },
          { title: '2. İzleme Listesi, Notlar & JSON Yedek', body: 'İzleme listeniz ve notlarınız tarayıcıda anında saklanır; tek tıkla JSON indirip başka cihaza aktarabilirsiniz.', targetId: 'guide-kap-watchlist', onEnter: () => setTab('watchlist') },
        ]}
      />

      <div className="tabs">
        <button className={tab === 'kap' ? 'tab-btn active' : 'tab-btn'} onClick={() => setTab('kap')}>
          Canlı KAP Bildirim Akışı
        </button>
        <button className={tab === 'watchlist' ? 'tab-btn active' : 'tab-btn'} onClick={() => setTab('watchlist')}>
          İzleme Listesi, Not Defteri & Yedek
        </button>
      </div>

      {tab === 'kap' ? (
        <div id="guide-kap-feed">
          <div style={{ maxWidth: 320, marginBottom: 12 }}>
            <select className="select select-prominent" value={kapTicker} onChange={(e) => setKapTicker(e.target.value)}>
              <option value="Tümü">Tüm BIST 100 Şirketleri</option>
              {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
            </select>
          </div>
          {loadingKap && <div className="card">Canlı KAP bildirimleri getiriliyor...</div>}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {kapItems.map((it, idx) => (
              <div key={idx} className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6, flexWrap: 'wrap', gap: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <b style={{ color: 'var(--wada-accent-hi)' }}>{it.ticker}</b>
                    <span style={{ fontSize: '0.8rem', color: 'var(--wada-text-muted)' }}>{it.company_name}</span>
                    <span className="pill" style={{ background: 'var(--wada-sec-bg)', color: 'var(--wada-sec)' }}>{it.category}</span>
                  </div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--wada-text-muted)' }}>{it.time_str}</span>
                </div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem', marginBottom: 5 }}>{it.title}</div>
                <div style={{ fontSize: '0.82rem', color: 'var(--wada-text-sec)', marginBottom: 8 }}>{it.summary}</div>
                {it.kap_url && (
                  <a href={it.kap_url} target="_blank" rel="noreferrer" className="btn" style={{ padding: '4px 10px', fontSize: '0.76rem' }}>
                    Resmi KAP'ta Aç <ExternalLink size={12} />
                  </a>
                )}
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div id="guide-kap-watchlist" className="grid-2">
          <div className="card">
            <div style={{ fontWeight: 700, marginBottom: 10 }}>Takip Listem ({watchlist.length})</div>
            <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
              <select className="select" value={addSym} onChange={(e) => setAddSym(e.target.value)}>
                {tickers.map((t) => <option key={t.ticker} value={t.ticker}>{t.ticker} — {t.name}</option>)}
              </select>
              <button
                className="btn btn-primary"
                onClick={() => { if (!watchlist.includes(addSym)) setWatchlist((p) => [...p, addSym]); }}
              >
                <Plus size={14} /> Ekle
              </button>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {watchlist.map((sym) => {
                const meta = tickers.find((t) => t.ticker === sym);
                return (
                  <div key={sym} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 12px', borderRadius: 9, background: 'var(--wada-bg)', border: '1px solid var(--wada-border)' }}>
                    <div>
                      <b style={{ color: 'var(--wada-accent-hi)' }}>{sym}</b>
                      <div style={{ fontSize: '0.78rem', color: 'var(--wada-text-muted)' }}>{meta?.name || sym}</div>
                    </div>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button className="btn" onClick={() => onJumpToMarket(sym)}>Analiz Et</button>
                      <button className="btn" onClick={() => setWatchlist((p) => p.filter((x) => x !== sym))}><Trash2 size={13} /></button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="card">
              <div style={{ fontWeight: 700, marginBottom: 10 }}>Analist Not Defteri</div>
              <input className="input" placeholder="Not Başlığı" value={noteTitle} onChange={(e) => setNoteTitle(e.target.value)} style={{ marginBottom: 8 }} />
              <textarea className="textarea" rows={3} placeholder="Bilanço veya katalizör notunuz..." value={noteBody} onChange={(e) => setNoteBody(e.target.value)} style={{ marginBottom: 8 }} />
              <button
                className="btn btn-primary"
                onClick={() => {
                  if (!noteBody.trim()) return;
                  setNotes((p) => [{ id: `n_${Date.now()}`, ticker: addSym, title: noteTitle || `${addSym} Notu`, content: noteBody, createdAt: new Date().toLocaleDateString('tr-TR') }, ...p]);
                  setNoteTitle('');
                  setNoteBody('');
                }}
              >
                Notu Kaydet
              </button>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 12 }}>
                {notes.map((n) => (
                  <div key={n.id} style={{ padding: '10px 12px', borderRadius: 8, background: 'var(--wada-bg)', border: '1px solid var(--wada-border)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 4 }}>
                      <b style={{ color: 'var(--wada-accent-hi)' }}>{n.title}</b>
                      <button className="btn" style={{ padding: '2px 6px' }} onClick={() => setNotes((p) => p.filter((x) => x.id !== n.id))}><Trash2 size={12} /></button>
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--wada-text-sec)', whiteSpace: 'pre-wrap' }}>{n.content}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <div style={{ fontWeight: 700, marginBottom: 8 }}>Çalışma Alanı Yedeği (JSON)</div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button className="btn btn-primary" onClick={downloadBackup}><Download size={14} /> Yedeği İndir (.json)</button>
                <label className="btn" style={{ cursor: 'pointer' }}>
                  <Upload size={14} /> Yedekten Yükle
                  <input type="file" accept=".json" onChange={handleImport} style={{ display: 'none' }} />
                </label>
              </div>
              {syncMsg && <div style={{ fontSize: '0.8rem', color: 'var(--wada-pos)', marginTop: 8 }}>{syncMsg}</div>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
