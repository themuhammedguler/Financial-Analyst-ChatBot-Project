import React, { useEffect, useState } from 'react';
import { Lightbulb, ChevronLeft, ChevronRight, X, Crosshair } from 'lucide-react';

export interface GuideStep {
  title: string;
  body: string;
  targetId?: string;
  onEnter?: () => void;
}

interface PageGuideProps {
  title: string;
  subtitle: string;
  steps: GuideStep[];
}

function clearGuideHighlights() {
  document.querySelectorAll('.guide-highlight-target').forEach((el) => {
    el.classList.remove('guide-highlight-target');
    el.removeAttribute('data-guide-badge');
  });
}

export const PageHeaderWithGuide: React.FC<PageGuideProps> = ({ title, subtitle, steps }) => {
  const [open, setOpen] = useState(false);
  const [idx, setIdx] = useState(0);
  const total = Math.max(1, steps.length);
  const curr = steps[Math.min(idx, total - 1)] || { title, body: subtitle };
  const pct = Math.round(((idx + 1) / total) * 100);

  useEffect(() => {
    clearGuideHighlights();
    if (!open) return;

    curr.onEnter?.();

    const timer = window.setTimeout(() => {
      if (!curr.targetId) return;
      const el = document.getElementById(curr.targetId);
      if (!el) return;
      el.classList.add('guide-highlight-target');
      el.setAttribute('data-guide-badge', `İpucu ${idx + 1}/${total}`);
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 80);

    return () => {
      window.clearTimeout(timer);
      clearGuideHighlights();
    };
  }, [open, idx, curr.targetId, total]);

  return (
    <div className="page-header">
      <div>
        <h1 className="page-title">{title}</h1>
        {subtitle && <p className="page-sub">{subtitle}</p>}
      </div>
      <div>
        <button className={open ? 'btn btn-primary' : 'btn'} onClick={() => setOpen((v) => !v)}>
          <Lightbulb size={15} color={open ? 'var(--wada-on-accent)' : 'var(--wada-accent-hi)'} />
          <span>
            İpucu ({idx + 1}/{total})
          </span>
        </button>
        {open && (
          <div className="guide-popover">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--wada-accent-hi)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'flex', alignItems: 'center', gap: 5 }}>
                <Lightbulb size={14} /> Sayfa Rehberi
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span className="pill" style={{ background: 'var(--wada-elevated)', color: 'var(--wada-sec)', border: '1px solid var(--wada-border)' }}>
                  {idx + 1} / {total}
                </span>
                <button
                  onClick={() => setOpen(false)}
                  aria-label="Kapat"
                  style={{ background: 'transparent', border: 'none', color: 'var(--wada-text-muted)', cursor: 'pointer', padding: 2 }}
                >
                  <X size={15} />
                </button>
              </div>
            </div>
            <div style={{ height: 4, background: 'var(--wada-elevated)', borderRadius: 99, overflow: 'hidden', marginBottom: 10 }}>
              <div style={{ width: `${pct}%`, height: '100%', background: 'linear-gradient(90deg, var(--wada-accent), var(--wada-pos))' }} />
            </div>
            <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--wada-text)', marginBottom: 6 }}>{curr.title}</div>
            <div style={{ fontSize: '0.82rem', color: 'var(--wada-text-sec)', lineHeight: 1.52, marginBottom: 10 }}>{curr.body}</div>
            {curr.targetId && (
              <div style={{ fontSize: '0.73rem', color: 'var(--wada-accent-hi)', display: 'flex', alignItems: 'center', gap: 5, marginBottom: 12 }}>
                <Crosshair size={13} /> İlgili alan ekranda çerçevelenerek gösteriliyor
              </div>
            )}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <button className="btn" disabled={idx <= 0} onClick={() => setIdx((i) => Math.max(0, i - 1))}>
                <ChevronLeft size={14} /> Önceki
              </button>
              <button
                className={idx < total - 1 ? 'btn btn-primary' : 'btn'}
                disabled={idx >= total - 1}
                onClick={() => setIdx((i) => Math.min(total - 1, i + 1))}
              >
                Sonraki <ChevronRight size={14} />
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
