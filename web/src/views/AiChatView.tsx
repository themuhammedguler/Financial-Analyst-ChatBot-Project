import React, { useState, useRef, useEffect, useLayoutEffect } from 'react';
import { ArrowUp, RotateCcw, ThumbsUp, ThumbsDown, ExternalLink, ChevronDown } from 'lucide-react';
import { apiPost, streamAskSSE, StreamDonePayload } from '../api/client';

interface ChatMsg {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  modelLabel?: string;
  traceId?: string;
  docs?: StreamDonePayload['docs'];
  structuredSources?: StreamDonePayload['structured_sources'];
  guardBadge?: string;
  feedback?: 1 | -1;
}

const STARTERS = [
  { label: 'THYAO vs PGSUS — DuPont & Kaldıraç Düellosu', prompt: 'THYAO ile PGSUS hisselerini DuPont kârlılık marjları, net kâr marjı, finansal kaldıraç ve Altman Z-skoru açısından karşılaştır.' },
  { label: 'AKBNK vs GARAN — Bankacılık Rasyo & BDDK', prompt: 'AKBNK ile GARAN bankalarını BDDK ROE, net kâr marjı ve kaldıraç açısından kıyasla.' },
  { label: 'ASELS — TMS 29 Reel Kârlılık & Değerleme', prompt: 'ASELS hissesinin güncel TMS 29 reel ROE, F/K, PD/DD ve bilanço risk profilini yorumla.' },
  { label: 'IIH, AFA, AFT — TEFAS Stopaj Neti & Sharpe', prompt: 'IIH, AFA ve AFT TEFAS yatırım fonlarını stopaj sonrası 1 yıllık net getiri, Sharpe oranı ve risk açısından kıyasla.' },
  { label: 'Tüpraş\'a (TUPRS) yatırım yapmak istiyorum, sence mantıklı mı?', prompt: 'Tüpraş (TUPRS) hissesine yatırım yapmak istiyorum, sence mantıklı mı? Güncel TMS 29 kârlılığı, değerleme çarpanları, temettü ve riskleri açısından objektif değerlendir.' },
  { label: 'Tofaş (TOASO) hissesine şu an girmek mantıklı mı?', prompt: 'Tofaş (TOASO) hissesine şu an yatırım yapmak mantıklı mı? Bilanço sağlığı, marj trendi, değerleme ve olası riskleri açısından objektif yorumla.' },
];

function renderInline(text: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={i}
          style={{
            background: 'var(--wada-elevated)',
            padding: '1px 5px',
            borderRadius: 5,
            fontSize: '0.84em',
            color: 'var(--wada-sec)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

const CleanMarkdown: React.FC<{ text: string }> = ({ text }) => {
  const lines = text.split('\n');
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];
  let tableLines: string[] = [];

  const flushList = (key: string) => {
    if (!listItems.length) return;
    blocks.push(
      <ul key={key}>
        {listItems.map((it, idx) => (
          <li key={idx}>{renderInline(it)}</li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  const flushTable = (key: string) => {
    if (tableLines.length < 2) {
      tableLines.forEach((l, idx) => blocks.push(<p key={`${key}_p_${idx}`}>{renderInline(l)}</p>));
      tableLines = [];
      return;
    }
    const parseRow = (r: string) =>
      r
        .trim()
        .replace(/^\|/, '')
        .replace(/\|$/, '')
        .split('|')
        .map((c) => c.trim());
    const header = parseRow(tableLines[0]);
    const bodyRows = tableLines
      .slice(1)
      .filter((l) => !/^\|?[\s:-]+\|/.test(l.trim()))
      .map(parseRow);
    blocks.push(
      <div key={key} className="table-wrap" style={{ margin: '10px 0' }}>
        <table className="wada-table">
          <thead>
            <tr>{header.map((h, i) => <th key={i}>{renderInline(h)}</th>)}</tr>
          </thead>
          <tbody>
            {bodyRows.map((row, rIdx) => (
              <tr key={rIdx}>
                {row.map((cell, cIdx) => <td key={cIdx}>{renderInline(cell)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>,
    );
    tableLines = [];
  };

  lines.forEach((rawLine, idx) => {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      flushList(`fl_${idx}`);
      tableLines.push(trimmed);
      return;
    }
    flushTable(`ft_${idx}`);

    if (!trimmed) {
      flushList(`fl_e_${idx}`);
      return;
    }
    if (trimmed.startsWith('### ')) {
      flushList(`fl_h3_${idx}`);
      blocks.push(<h4 key={`h3_${idx}`}>{renderInline(trimmed.slice(4))}</h4>);
      return;
    }
    if (trimmed.startsWith('## ')) {
      flushList(`fl_h2_${idx}`);
      blocks.push(<h3 key={`h2_${idx}`}>{renderInline(trimmed.slice(3))}</h3>);
      return;
    }
    if (/^[-*•]\s+/.test(trimmed)) {
      listItems.push(trimmed.replace(/^[-*•]\s+/, ''));
      return;
    }
    flushList(`fl_p_${idx}`);
    blocks.push(<p key={`p_${idx}`}>{renderInline(trimmed)}</p>);
  });

  flushList('fl_end');
  flushTable('ft_end');

  return <>{blocks}</>;
};

export const AiChatView: React.FC = () => {
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState('');
  const [provider, setProvider] = useState<'mg_llm' | 'gemini'>('mg_llm');
  const [streaming, setStreaming] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const isExpanded = input.length > 110 || input.includes('\n');

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    const maxH = 340;
    const needed = el.scrollHeight + 4;
    const nextH = Math.min(needed, maxH);
    el.style.height = `${Math.max(isExpanded ? 64 : 32, nextH)}px`;
    if (needed <= maxH) {
      el.style.overflowY = 'hidden';
      el.scrollTop = 0;
    } else {
      el.style.overflowY = 'auto';
    }
  }, [input, isExpanded]);

  async function sendQuestion(rawQ: string) {
    const q = rawQ.trim();
    if (!q || streaming) return;
    setInput('');
    const userMsg: ChatMsg = { id: `u_${Date.now()}`, role: 'user', content: q };
    const assistantId = `a_${Date.now() + 1}`;
    const historyPayload = messages.slice(-8).map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: assistantId, role: 'assistant', content: '', modelLabel: provider === 'mg_llm' ? 'MG LLM v3.1' : 'Gemini 3.5 Flash' },
    ]);
    setStreaming(true);

    let acc = '';
    await streamAskSSE(
      { question: q, provider, chat_history: historyPayload },
      {
        onToken: (chunk) => {
          acc += chunk;
          setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, content: acc } : m)));
        },
        onDone: (done) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: done.final_text || acc || 'Yanıt oluşturulamadı.',
                    traceId: done.trace_id,
                    modelLabel: done.model_label === 'MG LLM' ? 'MG LLM v3.1' : done.model_label,
                    docs: done.docs,
                    structuredSources: done.structured_sources,
                    guardBadge: done.guard_result?.status_badge,
                  }
                : m,
            ),
          );
          setStreaming(false);
        },
        onError: (errMsg) => {
          setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, content: `Hata: ${errMsg}` } : m)));
          setStreaming(false);
        },
      },
    );
  }

  async function sendFeedback(msg: ChatMsg, rating: 1 | -1, prevQ: string) {
    if (msg.feedback || !msg.traceId) return;
    setMessages((prev) => prev.map((m) => (m.id === msg.id ? { ...m, feedback: rating } : m)));
    try {
      await apiPost('/api/v1/feedback', {
        trace_id: msg.traceId,
        rating,
        question: prevQ,
        answer: msg.content,
        provider,
        model: msg.modelLabel || 'MG LLM v3.1',
      });
    } catch {
      // non-blocking
    }
  }

  return (
    <div className="chat-shell">
      {messages.length > 0 && (
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 4 }}>
          <button
            className="btn"
            style={{ padding: '5px 10px', fontSize: '0.76rem' }}
            disabled={streaming}
            onClick={() => setMessages([])}
            title="Sohbeti Temizle"
          >
            <RotateCcw size={13} /> Temizle
          </button>
        </div>
      )}

      <div className="chat-thread">
        {messages.length === 0 ? (
          <div className="chat-hero">
            <img
              src="/brand/avatar.png"
              alt="BIST Finansal Analist Asistanı Logosu"
              className="chat-hero-avatar"
            />
            <div>
              <span className="pill" style={{ background: 'var(--wada-accent-bg)', color: 'var(--wada-accent-hi)', border: '1px solid var(--wada-accent-border)' }}>
                {provider === 'mg_llm' ? 'MG LLM v3.1' : 'Gemini 3.5 Flash'}
              </span>
            </div>
            <h2 className="chat-hero-title">
              Bugün hangi BIST hissesini veya TEFAS fonunu analiz edelim?
            </h2>
            <div className="grid-2 chat-hero-starters">
              {STARTERS.map((s) => (
                <button key={s.label} className="starter-chip" onClick={() => sendQuestion(s.prompt)}>
                  {s.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m, idx) => {
            const prevUserQ = idx > 0 && messages[idx - 1].role === 'user' ? messages[idx - 1].content : '';
            if (m.role === 'user') {
              return (
                <div key={m.id} className="chat-row-user">
                  <div className="chat-bubble-user">{m.content}</div>
                </div>
              );
            }
            return (
              <div key={m.id} className="chat-row-ai">
                <img src="/brand/avatar.png" alt="MG LLM" className="chat-ai-avatar" />
                <div className="chat-bubble-ai">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-accent-hi)' }}>
                      {m.modelLabel || 'MG LLM v3.1'}
                    </span>
                    {m.guardBadge && (
                      <span className="pill" style={{ background: 'rgba(95,168,133,0.12)', color: 'var(--wada-pos)', fontSize: '0.68rem' }}>
                        {m.guardBadge}
                      </span>
                    )}
                  </div>

                  {m.content ? (
                    <CleanMarkdown text={m.content} />
                  ) : (
                    <span style={{ color: 'var(--wada-text-muted)', fontSize: '0.88rem' }}>
                      Bilanço ve fon verileri inceleniyor...
                    </span>
                  )}

                  {((m.docs && m.docs.length > 0) || (m.structuredSources && m.structuredSources.length > 0)) && (
                    <details style={{ marginTop: 12 }}>
                      <summary style={{ cursor: 'pointer', fontSize: '0.78rem', color: 'var(--wada-accent-hi)', fontWeight: 600 }}>
                        Kaynaklar ({(m.docs?.length || 0) + (m.structuredSources?.length || 0)})
                      </summary>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
                        {m.structuredSources?.map((src, sIdx) => (
                          <div key={`st_${sIdx}`} style={{ padding: '8px 10px', borderRadius: 8, background: 'var(--wada-surface)', border: '1px solid var(--wada-border)', fontSize: '0.79rem' }}>
                            <b>{src.badge}</b> · {src.title}{' '}
                            {src.url && (
                              <a href={src.url} target="_blank" rel="noreferrer" style={{ color: 'var(--wada-accent-hi)', marginLeft: 6 }}>
                                Kaynağa Git <ExternalLink size={11} />
                              </a>
                            )}
                            <div style={{ color: 'var(--wada-text-muted)', marginTop: 2 }}>{src.detail}</div>
                          </div>
                        ))}
                        {m.docs?.map((d, dIdx) => (
                          <div key={`dc_${dIdx}`} style={{ padding: '8px 10px', borderRadius: 8, background: 'var(--wada-surface)', border: '1px solid var(--wada-border)', fontSize: '0.79rem' }}>
                            <b>{d.company || 'KAP PDF'}</b> · <code>{d.file_name}</code> (Sayfa {d.page})
                            {d.kap_url && (
                              <a href={d.kap_url} target="_blank" rel="noreferrer" style={{ color: 'var(--wada-accent-hi)', marginLeft: 6 }}>
                                Resmi KAP <ExternalLink size={11} />
                              </a>
                            )}
                            <div style={{ color: 'var(--wada-text-muted)', marginTop: 2, fontStyle: 'italic' }}>"{d.snippet}..."</div>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

                  {!streaming && m.traceId && (
                    <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 10 }}>
                      <button
                        className="btn btn-pos"
                        style={{ padding: '5px 10px', fontSize: '0.76rem' }}
                        disabled={m.feedback !== undefined}
                        onClick={() => sendFeedback(m, 1, prevUserQ)}
                      >
                        <ThumbsUp size={12} /> {m.feedback === 1 ? 'Kaydedildi' : 'Faydalı'}
                      </button>
                      <button
                        className="btn btn-neg"
                        style={{ padding: '5px 10px', fontSize: '0.76rem' }}
                        disabled={m.feedback !== undefined}
                        onClick={() => sendFeedback(m, -1, prevUserQ)}
                      >
                        <ThumbsDown size={12} /> {m.feedback === -1 ? 'Kaydedildi' : 'Eksik'}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      <div className="chat-composer-sticky">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          className={isExpanded ? 'chat-composer-pill expanded' : 'chat-composer-pill'}
        >
          <textarea
            ref={textareaRef}
            className="chat-composer-input"
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendQuestion(input);
              }
            }}
            placeholder="Hisse, bilanço veya TEFAS fonu hakkında bir soru sorun..."
            disabled={streaming}
          />
          <div className="chat-composer-actions">
            <button
              type="button"
              className="chat-inline-model-btn"
              onClick={() => setProvider((p) => (p === 'mg_llm' ? 'gemini' : 'mg_llm'))}
              title="Tıklayarak MG LLM v3.1 / Gemini 3.5 Flash arasında geçiş yapın"
              disabled={streaming}
            >
              <span>{provider === 'mg_llm' ? 'MG LLM v3.1' : 'Gemini 3.5 Flash'}</span>
              <ChevronDown size={13} />
            </button>
            <button
              type="submit"
              className="chat-send-circle"
              disabled={streaming || !input.trim()}
              aria-label="Gönder"
            >
              <ArrowUp size={20} strokeWidth={2.5} />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
