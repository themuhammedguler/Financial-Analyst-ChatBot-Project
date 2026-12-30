import React, { useState, useRef, useEffect, useLayoutEffect } from 'react';
import { ArrowUp, ThumbsUp, ThumbsDown, ExternalLink, ChevronDown, History, Plus, Trash2, Zap, Check } from 'lucide-react';
import { apiPost, streamAskSSE, StreamDonePayload, StreamStatusPayload } from '../api/client';

interface ChatMsg {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  modelLabel?: string;
  traceId?: string;
  docs?: StreamDonePayload['docs'];
  structuredSources?: StreamDonePayload['structured_sources'];
  guardBadge?: string;
  detailsMarkdown?: string;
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
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return <em key={i}>{part.slice(1, -1)}</em>;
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
    if (/^[-*_]{3,}$/.test(trimmed)) {
      flushList(`fl_hr_${idx}`);
      blocks.push(<hr key={`hr_${idx}`} className="chat-hr" />);
      return;
    }
    if (trimmed.startsWith('#### ')) {
      flushList(`fl_h4_${idx}`);
      blocks.push(<h5 key={`h4_${idx}`} className="chat-h4">{renderInline(trimmed.slice(5))}</h5>);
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
    if (trimmed.startsWith('# ')) {
      flushList(`fl_h1_${idx}`);
      blocks.push(<h3 key={`h1_${idx}`}>{renderInline(trimmed.slice(2))}</h3>);
      return;
    }
    if (trimmed.startsWith('> ')) {
      flushList(`fl_bq_${idx}`);
      blocks.push(<blockquote key={`bq_${idx}`} className="chat-blockquote">{renderInline(trimmed.slice(2))}</blockquote>);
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

interface ChatSession {
  id: string;
  title: string;
  updatedAt: string;
  messages: ChatMsg[];
}

const SESSIONS_LS_KEY = 'bist_cloudrun_chat_sessions_v1';

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_LS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed.slice(0, 20);
    }
  } catch {
    // ignore
  }
  return [];
}

function saveSessions(sessions: ChatSession[]) {
  try {
    localStorage.setItem(SESSIONS_LS_KEY, JSON.stringify(sessions.slice(0, 20)));
  } catch {
    // ignore
  }
}

export const AiChatView: React.FC = () => {
  const [sessions, setSessions] = useState<ChatSession[]>(() => loadSessions());
  const [activeSessionId, setActiveSessionId] = useState<string>(() => {
    const existing = loadSessions();
    return existing.length > 0 ? existing[0].id : `s_${Date.now()}`;
  });
  const [messages, setMessages] = useState<ChatMsg[]>(() => {
    const existing = loadSessions();
    return existing.length > 0 ? existing[0].messages : [];
  });
  const [historyOpen, setHistoryOpen] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [input, setInput] = useState('');
  const [provider, setProvider] = useState<'mg_llm' | 'gemini'>('mg_llm');
  const [streaming, setStreaming] = useState(false);
  const [statusInfo, setStatusInfo] = useState<StreamStatusPayload | null>(null);
  const [pendingQuestion, setPendingQuestion] = useState('');
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const isExpanded = input.length > 110 || input.includes('\n');

  useEffect(() => {
    if (!messages.length) return;
    const firstUser = messages.find((m) => m.role === 'user')?.content || 'Yeni Sohbet';
    const title = firstUser.length > 48 ? `${firstUser.slice(0, 48)}...` : firstUser;
    const nowStr = new Date().toLocaleTimeString('tr-TR', { hour: '2-digit', minute: '2-digit' });
    setSessions((prev) => {
      const others = prev.filter((s) => s.id !== activeSessionId);
      const next: ChatSession[] = [{ id: activeSessionId, title, updatedAt: nowStr, messages }, ...others].slice(0, 20);
      saveSessions(next);
      return next;
    });
  }, [messages, activeSessionId]);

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

  function startNewChat() {
    abortRef.current?.abort();
    setStreaming(false);
    setStatusInfo(null);
    setActiveSessionId(`s_${Date.now()}`);
    setMessages([]);
    setHistoryOpen(false);
  }

  function openSession(sess: ChatSession) {
    if (streaming) return;
    setActiveSessionId(sess.id);
    setMessages(sess.messages);
    setHistoryOpen(false);
  }

  function deleteSession(id: string) {
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      saveSessions(next);
      return next;
    });
    if (id === activeSessionId) {
      setActiveSessionId(`s_${Date.now()}`);
      setMessages([]);
    }
  }

  async function sendQuestion(rawQ: string, overrideProvider?: 'mg_llm' | 'gemini', baseMessages?: ChatMsg[]) {
    const q = rawQ.trim();
    if (!q || (streaming && !overrideProvider)) return;
    setInput('');

    const effProvider = overrideProvider || provider;
    if (overrideProvider) setProvider(overrideProvider);

    const priorMsgs = baseMessages ?? messages;
    const userMsg: ChatMsg = { id: `u_${Date.now()}`, role: 'user', content: q };
    const assistantId = `a_${Date.now() + 1}`;
    const historyPayload = priorMsgs.slice(-8).map((m) => ({ role: m.role, content: m.content }));
    setMessages([
      ...priorMsgs,
      userMsg,
      { id: assistantId, role: 'assistant', content: '', modelLabel: effProvider === 'mg_llm' ? 'MG LLM v3.1' : 'Gemini 3.5 Flash' },
    ]);
    setPendingQuestion(q);
    setStreaming(true);
    setStatusInfo({
      message: effProvider === 'mg_llm'
        ? 'MG LLM v3.1 (Modal L4) bağlanıyor · GPU uykudaysa uyanması 20–40 sn sürebilir...'
        : '100/100 KAP bilançoları ve canlı veriler taranıyor...',
      allow_gemini_fallback: effProvider === 'mg_llm',
    });

    const controller = new AbortController();
    abortRef.current = controller;

    let acc = '';
    await streamAskSSE(
      { question: q, provider: effProvider, chat_history: historyPayload },
      {
        onStatus: (st) => {
          setStatusInfo(st);
        },
        onToken: (chunk) => {
          acc += chunk;
          setStatusInfo(null);
          setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, content: acc } : m)));
        },
        onDone: (done) => {
          setStatusInfo(null);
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
                    detailsMarkdown: done.details_markdown || undefined,
                  }
                : m,
            ),
          );
          setStreaming(false);
        },
        onError: (errMsg) => {
          setStatusInfo(null);
          setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, content: `Hata: ${errMsg}` } : m)));
          setStreaming(false);
        },
      },
      controller.signal,
    );
  }

  function fallbackToGeminiNow() {
    if (!pendingQuestion) return;
    abortRef.current?.abort();
    const cleaned = messages.slice(0, -2);
    setStreaming(false);
    sendQuestion(pendingQuestion, 'gemini', cleaned);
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
      {(messages.length > 0 || sessions.length > 0) && (
        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 6, marginBottom: 4, position: 'relative' }}>
          {sessions.length > 0 && (
            <button
              type="button"
              className="btn"
              style={{ padding: '5px 10px', fontSize: '0.76rem' }}
              onClick={() => setHistoryOpen((v) => !v)}
              title="Geçmiş Sohbetler"
            >
              <History size={13} /> Geçmiş ({sessions.length})
            </button>
          )}
          {messages.length > 0 && (
            <button
              type="button"
              className="btn"
              style={{ padding: '5px 10px', fontSize: '0.76rem' }}
              onClick={startNewChat}
              title="Yeni Sohbet Başlat"
            >
              <Plus size={13} /> Yeni Sohbet
            </button>
          )}

          {historyOpen && (
            <div
              className="card"
              style={{
                position: 'absolute',
                top: 36,
                right: 0,
                width: 320,
                maxWidth: '90vw',
                maxHeight: 340,
                overflowY: 'auto',
                zIndex: 50,
                padding: 10,
                boxShadow: '0 12px 32px rgba(0,0,0,0.42)',
              }}
            >
              <div style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--wada-text-muted)', marginBottom: 8 }}>
                Kayıtlı Sohbetler (Tarayıcıda Saklanır)
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {sessions.map((s) => (
                  <div
                    key={s.id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 8,
                      padding: '7px 9px',
                      borderRadius: 8,
                      background: s.id === activeSessionId ? 'var(--wada-accent-bg)' : 'var(--wada-bg)',
                      border: s.id === activeSessionId ? '1px solid var(--wada-accent-border)' : '1px solid var(--wada-border)',
                      cursor: 'pointer',
                    }}
                    onClick={() => openSession(s)}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--wada-text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {s.title}
                      </div>
                      <div style={{ fontSize: '0.7rem', color: 'var(--wada-text-muted)' }}>
                        {s.updatedAt} · {Math.ceil(s.messages.length / 2)} soru
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: '3px 6px' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteSession(s.id);
                      }}
                      aria-label="Sohbeti Sil"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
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
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8, alignItems: 'flex-start' }}>
                      <span style={{ color: 'var(--wada-text-muted)', fontSize: '0.86rem' }}>
                        {statusInfo?.message || 'Bilanço ve fon verileri inceleniyor...'}
                      </span>
                      {streaming && statusInfo?.allow_gemini_fallback && (
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: '5px 11px', fontSize: '0.77rem', borderColor: 'var(--wada-accent-border)', color: 'var(--wada-accent-hi)' }}
                          onClick={fallbackToGeminiNow}
                        >
                          <Zap size={13} /> Beklemeden Gemini 3.5 Flash ile yanıtla
                        </button>
                      )}
                    </div>
                  )}

                  {m.detailsMarkdown && (
                    <details style={{ marginTop: 10 }}>
                      <summary style={{ cursor: 'pointer', fontSize: '0.78rem', color: 'var(--wada-sec)', fontWeight: 600 }}>
                        Detaylı Piyasa & 3 Dönem KAP Tablosunu Gör
                      </summary>
                      <div style={{ marginTop: 8, padding: '10px 12px', borderRadius: 10, background: 'var(--wada-surface)', border: '1px solid var(--wada-border)', fontSize: '0.84rem' }}>
                        <CleanMarkdown text={m.detailsMarkdown} />
                      </div>
                    </details>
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
            <div style={{ position: 'relative' }}>
              <button
                type="button"
                className="chat-inline-model-btn"
                onClick={() => setModelMenuOpen((v) => !v)}
                onBlur={() => window.setTimeout(() => setModelMenuOpen(false), 160)}
                title="Yapay zekâ modelini seçin"
                disabled={streaming}
              >
                <span>{provider === 'mg_llm' ? 'MG LLM v3.1' : 'Gemini 3.5 Flash'}</span>
                <ChevronDown size={13} />
              </button>

              {modelMenuOpen && (
                <div className="chat-model-menu">
                  <button
                    type="button"
                    className={provider === 'mg_llm' ? 'chat-model-option active' : 'chat-model-option'}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      setProvider('mg_llm');
                      setModelMenuOpen(false);
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 700, fontSize: '0.82rem' }}>MG LLM v3.1</div>
                      <div style={{ fontSize: '0.71rem', color: 'var(--wada-text-muted)' }}>Özel BIST & KAP Modeli</div>
                    </div>
                    {provider === 'mg_llm' && <Check size={14} color="var(--wada-accent-hi)" />}
                  </button>
                  <button
                    type="button"
                    className={provider === 'gemini' ? 'chat-model-option active' : 'chat-model-option'}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      setProvider('gemini');
                      setModelMenuOpen(false);
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 700, fontSize: '0.82rem' }}>Gemini 3.5 Flash</div>
                      <div style={{ fontSize: '0.71rem', color: 'var(--wada-text-muted)' }}>Google Hibrit Hızlı Analiz</div>
                    </div>
                    {provider === 'gemini' && <Check size={14} color="var(--wada-accent-hi)" />}
                  </button>
                </div>
              )}
            </div>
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
