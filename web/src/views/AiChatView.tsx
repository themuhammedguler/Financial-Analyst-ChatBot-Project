import React, { useState, useRef, useEffect } from 'react';
import { Send, RotateCcw, ThumbsUp, ThumbsDown, ExternalLink } from 'lucide-react';
import { apiPost, streamAskSSE, StreamDonePayload } from '../api/client';
import { PageHeaderWithGuide } from '../components/PageGuide';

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
  { label: 'BIMAS, MGROS, SOKM — 3\'lü Perakende Matrisi', prompt: 'BIMAS, MGROS ve SOKM hisselerini net marj, aktif devir hızı ve TMS 29 reel ROE açısından kıyasla.' },
];

export const AiChatView: React.FC = () => {
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [input, setInput] = useState('');
  const [provider, setProvider] = useState<'mg_llm' | 'gemini'>('mg_llm');
  const [streaming, setStreaming] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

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
      { id: assistantId, role: 'assistant', content: '', modelLabel: provider === 'mg_llm' ? 'MG LLM' : 'Gemini 3.5 Flash' },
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
                    modelLabel: done.model_label,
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
        model: msg.modelLabel || 'MG LLM',
      });
    } catch {
      // non-blocking
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: 'calc(100vh - 80px)' }}>
      <PageHeaderWithGuide
        title="AI Analist Terminali (HTTP SSE Canlı Akış)"
        subtitle="Cloud Run üzerinde WebSocket kopması olmadan kesintisiz MG LLM v3.1 (Modal L4) & Gemini Hibrit KAP RAG sohbeti."
        steps={[
          { title: '1. Kesintisiz SSE Akışı', body: 'Her soru HTTP Server-Sent Events ile akar; Cloud Run konteyneri uyusa dahi bir sonraki soruda sayfa sıfırlanmaz.' },
          { title: '2. Çift Model Seçici', body: 'Alt çubuktan kendi eğittiğimiz MG LLM v3.1 (Qwen3-8B) veya Gemini 3.5 Flash arasında anlık geçiş yapabilirsiniz.' },
          { title: '3. DPO Geri Bildirim & Kaynaklar', body: 'Her yanıtın altında resmi KAP kaynaklarını görebilir, yeşil Faydalı / kırmızı Eksik butonlarıyla modeli eğitebilirsiniz.' },
        ]}
      />

      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 12, marginBottom: 16 }}>
        {messages.length === 0 ? (
          <div style={{ maxWidth: 880, margin: '28px auto', textAlign: 'center', width: '100%' }}>
            <img
              src="/brand/avatar.png"
              alt="BIST Finansal Analist Asistanı Logosu"
              style={{ width: 68, height: 68, borderRadius: '50%', border: '2px solid var(--wada-accent-hi)', marginBottom: 14 }}
            />
            <div>
              <span className="pill" style={{ background: 'var(--wada-accent-bg)', color: 'var(--wada-accent-hi)', border: '1px solid var(--wada-accent-border)' }}>
                {provider === 'mg_llm' ? 'MG LLM v3.1 (Qwen3-8B · Modal L4)' : 'Gemini 3.5 Flash'}
              </span>
            </div>
            <h2 style={{ fontSize: '1.65rem', fontWeight: 800, margin: '12px 0 8px 0' }}>Bugün hangi BIST şirketini veya bilançoyu analiz edelim?</h2>
            <p style={{ fontSize: '0.9rem', color: 'var(--wada-text-muted)', maxWidth: 600, margin: '0 auto 22px auto' }}>
              100/100 BIST KAP XBRL bilançoları, TMS 29 / BDDK ayrımı, DuPont, Altman Z/Z'' ve TEFAS analizleri için aşağıdan seçin veya doğrudan yazın.
            </p>
            <div className="grid-2">
              {STARTERS.map((s) => (
                <button key={s.label} className="btn" style={{ padding: '12px 14px', justifyContent: 'flex-start' }} onClick={() => sendQuestion(s.prompt)}>
                  {s.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m, idx) => {
            const prevUserQ = idx > 0 && messages[idx - 1].role === 'user' ? messages[idx - 1].content : '';
            return (
              <div
                key={m.id}
                className="card"
                style={{
                  borderLeft: m.role === 'assistant' ? '4px solid var(--wada-accent)' : '4px solid var(--wada-sec)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <span className="pill" style={{ background: m.role === 'assistant' ? 'var(--wada-accent-bg)' : 'var(--wada-sec-bg)', color: m.role === 'assistant' ? 'var(--wada-accent-hi)' : 'var(--wada-sec)' }}>
                    {m.role === 'assistant' ? m.modelLabel || 'MG LLM' : 'Yatırımcı'}
                  </span>
                  {m.guardBadge && (
                    <span className="pill" style={{ background: 'rgba(95,168,133,0.14)', color: 'var(--wada-pos)', border: '1px solid var(--wada-pos)' }}>
                      {m.guardBadge}
                    </span>
                  )}
                </div>
                <div className="chat-stream-box">
                  {m.content || (streaming && m.role === 'assistant' ? 'Bilanço dipnotları ve KAP verileri inceleniyor...' : '')}
                </div>

                {((m.docs && m.docs.length > 0) || (m.structuredSources && m.structuredSources.length > 0)) && (
                  <details style={{ marginTop: 12 }}>
                    <summary style={{ cursor: 'pointer', fontSize: '0.8rem', color: 'var(--wada-accent-hi)', fontWeight: 600 }}>
                      Referans Alınan KAP Raporları & Canlı Kaynaklar ({(m.docs?.length || 0) + (m.structuredSources?.length || 0)})
                    </summary>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
                      {m.structuredSources?.map((src, sIdx) => (
                        <div key={`st_${sIdx}`} style={{ padding: '8px 10px', borderRadius: 8, background: 'var(--wada-bg)', border: '1px solid var(--wada-border)', fontSize: '0.8rem' }}>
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
                        <div key={`dc_${dIdx}`} style={{ padding: '8px 10px', borderRadius: 8, background: 'var(--wada-bg)', border: '1px solid var(--wada-border)', fontSize: '0.8rem' }}>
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

                {m.role === 'assistant' && !streaming && m.traceId && (
                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 10 }}>
                    <button
                      className="btn btn-pos"
                      disabled={m.feedback !== undefined}
                      onClick={() => sendFeedback(m, 1, prevUserQ)}
                    >
                      <ThumbsUp size={13} /> {m.feedback === 1 ? 'Kaydedildi' : 'Faydalı'}
                    </button>
                    <button
                      className="btn btn-neg"
                      disabled={m.feedback !== undefined}
                      onClick={() => sendFeedback(m, -1, prevUserQ)}
                    >
                      <ThumbsDown size={13} /> {m.feedback === -1 ? 'Kaydedildi' : 'Eksik'}
                    </button>
                  </div>
                )}
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      <div className="card" style={{ position: 'sticky', bottom: 12, zIndex: 20 }}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          style={{ display: 'flex', gap: 8, marginBottom: 10 }}
        >
          <input
            className="input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="BIST şirketlerini, TMS 29 bilançolarını, DuPont rasyolarını veya TEFAS fonlarını sorun..."
            disabled={streaming}
          />
          <button type="submit" className="btn btn-primary" disabled={streaming || !input.trim()}>
            <Send size={15} /> Gönder
          </button>
        </form>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', gap: 6 }}>
            <button className={provider === 'mg_llm' ? 'btn btn-primary' : 'btn'} onClick={() => setProvider('mg_llm')}>
              MG LLM v3.1
            </button>
            <button className={provider === 'gemini' ? 'btn btn-primary' : 'btn'} onClick={() => setProvider('gemini')}>
              Gemini 3.5 Flash
            </button>
          </div>
          <button
            className="btn"
            disabled={streaming || messages.length === 0}
            onClick={() => setMessages([])}
          >
            <RotateCcw size={14} /> Yeni Sohbet
          </button>
        </div>
      </div>
    </div>
  );
};
