export interface TickerMeta {
  ticker: string;
  name: string;
  sector: string;
}

export interface FundMeta {
  code: string;
  name: string;
  category: string;
  risk_level: number;
  stopaj_pct: number;
}

export interface MacroSnapshot {
  usd_try: number;
  usd_try_1y_change_pct: number;
  cpi_annual_pct: number;
  policy_rate_pct: number;
  ppf_annual_yield_pct: number;
  source?: string;
}

export interface MetaResponse {
  count: number;
  tickers: TickerMeta[];
  funds: FundMeta[];
  macro: MacroSnapshot;
  mg_llm_status?: {
    status_badge?: string;
    online?: boolean;
  };
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: 'application/json' } });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export interface StreamDonePayload {
  trace_id: string;
  model_label: string;
  final_text?: string;
  docs: Array<{
    company?: string;
    period?: string;
    accounting_standard?: string;
    kap_url?: string;
    file_name?: string;
    page?: string | number;
    snippet?: string;
  }>;
  structured_sources: Array<{
    badge?: string;
    title?: string;
    detail?: string;
    url?: string;
  }>;
  detected_tickers?: string[];
  guard_result?: { is_safe?: boolean; status_badge?: string };
  details_markdown?: string;
  latency_ms?: number;
}

export interface StreamStatusPayload {
  phase?: string;
  message: string;
  allow_gemini_fallback?: boolean;
}

export async function streamAskSSE(
  payload: {
    question: string;
    provider: 'mg_llm' | 'gemini';
    chat_history: Array<{ role: string; content: string }>;
  },
  callbacks: {
    onStatus?: (status: StreamStatusPayload) => void;
    onToken: (chunk: string) => void;
    onDone: (done: StreamDonePayload) => void;
    onError: (msg: string) => void;
  },
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch('/api/v1/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err: any) {
    if (err?.name === 'AbortError') return;
    callbacks.onError(`Bağlantı hatası: ${err?.message || err}`);
    return;
  }
  if (!res.ok || !res.body) {
    callbacks.onError(`Sunucu hatası (HTTP ${res.status})`);
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let currentEvent = 'message';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      for (const block of parts) {
        let evName = currentEvent;
        let dataLine = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) evName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        try {
          const parsed = JSON.parse(dataLine);
          if (evName === 'status' && parsed.message) {
            callbacks.onStatus?.(parsed as StreamStatusPayload);
          } else if (evName === 'content' && parsed.text) {
            callbacks.onToken(String(parsed.text));
          } else if (evName === 'done') {
            callbacks.onDone(parsed as StreamDonePayload);
          } else if (evName === 'error') {
            callbacks.onError(String(parsed.detail || 'Bilinmeyen akış hatası'));
          }
        } catch {
          // ignore partial json
        }
      }
    }
  } catch (err: any) {
    if (err?.name === 'AbortError') return;
    callbacks.onError(`Akış kesildi: ${err?.message || err}`);
  }
}
