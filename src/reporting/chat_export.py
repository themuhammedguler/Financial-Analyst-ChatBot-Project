"""Sohbet Seansını Rapor Olarak İndirme Modülü (Chat Export).

Kullanıcının finansal analist ile yaptığı derinlemesine sohbet oturumunu,
şirket analizlerini, KAP referanslarını ve soru-cevap geçmişini
profesyonel Markdown (.md) ve yazdırılabilir/PDF'e dönüştürülebilir HTML (.html)
formatlarına dönüştürür.
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import List, Dict, Any


def _format_markdown_text(text: str) -> str:
    """Metin içindeki gereksiz boşlukları ve biçimlendirmeyi temizler."""
    return text.strip()


def resolve_export_ticker_scope(
    messages: List[Dict[str, Any]],
    fallback_ticker: str = "BIST",
) -> tuple[str, str]:
    """
    Sohbet geçmişinde gerçekte incelenen BIST hisse kodlarını tespit eder.
    Böylece sol menüde THYAO seçiliyken Aselsan sorulduğunda indirilen rapor
    yanlışlıkla 'THYAO' değil doğru olarak 'ASELS' başlığı ve dosya adıyla çıkar.

    Dönüş: (primary_ticker_for_filename, display_scope_label)
    """
    from src.core.config import TICKER_TO_COMPANY

    _tr_map = str.maketrans("İIĞÜŞÖÇ", "iığüşöç")
    found: List[str] = []

    def _add(sym: str) -> None:
        s = (sym or "").upper().replace(".IS", "").strip()
        if s and s != "BIST" and s in TICKER_TO_COMPANY and s not in found:
            found.append(s)

    for msg in messages or []:
        if msg.get("ticker"):
            _add(str(msg.get("ticker")))
        content = str(msg.get("content") or "")
        # Önce başlık desenine bak: "### ASELS (Aselsan)" veya "### ASELS Analist"
        for m in re.finditer(r"(?:^|\n)#{2,4}\s*([A-Z]{4,5})\s*(?:\(|Analist)", content):
            _add(m.group(1))
        low = content.translate(_tr_map).lower()
        for tkr, comp in TICKER_TO_COMPANY.items():
            if re.search(rf"\b{re.escape(tkr.lower())}\b", low) or comp.translate(_tr_map).lower() in low:
                _add(tkr)

    if found:
        primary = found[0]
        scope_label = " · ".join(found[:4]) if len(found) > 1 else found[0]
        return primary, scope_label

    fb = (fallback_ticker or "BIST").upper().replace(".IS", "").strip() or "BIST"
    return fb, fb


def export_chat_history_markdown(
    messages: List[Dict[str, Any]],
    current_ticker: str = "BIST"
) -> str:
    """Sohbet geçmişini profesyonel bir finansal araştırma notu (Markdown) formatına çevirir."""
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    _primary_sym, clean_ticker = resolve_export_ticker_scope(messages, fallback_ticker=current_ticker)

    total_turns = sum(1 for m in messages if m.get("role") == "user")

    lines = [
        f"# BIST Finansal Araştırma & Sohbet Raporu",
        f"**Oluşturulma Tarihi:** {now_str}  ",
        f"**Odak Şirket / Kapsam:** {clean_ticker}  ",
        f"**Soru & Yanıt Seansı:** {total_turns} Adet İnceleme  ",
        f"**Üretim Motoru:** BIST Finansal Analist Chatbot (MG LLM / Hibrit KAP RAG)",
        "",
        "---",
        "",
        "## Sohbet & Analiz Akışı",
        ""
    ]

    turn_idx = 1
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()

        if role == "user":
            lines.append(f"### Soru {turn_idx}: Yatırımcı / Kullanıcı")
            lines.append(f"> **{content}**")
            lines.append("")
        elif role == "assistant":
            clean_body = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
            lines.append(f"### BIST Finansal Analist Değerlendirmesi")
            lines.append(clean_body)
            src_list = msg.get("sources") or []
            struct_list = msg.get("structured_sources") or []
            if src_list or struct_list:
                lines.append("")
                lines.append("**Referans Alınan KAP Raporları & Canlı Kaynaklar:**")
                for s in src_list[:5]:
                    fn = s.get("file_name") or s.get("file") or ""
                    pg = s.get("page", "-")
                    comp = s.get("company", "")
                    url = s.get("kap_url") or s.get("url") or ""
                    link_txt = f" — [Resmi KAP PDF]({url})" if url else ""
                    lines.append(f"- **PDF:** {comp} · `{fn}` (Sayfa: {pg}){link_txt}")
                for ss in struct_list[:4]:
                    badge = ss.get("badge", "Kaynak")
                    title = ss.get("title", "")
                    url = ss.get("url", "")
                    link_txt = f" ([Link]({url}))" if url else ""
                    lines.append(f"- **{badge}:** {title}{link_txt}")
            lines.append("")
            lines.append("---")
            lines.append("")
            turn_idx += 1

    lines.extend([
        "## Yasal Uyarı & Metodoloji",
        "Bu rapor **BIST Finansal Analist ChatBot** tarafından, Kamuyu Aydınlatma Platformu (KAP) verileri, "
        "finansal dipnotlar ve yfinance piyasa verileri kullanılarak otomatik araştırma amacıyla derlenmiştir. "
        "Burada yer alan analiz, yorum ve değerlendirmeler **kesinlikle yatırım danışmanlığı kapsamında değildir**. "
        "Yatırım kararları öncesinde yetkili yatırım uzmanlarına danışılması tavsiye olunur.",
        "",
        f"*Rapor Sonu — BIST Finansal Analist Sistem Kaydı ({now_str})*"
    ])

    return "\n".join(lines)


def export_chat_history_html(
    messages: List[Dict[str, Any]],
    current_ticker: str = "BIST"
) -> str:
    """Sohbet geçmişini profesyonel kurumsal araştırma notu formatında (HTML/CSS) sunar."""
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    _primary_sym, clean_ticker = resolve_export_ticker_scope(messages, fallback_ticker=current_ticker)
    total_turns = sum(1 for m in messages if m.get("role") == "user")

    # Markdown -> HTML çevirici (Tablolar, başlıklar, kalın, italik, linkler, <hr>, <ul><li> + <think> temizliği)
    def _inline_md(s: str) -> str:
        # Markdown linkler [metin](url) — yalnızca güvenli http/https bağlantıları
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
            r"<a href='\2' target='_blank' rel='noopener' style='color:#D68C45; text-decoration:none;'>\1</a>",
            s,
        )
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", s)
        return s

    def simple_md_to_html(text: str) -> str:
        clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()
        # Tek satıra yapışmış ● madde işaretlerini yeni satıra ayır
        clean = re.sub(r"(?<!\n)\s*[•●]\s+", "\n- ", clean)
        escaped = html.escape(clean)

        paragraphs: List[str] = []
        table_lines: List[str] = []
        list_items: List[str] = []

        def _flush_list() -> None:
            if not list_items:
                return
            paragraphs.append(
                "<ul style='margin:6px 0 12px 0; padding-left:20px;'>"
                + "".join(list_items)
                + "</ul>"
            )
            list_items.clear()

        def _flush_table() -> None:
            if not table_lines:
                return
            rows = []
            for tl in table_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                # Ayırıcı satırı (| :--- | :--- |) atla
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    continue
                rows.append(cells)
            if rows:
                t_html = [
                    "<table style='width:100%; border-collapse:collapse; margin:10px 0 14px 0; font-size:13px;'>"
                ]
                t_html.append(
                    "<thead><tr>"
                    + "".join(
                        f"<th style='text-align:left; padding:8px 10px; background:#1A2219; border:1px solid #2D392A; color:#D68C45;'>{_inline_md(c)}</th>"
                        for c in rows[0]
                    )
                    + "</tr></thead><tbody>"
                )
                for r in rows[1:]:
                    t_html.append(
                        "<tr>"
                        + "".join(
                            f"<td style='padding:7px 10px; border:1px solid #2D392A; color:#E5E0D7;'>{_inline_md(c)}</td>"
                            for c in r
                        )
                        + "</tr>"
                    )
                t_html.append("</tbody></table>")
                paragraphs.append("".join(t_html))
            table_lines.clear()

        for raw_line in escaped.split("\n"):
            line = raw_line.strip()
            if not line:
                _flush_table()
                _flush_list()
                continue
            if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
                _flush_list()
                table_lines.append(line)
                continue
            _flush_table()
            if re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", line):
                _flush_list()
                paragraphs.append("<hr style='border:none; border-top:1px solid #2D392A; margin:14px 0;'>")
            elif line.startswith("- ") or line.startswith("* ") or line.startswith("● ") or line.startswith("• "):
                list_items.append(f"<li style='margin:4px 0; line-height:1.55;'>{_inline_md(line[2:].strip())}</li>")
            elif line.startswith("#"):
                _flush_list()
                clean_h = _inline_md(line.lstrip("#").strip())
                paragraphs.append(f"<h4 style='color: #D68C45; margin-top: 14px; margin-bottom: 6px;'>{clean_h}</h4>")
            else:
                _flush_list()
                paragraphs.append(f"<p style='margin: 6px 0; line-height: 1.6;'>{_inline_md(line)}</p>")
        _flush_table()
        _flush_list()
        return "".join(paragraphs)

    def _render_sources_html(msg: Dict[str, Any]) -> str:
        src_list = msg.get("sources") or []
        struct_list = msg.get("structured_sources") or []
        if not src_list and not struct_list:
            return ""
        items_html: List[str] = []
        for idx, s in enumerate(src_list[:6], 1):
            comp = html.escape(str(s.get("company") or ""))
            fn = html.escape(str(s.get("file_name") or s.get("file") or ""))
            pg = html.escape(str(s.get("page", "-")))
            period = html.escape(str(s.get("period") or ""))
            std = html.escape(str(s.get("accounting_standard") or s.get("standard") or ""))
            url = str(s.get("kap_url") or s.get("url") or "").strip()
            link_tag = (
                f" <a href='{html.escape(url)}' target='_blank' rel='noopener' style='color:#D68C45; text-decoration:none;'>[Resmi KAP PDF ↗]</a>"
                if url.startswith(("http://", "https://"))
                else ""
            )
            meta_bits = " | ".join(b for b in (fn, f"Sayfa: {pg}" if pg else "", " · ".join(x for x in (period, std) if x)) if b)
            items_html.append(
                f"<li style='margin:4px 0; font-size:12px; color:#CFCAC0;'>"
                f"<strong>PDF Kaynak {idx}:</strong> {comp}{link_tag}"
                f"<div style='color:#9B968D; font-size:11px;'>{meta_bits}</div></li>"
            )
        for ss in struct_list[:4]:
            badge = html.escape(str(ss.get("badge") or "Kaynak"))
            title = html.escape(str(ss.get("title") or ""))
            detail = html.escape(str(ss.get("detail") or "")[:140])
            url = str(ss.get("url") or "").strip()
            link_tag = (
                f" <a href='{html.escape(url)}' target='_blank' rel='noopener' style='color:#D68C45; text-decoration:none;'>[Kaynağa Git ↗]</a>"
                if url.startswith(("http://", "https://"))
                else ""
            )
            detail_div = (
                f"<div style='color:#9B968D; font-size:11px;'>{detail}</div>"
                if detail
                else ""
            )
            items_html.append(
                f"<li style='margin:4px 0; font-size:12px; color:#CFCAC0;'>"
                f"<strong>{badge}:</strong> {title}{link_tag}"
                f"{detail_div}</li>"
            )
        if not items_html:
            return ""
        return (
            "<div style='margin-top:14px; padding:12px 14px; background:#161C15; border:1px solid #2D392A; border-radius:8px;'>"
            "<div style='font-size:12px; font-weight:600; color:#D68C45; margin-bottom:6px;'>Referans Alınan KAP Raporları &amp; Canlı Kaynaklar</div>"
            "<ul style='margin:0; padding-left:18px;'>" + "".join(items_html) + "</ul></div>"
        )

    html_blocks = []
    turn_idx = 1
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()
        if not content:
            continue

        if role == "user":
            html_blocks.append(f"""
            <div class="message-card user-card">
                <div class="card-header">
                    <span class="user-badge">Soru #{turn_idx}</span>
                    <span class="timestamp">Yatırımcı / Kullanıcı</span>
                </div>
                <div class="card-body">
                    <strong>{html.escape(content)}</strong>
                </div>
            </div>
            """)
        elif role == "assistant":
            body_html = simple_md_to_html(content) + _render_sources_html(msg)
            html_blocks.append(f"""
            <div class="message-card assistant-card">
                <div class="card-header">
                    <span class="analyst-badge">BIST Finansal Analist</span>
                    <span class="timestamp">KAP & Finansal RAG Motoru</span>
                </div>
                <div class="card-body">
                    {body_html}
                </div>
            </div>
            """)
            turn_idx += 1

    messages_joined = "\n".join(html_blocks)

    html_template = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>BIST Finansal Analiz Raporu - {clean_ticker}</title>
    <style>
        :root {{
            --bg: #111611;
            --surface: #161C15;
            --card-border: #2D392A;
            --text-primary: #F2EFE9;
            --text-secondary: #9B968D;
            --accent: #D68C45;
            --accent-green: #7FA665;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text-primary);
            margin: 0;
            padding: 32px 20px;
            display: flex;
            justify-content: center;
        }}
        .container {{
            max-width: 900px;
            width: 100%;
        }}
        .header {{
            background: linear-gradient(135deg, #1A2219 0%, #2D392A 100%);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        }}
        .badge-bar {{
            display: flex;
            gap: 10px;
            margin-bottom: 12px;
        }}
        .badge {{
            background: rgba(187, 113, 37, 0.15);
            color: var(--accent);
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        h1 {{
            margin: 0 0 10px 0;
            font-size: 22px;
            color: #FFFFFF;
        }}
        .meta-info {{
            font-size: 13px;
            color: var(--text-secondary);
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
        }}
        .message-card {{
            border-radius: 10px;
            padding: 18px 22px;
            margin-bottom: 18px;
            border: 1px solid var(--card-border);
        }}
        .user-card {{
            background-color: #1A2219;
            border-left: 4px solid var(--accent);
        }}
        .assistant-card {{
            background-color: #161C15;
            border-left: 4px solid var(--accent-green);
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            font-size: 12px;
        }}
        .user-badge {{
            color: var(--accent);
            font-weight: 600;
        }}
        .analyst-badge {{
            color: var(--accent-green);
            font-weight: 600;
        }}
        .timestamp {{
            color: var(--text-secondary);
            font-size: 11px;
        }}
        .card-body {{
            font-size: 14px;
            line-height: 1.65;
            color: #E5E0D7;
        }}
        .card-body strong {{
            color: #FFFFFF;
        }}
        .disclaimer {{
            background: rgba(26, 34, 25, 0.7);
            border: 1px dashed var(--card-border);
            border-radius: 8px;
            padding: 16px;
            margin-top: 32px;
            font-size: 11.5px;
            color: var(--text-secondary);
            line-height: 1.5;
        }}
        @media print {{
            body {{
                background-color: #FFFFFF;
                color: #000000;
            }}
            .header, .message-card, .disclaimer {{
                background-color: #FFFFFF !important;
                color: #000000 !important;
                border: 1px solid #CCCCCC !important;
                box-shadow: none !important;
            }}
            .card-body strong, h1, .badge {{
                color: #000000 !important;
            }}
            .meta-info, .timestamp {{
                color: #555555 !important;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="badge-bar">
                <span class="badge">BIST RESEARCH MEMO</span>
                <span class="badge" style="background: rgba(127, 166, 101, 0.15); color: #7FA665;">{clean_ticker}</span>
            </div>
            <h1>BIST Finansal Araştırma & Sohbet Raporu</h1>
            <div class="meta-info">
                <span><strong>Tarih:</strong> {now_str}</span>
                <span><strong>Kapsam:</strong> {clean_ticker}</span>
                <span><strong>İnceleme:</strong> {total_turns} Soru-Cevap</span>
            </div>
        </div>

        {messages_joined}

        <div class="disclaimer">
            <strong>Yasal Uyarı:</strong> Bu araştırma raporu BIST Finansal Analist Chatbot sistemi tarafından Kamuyu Aydınlatma Platformu (KAP) duyuruları ve finansal tablolar baz alınarak otomatik olarak oluşturulmuştur. Burada yer alan hiçbir bilgi ve değerlendirme yatırım danışmanlığı kapsamında değildir.
        </div>
    </div>
</body>
</html>
"""
    return html_template


def export_chat_history_pdf(
    messages: List[Dict[str, Any]],
    current_ticker: str = "THYAO",
) -> bytes:
    """
    Sohbet geçmişini ve kantitatif DuPont / 5 Eksenli Radar analizini
    doğrudan indirilebilir kurumsal PDF (%PDF-1.4) belgesine dönüştürür.
    """
    from src.reporting.executive_report import generate_executive_pdf_report
    from src.ui.charts import detect_visualizable_tickers_from_text

    detected_tickers: List[str] = []
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            found, _ = detect_visualizable_tickers_from_text(m.get("content", ""), fallback_ticker=current_ticker)
            if found:
                detected_tickers = found
                break

    primary = detected_tickers[0] if detected_tickers else (current_ticker if current_ticker != "BIST" else "THYAO")
    return generate_executive_pdf_report(
        ticker=primary,
        messages=messages,
        comparison_tickers=detected_tickers if detected_tickers else [primary],
    )
