"""Sanzo Wada — A Dictionary of Color Combinations (Haishoku Soukan, 1933) Merkezi Tema Motoru.

Üç otantik Sanzo Wada kombinasyonu desteklenir:
1. Combination #294 (Varsayılan — Koyu): Aizome Indigo (#111622) · Apricot Gold (#C88746 / #DF9E5B) · Salvia Blue (#88B3CE) · Jasper Green (#5FA885)
2. Combination #172 (Koyu): Sumi Basalt (#151413) · Etruscan Terracotta (#C26346 / #D97A5C) · Celadon Green (#8FB399) · Pale King's Blue (#A9C6D9)
3. Combination #145 (Açık Editoryal): Washi Paper (#F5EFE4) · Prussian Ink (#1F3A52) · Venetian Sienna (#B85338) · Deep Jasper (#2E7D5B)
"""

from __future__ import annotations

from typing import Any, Dict

DEFAULT_PALETTE_ID = "wada_294"

WADA_PALETTES: Dict[str, Dict[str, Any]] = {
    "wada_294": {
        "id": "wada_294",
        "label": "Wada #294 — Aizome İndigo & Altın",
        "short_label": "Wada #294 · Aizome & Altın",
        "is_light": False,
        "swatches": ["#1A2130", "#DF9E5B", "#88B3CE", "#5FA885"],
        "bg_canvas": "#111622",
        "bg_sidebar": "#151B28",
        "bg_surface": "#1A2130",
        "bg_elevated": "#222B3D",
        "border_subtle": "#2B364B",
        "border_strong": "#3B4963",
        "accent_primary": "#C88746",
        "accent_hover": "#DF9E5B",
        "accent_soft_bg": "rgba(200, 135, 70, 0.16)",
        "accent_soft_border": "rgba(223, 158, 91, 0.48)",
        "accent_secondary": "#88B3CE",
        "accent_sec_bg": "rgba(136, 179, 206, 0.14)",
        "accent_tertiary": "#B89B96",
        "text_primary": "#F3EFE6",
        "text_secondary": "#D0CCC2",
        "text_muted": "#B8B4AC",
        "button_on_accent": "#FFFFFF",
        "semantic_pos": "#5FA885",
        "semantic_pos_light": "#7DC4A0",
        "semantic_neg": "#CF6056",
        "semantic_neg_light": "#E58278",
        "semantic_warn": "#D9A44E",
        "plot_bg": "rgba(26, 33, 48, 0.58)",
        "grid_color": "rgba(136, 179, 206, 0.12)",
        "hover_bg": "#151B28",
        "series": ["#DF9E5B", "#88B3CE", "#5FA885", "#B89B96", "#D9A44E", "#CF6056", "#7A9EB8"],
    },
    "wada_172": {
        "id": "wada_172",
        "label": "Wada #172 — Sıcak Bazalt & Terracotta",
        "short_label": "Wada #172 · Bazalt & Terracotta",
        "is_light": False,
        "swatches": ["#211F1D", "#D97A5C", "#8FB399", "#A9C6D9"],
        "bg_canvas": "#151413",
        "bg_sidebar": "#1B1918",
        "bg_surface": "#211F1D",
        "bg_elevated": "#2B2825",
        "border_subtle": "#36322E",
        "border_strong": "#4A443F",
        "accent_primary": "#C26346",
        "accent_hover": "#D97A5C",
        "accent_soft_bg": "rgba(194, 99, 70, 0.17)",
        "accent_soft_border": "rgba(217, 122, 92, 0.48)",
        "accent_secondary": "#8FB399",
        "accent_sec_bg": "rgba(143, 179, 153, 0.15)",
        "accent_tertiary": "#A9C6D9",
        "text_primary": "#F4EEE4",
        "text_secondary": "#D4CCC0",
        "text_muted": "#B8B4AC",
        "button_on_accent": "#FFFFFF",
        "semantic_pos": "#5FA885",
        "semantic_pos_light": "#84C5A3",
        "semantic_neg": "#CF6056",
        "semantic_neg_light": "#E58278",
        "semantic_warn": "#D6A04B",
        "plot_bg": "rgba(33, 31, 29, 0.62)",
        "grid_color": "rgba(212, 204, 192, 0.11)",
        "hover_bg": "#1B1918",
        "series": ["#D97A5C", "#8FB399", "#A9C6D9", "#D6A04B", "#C89F9C", "#CF6056", "#7AA389"],
    },
    "wada_145": {
        "id": "wada_145",
        "label": "Wada #145 — Washi Kağıdı & Çivit Mürekkep",
        "short_label": "Wada #145 · Washi Açık Tema",
        "is_light": True,
        "swatches": ["#F5EFE4", "#1F3A52", "#B85338", "#2E7D5B"],
        "bg_canvas": "#F5EFE4",
        "bg_sidebar": "#ECE4D5",
        "bg_surface": "#FAF6EE",
        "bg_elevated": "#E4DAC8",
        "border_subtle": "#D2C6B2",
        "border_strong": "#B5A58D",
        "accent_primary": "#1F3A52",
        "accent_hover": "#B85338",
        "accent_soft_bg": "rgba(31, 58, 82, 0.10)",
        "accent_soft_border": "rgba(31, 58, 82, 0.34)",
        "accent_secondary": "#2D5F7C",
        "accent_sec_bg": "rgba(45, 95, 124, 0.11)",
        "accent_tertiary": "#7A5C52",
        "text_primary": "#1B2026",
        "text_secondary": "#363D46",
        "text_muted": "#555D68",
        "button_on_accent": "#FAF6EE",
        "semantic_pos": "#2E7D5B",
        "semantic_pos_light": "#246649",
        "semantic_neg": "#B8443A",
        "semantic_neg_light": "#9E352C",
        "semantic_warn": "#A66E14",
        "plot_bg": "rgba(250, 246, 238, 0.92)",
        "grid_color": "rgba(31, 58, 82, 0.12)",
        "hover_bg": "#FAF6EE",
        "series": ["#1F3A52", "#B85338", "#2E7D5B", "#7A5C52", "#A66E14", "#B8443A", "#3D738E"],
    },
    "wada_063": {
        "id": "wada_063",
        "label": "Wada #063 — Çam Ormanı & Kehribar",
        "short_label": "Wada #063 · Çam & Kehribar",
        "is_light": False,
        "swatches": ["#192723", "#E0AE5B", "#8BC2B1", "#63B58E"],
        "bg_canvas": "#101A17",
        "bg_sidebar": "#14201C",
        "bg_surface": "#192723",
        "bg_elevated": "#21332E",
        "border_subtle": "#2C433C",
        "border_strong": "#3C5950",
        "accent_primary": "#C48F3A",
        "accent_hover": "#E0AE5B",
        "accent_soft_bg": "rgba(196, 143, 58, 0.16)",
        "accent_soft_border": "rgba(224, 174, 91, 0.48)",
        "accent_secondary": "#8BC2B1",
        "accent_sec_bg": "rgba(139, 194, 177, 0.14)",
        "accent_tertiary": "#C99D8C",
        "text_primary": "#F2EFE7",
        "text_secondary": "#CFD4CE",
        "text_muted": "#B2BCB5",
        "button_on_accent": "#FFFFFF",
        "semantic_pos": "#63B58E",
        "semantic_pos_light": "#84CFA9",
        "semantic_neg": "#D4655B",
        "semantic_neg_light": "#E8867D",
        "semantic_warn": "#E0AE5B",
        "plot_bg": "rgba(25, 39, 35, 0.62)",
        "grid_color": "rgba(139, 194, 177, 0.12)",
        "hover_bg": "#14201C",
        "series": ["#E0AE5B", "#8BC2B1", "#63B58E", "#C99D8C", "#D4655B", "#9AB4D6", "#7AA697"],
    },
    "wada_318": {
        "id": "wada_318",
        "label": "Wada #318 — Gece Eriği & Mercan",
        "short_label": "Wada #318 · Erik & Mercan",
        "is_light": False,
        "swatches": ["#231D2D", "#E3857B", "#9BB3D9", "#D4B483"],
        "bg_canvas": "#16121C",
        "bg_sidebar": "#1C1724",
        "bg_surface": "#231D2D",
        "bg_elevated": "#2E263B",
        "border_subtle": "#3D334D",
        "border_strong": "#514466",
        "accent_primary": "#C86A62",
        "accent_hover": "#E3857B",
        "accent_soft_bg": "rgba(200, 106, 98, 0.17)",
        "accent_soft_border": "rgba(227, 133, 123, 0.48)",
        "accent_secondary": "#9BB3D9",
        "accent_sec_bg": "rgba(155, 179, 217, 0.14)",
        "accent_tertiary": "#D4B483",
        "text_primary": "#F4EFF6",
        "text_secondary": "#D5CEE0",
        "text_muted": "#BAB2C7",
        "button_on_accent": "#FFFFFF",
        "semantic_pos": "#65B38F",
        "semantic_pos_light": "#85CCA9",
        "semantic_neg": "#DF6B66",
        "semantic_neg_light": "#F08C87",
        "semantic_warn": "#D9A752",
        "plot_bg": "rgba(35, 29, 45, 0.62)",
        "grid_color": "rgba(155, 179, 217, 0.12)",
        "hover_bg": "#1C1724",
        "series": ["#E3857B", "#9BB3D9", "#D4B483", "#65B38F", "#C79EC4", "#DF6B66", "#8FA2C4"],
    },
    "wada_089": {
        "id": "wada_089",
        "label": "Wada #089 — Arduvaz & Turkuaz",
        "short_label": "Wada #089 · Arduvaz & Turkuaz",
        "is_light": False,
        "swatches": ["#18262E", "#5BB8B9", "#E0A463", "#5CB890"],
        "bg_canvas": "#0F171C",
        "bg_sidebar": "#131E24",
        "bg_surface": "#18262E",
        "bg_elevated": "#20323C",
        "border_subtle": "#2B414E",
        "border_strong": "#3B5768",
        "accent_primary": "#3D9A9B",
        "accent_hover": "#5BB8B9",
        "accent_soft_bg": "rgba(61, 154, 155, 0.17)",
        "accent_soft_border": "rgba(91, 184, 185, 0.48)",
        "accent_secondary": "#E0A463",
        "accent_sec_bg": "rgba(224, 164, 99, 0.14)",
        "accent_tertiary": "#C49BB0",
        "text_primary": "#EFF4F6",
        "text_secondary": "#C8D6DC",
        "text_muted": "#AEBEC6",
        "button_on_accent": "#FFFFFF",
        "semantic_pos": "#5CB890",
        "semantic_pos_light": "#7FD1AC",
        "semantic_neg": "#D6685E",
        "semantic_neg_light": "#E98A81",
        "semantic_warn": "#E0A463",
        "plot_bg": "rgba(24, 38, 46, 0.62)",
        "grid_color": "rgba(91, 184, 185, 0.12)",
        "hover_bg": "#131E24",
        "series": ["#5BB8B9", "#E0A463", "#5CB890", "#C49BB0", "#8FB2D9", "#D6685E", "#75A3A4"],
    },
    "wada_219": {
        "id": "wada_219",
        "label": "Wada #219 — Porselen & Adaçayı (Açık)",
        "short_label": "Wada #219 · Porselen Açık Tema",
        "is_light": True,
        "swatches": ["#EFF3EE", "#2B5B4C", "#9C523B", "#3D687A"],
        "bg_canvas": "#EFF3EE",
        "bg_sidebar": "#E5ECE4",
        "bg_surface": "#F8FAF7",
        "bg_elevated": "#DCE6DB",
        "border_subtle": "#C4D2C3",
        "border_strong": "#A3B5A2",
        "accent_primary": "#2B5B4C",
        "accent_hover": "#9C523B",
        "accent_soft_bg": "rgba(43, 91, 76, 0.11)",
        "accent_soft_border": "rgba(43, 91, 76, 0.36)",
        "accent_secondary": "#3D687A",
        "accent_sec_bg": "rgba(61, 104, 122, 0.11)",
        "accent_tertiary": "#7B6651",
        "text_primary": "#18221D",
        "text_secondary": "#303E37",
        "text_muted": "#4E5E55",
        "button_on_accent": "#F8FAF7",
        "semantic_pos": "#276E51",
        "semantic_pos_light": "#1E5840",
        "semantic_neg": "#B54137",
        "semantic_neg_light": "#993229",
        "semantic_warn": "#9E6814",
        "plot_bg": "rgba(248, 250, 247, 0.92)",
        "grid_color": "rgba(43, 91, 76, 0.12)",
        "hover_bg": "#F8FAF7",
        "series": ["#2B5B4C", "#9C523B", "#3D687A", "#7B6651", "#9E6814", "#B54137", "#487B6C"],
    },
}


def get_active_palette(palette_id: str | None = None) -> Dict[str, Any]:
    """Seçili veya oturumdaki aktif Sanzo Wada palet sözlüğünü döndürür."""
    if palette_id and palette_id in WADA_PALETTES:
        return WADA_PALETTES[palette_id]
    try:
        import streamlit as st

        sid = st.session_state.get("wada_palette_id")
        if isinstance(sid, str) and sid in WADA_PALETTES:
            return WADA_PALETTES[sid]
        cfg = st.session_state.get("_cached_model_cfg")
        if isinstance(cfg, dict):
            cid = cfg.get("wada_palette")
            if isinstance(cid, str) and cid in WADA_PALETTES:
                return WADA_PALETTES[cid]
    except Exception:
        pass
    return WADA_PALETTES[DEFAULT_PALETTE_ID]


# Geriye dönük uyumluluk sabitleri (Varsayılan İmza Palet: Sanzo Wada #294)
_DEF = WADA_PALETTES[DEFAULT_PALETTE_ID]
PALETTE_NAME = _DEF["label"]
BG_CANVAS = _DEF["bg_canvas"]
BG_SIDEBAR = _DEF["bg_sidebar"]
BG_SURFACE = _DEF["bg_surface"]
BG_ELEVATED = _DEF["bg_elevated"]
BORDER_SUBTLE = _DEF["border_subtle"]
BORDER_STRONG = _DEF["border_strong"]
ACCENT_PRIMARY = _DEF["accent_primary"]
ACCENT_PRIMARY_HOVER = _DEF["accent_hover"]
ACCENT_SECONDARY = _DEF["accent_secondary"]
ACCENT_TERTIARY = _DEF["accent_tertiary"]
TEXT_PRIMARY = _DEF["text_primary"]
TEXT_SECONDARY = _DEF["text_secondary"]
TEXT_MUTED = _DEF["text_muted"]
SEMANTIC_POSITIVE = _DEF["semantic_pos"]
SEMANTIC_POSITIVE_LIGHT = _DEF["semantic_pos_light"]
SEMANTIC_NEGATIVE = _DEF["semantic_neg"]
SEMANTIC_NEGATIVE_LIGHT = _DEF["semantic_neg_light"]
SEMANTIC_WARNING = _DEF["semantic_warn"]
CHART_SERIES_COLORS = list(_DEF["series"])
PLOT_BG = _DEF["plot_bg"]
GRID_COLOR = _DEF["grid_color"]
HOVER_BG = _DEF["hover_bg"]
HOVER_BORDER = _DEF["accent_primary"]


def apply_wada_plotly_theme(fig: Any, palette: Dict[str, Any] | None = None) -> Any:
    """Herhangi bir Plotly figürünü aktif Sanzo Wada paletine (koyu veya açık Washi) otomatik uyarlar."""
    if fig is None:
        return fig
    p = palette or get_active_palette()
    is_light = bool(p.get("is_light"))
    txt = p["text_primary"]
    muted = p["text_muted"]
    grid = p["grid_color"]

    try:
        title_txt = ""
        if fig.layout and fig.layout.title and fig.layout.title.text:
            title_txt = str(fig.layout.title.text)
        fig.update_layout(
            template="plotly_white" if is_light else "plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=p["plot_bg"],
            font=dict(color=txt, family="Inter, sans-serif"),
            hoverlabel=dict(
                bgcolor=p["hover_bg"],
                bordercolor=p["accent_primary"],
                font=dict(color=txt, size=12),
            ),
        )
        if title_txt:
            fig.update_layout(title=dict(font=dict(color=txt)))
        if fig.layout and fig.layout.legend:
            fig.update_layout(legend=dict(font=dict(color=txt), bgcolor="rgba(0,0,0,0)"))
        fig.update_xaxes(
            gridcolor=grid,
            tickfont=dict(color=muted),
            title_font=dict(color=txt),
            zerolinecolor=p["border_strong"],
        )
        fig.update_yaxes(
            gridcolor=grid,
            tickfont=dict(color=muted),
            title_font=dict(color=txt),
            zerolinecolor=p["border_strong"],
        )
        if hasattr(fig.layout, "polar") and fig.layout.polar:
            fig.update_layout(
                polar=dict(
                    bgcolor=p["bg_surface"],
                    radialaxis=dict(gridcolor=grid, linecolor=p["border_subtle"], tickfont=dict(color=muted)),
                    angularaxis=dict(gridcolor=grid, linecolor=p["border_strong"], tickfont=dict(color=txt)),
                )
            )
    except Exception:
        pass
    return fig


def build_theme_css(palette: Dict[str, Any] | None = None) -> str:
    """Seçili Sanzo Wada paleti için tüm :root CSS değişkenlerini ve bileşen stillerini üretir."""
    p = palette or get_active_palette()
    is_light = bool(p.get("is_light"))
    shadow_alpha = "0.08" if is_light else "0.28"

    light_overrides = ""
    if is_light:
        light_overrides = f"""
        .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, label {{
            color: {p['text_primary']} !important;
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {p['text_muted']} !important;
        }}
        [data-baseweb="select"] *, [data-baseweb="input"] input, textarea {{
            color: {p['text_primary']} !important;
        }}
        [data-testid="stPopoverBody"] {{
            background-color: {p['bg_surface']} !important;
            color: {p['text_primary']} !important;
            border: 1px solid {p['border_strong']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {p['bg_canvas']} !important;
        }}
        """

    return f"""
<style>
    :root {{
        --wada-bg: {p['bg_canvas']};
        --wada-sidebar: {p['bg_sidebar']};
        --wada-surface: {p['bg_surface']};
        --wada-elevated: {p['bg_elevated']};
        --wada-border: {p['border_subtle']};
        --wada-border-strong: {p['border_strong']};
        --wada-accent: {p['accent_primary']};
        --wada-accent-hi: {p['accent_hover']};
        --wada-accent-bg: {p['accent_soft_bg']};
        --wada-accent-border: {p['accent_soft_border']};
        --wada-sec: {p['accent_secondary']};
        --wada-sec-bg: {p['accent_sec_bg']};
        --wada-tert: {p['accent_tertiary']};
        --wada-text: {p['text_primary']};
        --wada-text-sec: {p['text_secondary']};
        --wada-text-muted: {p['text_muted']};
        --wada-on-accent: {p['button_on_accent']};
        --wada-pos: {p['semantic_pos']};
        --wada-pos-hi: {p['semantic_pos_light']};
        --wada-neg: {p['semantic_neg']};
        --wada-neg-hi: {p['semantic_neg_light']};
        --wada-warn: {p['semantic_warn']};
        /* Eski --sw-* alias uyumluluğu */
        --sw-canvas: {p['bg_canvas']};
        --sw-sidebar: {p['bg_sidebar']};
        --sw-surface: {p['bg_surface']};
        --sw-olive: {p['bg_elevated']};
        --sw-border: {p['border_subtle']};
        --sw-border-strong: {p['border_strong']};
        --sw-sienna: {p['accent_primary']};
        --sw-sienna-light: {p['accent_hover']};
        --sw-nile: {p['accent_secondary']};
        --sw-drab: {p['accent_tertiary']};
        --sw-text: {p['text_primary']};
        --sw-text-muted: {p['text_muted']};
        --sw-pos: {p['semantic_pos']};
        --sw-neg: {p['semantic_neg']};
    }}

    .stApp {{
        background-color: var(--wada-bg) !important;
        color: var(--wada-text) !important;
    }}
    [data-testid="stHeader"] {{
        background-color: transparent !important;
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    [data-testid="stDataFrame"] {{
        font-variant-numeric: tabular-nums;
    }}

    [data-testid="stMetric"] {{
        background: var(--wada-surface) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, {shadow_alpha}) !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--wada-text-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--wada-text) !important;
        font-weight: 700 !important;
    }}

    [data-testid="stSidebar"] {{
        background-color: var(--wada-sidebar) !important;
        border-right: 1px solid var(--wada-border) !important;
    }}

    [data-baseweb="tag"] {{
        background-color: var(--wada-elevated) !important;
        color: var(--wada-text) !important;
        border: 1px solid var(--wada-accent-border) !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 0.80rem !important;
        padding: 2px 8px !important;
    }}
    [data-baseweb="tag"] span[role="presentation"],
    [data-baseweb="tag"] svg {{
        color: var(--wada-accent-hi) !important;
        fill: var(--wada-accent-hi) !important;
    }}

    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"] {{
        background-color: var(--wada-surface) !important;
        border-color: var(--wada-border) !important;
        color: var(--wada-text) !important;
        border-radius: 9px !important;
    }}
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"] > div:focus-within {{
        border-color: var(--wada-accent) !important;
        box-shadow: 0 0 0 2px var(--wada-accent-bg) !important;
    }}
    [data-baseweb="popover"] ul[role="listbox"] {{
        background-color: var(--wada-surface) !important;
        border: 1px solid var(--wada-border-strong) !important;
    }}
    [data-baseweb="popover"] li[role="option"] {{
        color: var(--wada-text) !important;
    }}
    [data-baseweb="popover"] li[role="option"]:hover,
    [data-baseweb="popover"] li[aria-selected="true"] {{
        background-color: var(--wada-accent-bg) !important;
        color: var(--wada-text) !important;
    }}

    [data-testid="stTabs"] [data-baseweb="tab-list"] {{
        gap: 6px !important;
        border-bottom: 1px solid var(--wada-border) !important;
    }}
    [data-testid="stTabs"] button[role="tab"] {{
        color: var(--wada-text-muted) !important;
        font-weight: 600 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 14px !important;
    }}
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
        color: var(--wada-text) !important;
        background-color: var(--wada-accent-bg) !important;
    }}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: var(--wada-accent) !important;
    }}

    [data-testid="stExpander"] {{
        background-color: var(--wada-surface) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 10px !important;
    }}
    [data-testid="stDialog"] > div > div {{
        background-color: var(--wada-surface) !important;
        border: 1px solid var(--wada-border-strong) !important;
        border-radius: 14px !important;
    }}

    .main-header {{
        font-size: 2.10rem;
        font-weight: 800;
        color: var(--wada-text);
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .main-header .brand-highlight {{
        color: var(--wada-accent-hi);
    }}
    .main-header .version-tag {{
        font-size: 0.76rem;
        color: var(--wada-sec);
        font-weight: 600;
        padding: 3px 8px;
        background: var(--wada-sec-bg);
        border: 1px solid var(--wada-border-strong);
        border-radius: 6px;
        margin-left: 6px;
    }}
    .sub-header {{
        font-size: 0.96rem;
        color: var(--wada-text-muted);
        line-height: 1.5;
        margin-bottom: 1.2rem;
    }}

    .status-badge {{
        display: inline-flex;
        align-items: center;
        background-color: rgba(95, 168, 133, 0.14);
        color: var(--wada-pos);
        font-size: 0.80rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 9999px;
        border: 1px solid var(--wada-pos);
        margin-bottom: 1rem;
    }}
    .deep-link-badge {{
        display: inline-flex;
        align-items: center;
        background-color: var(--wada-accent-bg);
        color: var(--wada-accent-hi);
        font-size: 0.80rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 9999px;
        border: 1px solid var(--wada-accent-border);
        margin-bottom: 1rem;
        margin-left: 6px;
    }}

    .tag-akbank {{
        background-color: rgba(207, 96, 86, 0.14);
        color: var(--wada-neg);
        border: 1px solid rgba(207, 96, 86, 0.36);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }}
    .tag-thy {{
        background-color: rgba(184, 155, 150, 0.16);
        color: var(--wada-tert);
        border: 1px solid rgba(184, 155, 150, 0.38);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }}
    .tag-tupras {{
        background-color: var(--wada-accent-bg);
        color: var(--wada-accent-hi);
        border: 1px solid var(--wada-accent-border);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }}
    .tag-eregli {{
        background-color: var(--wada-sec-bg);
        color: var(--wada-sec);
        border: 1px solid var(--wada-border-strong);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }}

    .source-box {{
        background-color: var(--wada-surface);
        border: 1px solid var(--wada-border);
        border-left: 4px solid var(--wada-accent);
        color: var(--wada-text-sec);
        padding: 12px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 0.86rem;
        line-height: 1.5;
    }}
    .source-box code {{
        background-color: var(--wada-elevated) !important;
        color: var(--wada-sec) !important;
        border: 1px solid var(--wada-border-strong) !important;
        padding: 1px 5px !important;
        border-radius: 4px !important;
    }}

    .forecaster-card {{
        background: linear-gradient(145deg, var(--wada-surface) 0%, var(--wada-elevated) 100%);
        border: 1px solid var(--wada-accent-border);
        border-radius: 10px;
        padding: 14px;
        margin-top: 10px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, {shadow_alpha});
    }}

    [data-testid="stChatMessage"] {{
        background-color: var(--wada-surface) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 14px !important;
        margin-bottom: 0.9rem !important;
        max-width: 100% !important;
        width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding: 16px 22px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, {shadow_alpha}) !important;
    }}

    .claude-hero-wrapper {{
        max-width: 1080px;
        margin: 1.6rem auto 1.2rem auto;
        text-align: center;
        padding: 20px 20px 12px 20px;
    }}
    .claude-hero-logo {{
        width: 72px;
        height: 72px;
        border-radius: 50%;
        object-fit: cover;
        border: 2px solid var(--wada-accent-hi);
        box-shadow: 0 0 24px var(--wada-accent-bg);
        margin-bottom: 16px;
    }}
    .claude-hero-title {{
        font-size: 1.95rem;
        font-weight: 800;
        color: var(--wada-text);
        letter-spacing: -0.025em;
        margin-bottom: 8px;
        line-height: 1.25;
    }}
    .claude-hero-sub {{
        font-size: 0.94rem;
        color: var(--wada-text-muted);
        max-width: 620px;
        margin: 0 auto 14px auto;
        line-height: 1.55;
    }}
    .model-pill-tag {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 9999px;
        margin-bottom: 8px;
    }}
    .model-pill-mg {{
        background: var(--wada-accent-bg);
        color: var(--wada-accent-hi);
        border: 1px solid var(--wada-accent-border);
    }}
    .model-pill-gemini {{
        background: var(--wada-sec-bg);
        color: var(--wada-sec);
        border: 1px solid var(--wada-border-strong);
    }}

    [data-testid="stBottom"] > div {{
        max-width: 100% !important;
        width: 100% !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }}

    [class*="st-key-btn_fb_up_"] button {{
        background: rgba(95, 168, 133, 0.16) !important;
        border: 1px solid var(--wada-pos) !important;
        color: var(--wada-pos-hi) !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
    }}
    [class*="st-key-btn_fb_up_"] button:hover:not(:disabled) {{
        background: rgba(95, 168, 133, 0.28) !important;
        color: var(--wada-text) !important;
    }}
    [class*="st-key-btn_fb_down_"] button {{
        background: rgba(207, 96, 86, 0.16) !important;
        border: 1px solid var(--wada-neg) !important;
        color: var(--wada-neg-hi) !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
    }}
    [class*="st-key-btn_fb_down_"] button:hover:not(:disabled) {{
        background: rgba(207, 96, 86, 0.28) !important;
        color: var(--wada-text) !important;
    }}

    [data-testid="stBottom"] [data-testid="stRadio"] > div {{
        background: var(--wada-surface) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 12px !important;
        padding: 3px 6px !important;
        display: inline-flex !important;
        gap: 4px !important;
    }}
    [data-testid="stBottom"] [data-testid="stRadio"] label {{
        background: transparent !important;
        border-radius: 9px !important;
        padding: 4px 12px !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        color: var(--wada-text-muted) !important;
        cursor: pointer !important;
        margin: 0 !important;
    }}
    [data-testid="stBottom"] [data-testid="stRadio"] label:has(input:checked) {{
        background: var(--wada-accent) !important;
        color: var(--wada-on-accent) !important;
        border: 1px solid var(--wada-accent-hi) !important;
    }}
    [data-testid="stBottom"] [data-testid="stRadio"] label > div:first-child {{
        display: none !important;
    }}

    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] img,
    [data-testid="stChatMessage"] img {{
        border-radius: 50% !important;
        object-fit: cover !important;
        border: 1.5px solid var(--wada-accent-border) !important;
    }}

    div.stButton > button {{
        background-color: var(--wada-surface) !important;
        color: var(--wada-text-sec) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.16s ease-in-out !important;
    }}
    div.stButton > button:hover {{
        background-color: var(--wada-elevated) !important;
        color: var(--wada-text) !important;
        border-color: var(--wada-accent) !important;
    }}
    div.stButton > button[kind="primary"],
    button[kind="primaryFormSubmit"],
    [data-testid="stDownloadButton"] button[kind="primary"] {{
        background: var(--wada-accent) !important;
        color: var(--wada-on-accent) !important;
        border: 1px solid var(--wada-accent-hi) !important;
        font-weight: 600 !important;
    }}
    div.stButton > button[kind="primary"] p,
    [data-testid="stDownloadButton"] button[kind="primary"] p {{
        color: var(--wada-on-accent) !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover,
    [data-testid="stDownloadButton"] button[kind="primary"]:hover {{
        filter: brightness(1.08) !important;
    }}

    [data-testid="stBottom"] {{
        background: linear-gradient(180deg, transparent 0%, var(--wada-bg) 45%, var(--wada-bg) 100%) !important;
        padding-bottom: 1.2rem !important;
        padding-top: 0.8rem !important;
    }}
    [data-testid="stBottom"] > div {{
        background-color: transparent !important;
    }}
    [data-testid="stChatInput"] {{
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }}
    [data-testid="stChatInput"] > div {{
        background-color: var(--wada-surface) !important;
        border: 1.5px solid var(--wada-border) !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, {shadow_alpha}) !important;
        padding: 4px 8px !important;
    }}
    [data-testid="stChatInput"] > div:focus-within {{
        border-color: var(--wada-accent) !important;
        box-shadow: 0 0 0 3px var(--wada-accent-bg) !important;
    }}
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] div[data-baseweb="base-input"],
    [data-testid="stChatInput"] div[data-baseweb="textarea"] {{
        background-color: transparent !important;
        border: none !important;
        color: var(--wada-text) !important;
        font-size: 0.96rem !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: var(--wada-text-muted) !important;
    }}
    [data-testid="stChatInputSubmitButton"] button,
    [data-testid="stChatInput"] button {{
        background-color: transparent !important;
        border: none !important;
        color: var(--wada-accent-hi) !important;
        border-radius: 10px !important;
    }}

    /* Sidebar Navigation: WCAG AA/AAA Kontrast Garantili (#B8B4AC koyu modda >7.5:1) */
    [data-testid="stSidebar"] .stButton {{
        margin-bottom: -6px !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
    [data-testid="stSidebar"] button[kind="secondary"] {{
        background: var(--wada-bg) !important;
        color: var(--wada-text-muted) !important;
        border: 1px solid var(--wada-border) !important;
        border-radius: 9px !important;
        padding: 9px 14px !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p,
    [data-testid="stSidebar"] button[kind="secondary"] p {{
        color: var(--wada-text-muted) !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        margin: 0 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stSidebar"] button[kind="secondary"]:hover {{
        background: var(--wada-elevated) !important;
        color: var(--wada-text) !important;
        border-color: var(--wada-border-strong) !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover p,
    [data-testid="stSidebar"] button[kind="secondary"]:hover p {{
        color: var(--wada-text) !important;
    }}

    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] button[kind="primary"] {{
        background: var(--wada-accent) !important;
        color: var(--wada-on-accent) !important;
        border: 1px solid var(--wada-accent-hi) !important;
        border-radius: 9px !important;
        padding: 10px 14px !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        box-shadow: 0 2px 12px var(--wada-accent-bg) !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p,
    [data-testid="stSidebar"] button[kind="primary"] p {{
        color: var(--wada-on-accent) !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        margin: 0 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] input,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[data-testid="stRadioCircle"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{
        display: none !important;
    }}
    [data-testid="stSidebar"] iframe[height="1"] {{
        opacity: 0 !important;
        pointer-events: none !important;
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        width: 1px !important;
        height: 1px !important;
    }}
    {light_overrides}
</style>
"""
