"""Sanzo Wada (Haishoku Soukan, 1933) Merkezi Tema Motoru, WCAG Kontrast ve st.bottom Regresyon Testleri."""

from __future__ import annotations

import re
from pathlib import Path

import plotly.graph_objects as go

from src.ui.theme import (
    DEFAULT_PALETTE_ID,
    WADA_PALETTES,
    apply_wada_plotly_theme,
    build_theme_css,
    get_active_palette,
)

ROOT = Path(__file__).resolve().parents[2]


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(hex1: str, hex2: str) -> float:
    l1, l2 = _relative_luminance(hex1), _relative_luminance(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_wada_palettes_exist_and_meet_wcag_aa_contrast():
    """Üç Sanzo Wada kombinasyonu (#294, #172, #145) eksiksiz olmalı ve WCAG AA (>= 4.5:1) kontrastını sağlamalıdır."""
    assert DEFAULT_PALETTE_ID == "wada_294"
    assert set(WADA_PALETTES.keys()) == {"wada_294", "wada_172", "wada_145"}

    for pid, pal in WADA_PALETTES.items():
        assert len(pal["swatches"]) == 4
        assert len(pal["series"]) >= 6
        # Ana metin ve ikincil/soluk metin hem canvas hem surface üzerinde WCAG AA >= 4.5:1 sağlamalı
        assert _contrast_ratio(pal["text_primary"], pal["bg_canvas"]) >= 7.0, f"{pid} text_primary vs bg_canvas"
        assert _contrast_ratio(pal["text_primary"], pal["bg_surface"]) >= 7.0, f"{pid} text_primary vs bg_surface"
        assert _contrast_ratio(pal["text_muted"], pal["bg_canvas"]) >= 4.5, f"{pid} text_muted vs bg_canvas"
        assert _contrast_ratio(pal["text_muted"], pal["bg_surface"]) >= 4.5, f"{pid} text_muted vs bg_surface"


def test_build_theme_css_and_plotly_adapter_support_dark_and_light_modes():
    """build_theme_css ve apply_wada_plotly_theme hem koyu (#294/#172) hem açık Washi (#145) modunu uyarlamalıdır."""
    dark_p = get_active_palette("wada_294")
    light_p = get_active_palette("wada_145")

    css_dark = build_theme_css(dark_p)
    css_light = build_theme_css(light_p)
    assert "--wada-bg: #111622;" in css_dark
    assert "--wada-accent-hi: #DF9E5B;" in css_dark
    assert "--wada-bg: #F5EFE4;" in css_light
    assert "--wada-text: #1B2026;" in css_light

    fig = go.Figure(data=[go.Bar(x=["ASELS", "THYAO"], y=[12.3, 14.5])])
    apply_wada_plotly_theme(fig, dark_p)
    assert fig.layout.font.color == "#F3EFE6"

    apply_wada_plotly_theme(fig, light_p)
    assert fig.layout.font.color == "#1B2026"
    assert fig.layout.hoverlabel.bgcolor == "#FAF6EE"


def test_no_deprecated_st_underscore_bottom_and_no_legacy_olive_canvas():
    """src/ altında kullanımdan kaldırılan st._bottom ve eski çamurlu zeytin (#111611/#161C15/#182017) kalmamalıdır."""
    legacy_pat = re.compile(r"#(111611|161C15|182017|1A2219|253122|2D392A)\b", re.IGNORECASE)
    for py_file in sorted((ROOT / "src").rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "st._bottom" not in src, f"Deprecated st._bottom found in {py_file}"
        assert not legacy_pat.search(src), f"Legacy olive hex found in {py_file}: {legacy_pat.findall(src)}"

    app_src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert 'st.bottom if hasattr(st, "bottom")' in app_src

    svg_src = (ROOT / "assets" / "bist_analyst_hero.svg").read_text(encoding="utf-8")
    assert "#111622" in svg_src
    assert "#DF9E5B" in svg_src
    assert "#0B1220" not in svg_src
    assert "#182236" not in svg_src
