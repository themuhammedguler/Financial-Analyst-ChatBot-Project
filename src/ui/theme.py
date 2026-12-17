"""Sanzo Wada — A Dictionary of Color Combinations (Haishoku Sōkan) Tasarım Sistemi.

Seçilen Otantik Palet: **Combination #268**
- Deep Slate Olive  (#253122) — Mimari koyu yüzey temeli
- Raw Sienna        (#BB7125) — Birincil sıcak vurgu (buton, aktif sekme, rozet çerçevesi)
- Nile Blue         (#BCE4E5) — İkincil serin mineral veri vurgusu
- Light Brown Drab  (#B59392) — Üçüncül editoryal sıcak nötr vurgu

Finansal semantik pigmentler (aynı Wada toprak/mineral ailesiyle uyumlu):
- Pozitif / Yükseliş : Olive Sage (#7FA665 / #A3C586)
- Negatif / Düşüş    : Madder Terracotta (#C85A4A / #E08679)
- Uyarı / Nötr       : Warm Ochre (#D49B4B)
"""

from __future__ import annotations

PALETTE_NAME = "Sanzo Wada — Combination #268 (Deep Slate Olive · Raw Sienna · Light Brown Drab · Nile Blue)"

# Çekirdek Yüzey Hiyerarşisi (Obsidian -> Deep Slate Olive)
BG_CANVAS = "#111611"
BG_SIDEBAR = "#161C15"
BG_SURFACE = "#1A2219"
BG_ELEVATED = "#253122"  # Authentic Sanzo Wada: Deep Slate Olive
BORDER_SUBTLE = "#2D392A"
BORDER_STRONG = "#3E4E3A"

# Sanzo Wada Combination #268 Vurgu Pigmentleri
ACCENT_PRIMARY = "#BB7125"      # Raw Sienna
ACCENT_PRIMARY_HOVER = "#D68C45"
ACCENT_SECONDARY = "#BCE4E5"    # Nile Blue
ACCENT_TERTIARY = "#B59392"     # Light Brown Drab

# Tipografi (Sıcak Washi Parşömen & Sıcak Taş Grisi)
TEXT_PRIMARY = "#F2EFE9"
TEXT_SECONDARY = "#CFCAC0"
TEXT_MUTED = "#9B968D"

# Finansal Semantik Renkler
SEMANTIC_POSITIVE = "#7FA665"
SEMANTIC_POSITIVE_LIGHT = "#A3C586"
SEMANTIC_NEGATIVE = "#C85A4A"
SEMANTIC_NEGATIVE_LIGHT = "#E08679"
SEMANTIC_WARNING = "#D49B4B"

# Çoklu Grafik Serileri (TEFAS / Kıyaslama / Portföy / LLMOps)
CHART_SERIES_COLORS = [
    "#D68C45",  # Raw Sienna Light
    "#BCE4E5",  # Nile Blue
    "#A3C586",  # Olive Sage
    "#B59392",  # Light Brown Drab
    "#D49B4B",  # Warm Ochre
    "#C85A4A",  # Madder Terracotta
    "#89A894",  # Muted Mineral Green
]

PLOT_BG = "rgba(26, 34, 25, 0.55)"
GRID_COLOR = "rgba(188, 228, 229, 0.10)"
HOVER_BG = "#161C15"
HOVER_BORDER = "#BB7125"
