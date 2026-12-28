"""Borsa İstanbul Canlı Piyasa ve Fiyat Grafiği Modülü.

Bu modül, Yahoo Finance (BIST .IS sembolleri) üzerinden hisse senetlerinin
anlık fiyatlarını, piyasa değerini, değerleme rasyolarını (F/K, PD/DD),
teknik hareketli ortalamalarını (SMA 20/50/200) ve RSI göstergesini çeker;
Plotly tabanlı kurumsal karanlık temalı interaktif Mum Grafiği (Candlestick) üretir.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.network import ensure_ascii_ca_bundle

logger = logging.getLogger(__name__)

# BIST Resmi Ödenmiş Sermaye (Hisse Adedi) Yedek Tablosu
# Yahoo Finance .info ucu bulut sunucularında hız sınırına takıldığında
# Canlı Fiyat × Ödenmiş Sermaye ile anlık Piyasa Değeri hesaplar ("Veri Yok" düşüşünü önler).
BIST_PAID_IN_SHARES: Dict[str, int] = {
    "THYAO": 1_380_000_000,
    "ASELS": 4_560_000_000,
    "AKBNK": 5_200_000_000,
    "GARAN": 4_200_000_000,
    "ISCTR": 25_000_000_000,
    "YKBNK": 8_447_051_284,
    "HALKB": 7_184_778_050,
    "VAKBN": 9_915_921_523,
    "TSKB": 2_800_000_000,
    "ALBRK": 2_500_000_000,
    "TUPRS": 1_926_795_598,
    "EREGL": 7_000_000_000,
    "PGSUS": 500_000_000,
    "TAVHL": 363_281_250,
    "BIMAS": 607_200_000,
    "MGROS": 181_054_233,
    "SOKM": 593_290_008,
    "KCHOL": 2_535_898_050,
    "SAHOL": 2_100_375_969,
    "DOHOL": 2_616_938_288,
    "AGHOL": 243_534_518,
    "TKFEN": 370_000_000,
    "FROTO": 350_910_000,
    "TOASO": 500_000_000,
    "DOAS": 220_000_000,
    "TTRAK": 100_067_000,
    "OTKAR": 120_000_000,
    "ARCLK": 675_728_205,
    "VESTL": 335_456_275,
    "SISE": 3_063_214_056,
    "TCELL": 2_200_000_000,
    "TTKOM": 3_500_000_000,
    "ENKAI": 6_000_000_000,
    "SASA": 43_815_615_360,
    "HEKTS": 8_430_000_000,
    "PETKM": 2_534_400_000,
    "ASTOR": 998_000_000,
    "ALARK": 435_000_000,
    "EKGYO": 3_800_000_000,
    "KRDMD": 1_140_226_145,
    "GUBRF": 334_000_000,
    "OYAKC": 4_861_655_783,
    "CIMSA": 945_591_494,
    "ULKER": 369_275_855,
    "AEFES": 592_105_263,
    "CCOLA": 2_798_079_010,
    "BRSAN": 141_750_000,
    "KONTR": 650_000_000,
    "ENJSA": 1_181_068_967,
    "AKSEN": 1_226_340_000,
}


def _format_market_cap_tl(raw_mcap: float) -> str:
    """TL bazlı piyasa değerini Milyar / Milyon TL formatında okunaklı metne çevirir."""
    if raw_mcap >= 1e9:
        return f"{raw_mcap / 1e9:.2f} Milyar TL"
    return f"{raw_mcap / 1e6:.1f} Milyon TL"


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Göreceli Güç Endeksi (RSI) hesaplar."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


# Borsa kodu değişen BIST 100 hisseleri için canlı Yahoo Finance sembol yönlendirmesi
BIST_YAHOO_ALIASES: Dict[str, str] = {
    "KOZAL": "TRALT",
    "KOZAA": "TRMET",
    "IPEKE": "TRENJ",
}


def fetch_ticker_market_data(
    ticker: str,
    period: str = "1y"
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Belirtilen BIST hissesi için Yahoo Finance'den geçmiş fiyat serisini ve piyasa metriklerini çeker.
    """
    ensure_ascii_ca_bundle()
    import yfinance as yf

    clean_sym = ticker.upper().replace(".IS", "").strip()
    yahoo_sym = BIST_YAHOO_ALIASES.get(clean_sym, clean_sym)
    norm_sym = f"{yahoo_sym}.IS"

    metrics: Dict[str, Any] = {
        "ticker": clean_sym,
        "symbol": norm_sym,
        "current_price": None,
        "previous_close": None,
        "change_val": None,
        "change_pct": None,
        "day_low": None,
        "day_high": None,
        "fifty_two_week_low": None,
        "fifty_two_week_high": None,
        "volume": None,
        "market_cap_str": "Veri Yok",
        "pe_ratio": None,
        "pb_ratio": None,
        "rsi_14": None,
        "sma_50": None,
        "sma_200": None,
        "status": "ok"
    }

    _fetch_period_map = {
        "1mo": "2y",
        "3mo": "2y",
        "6mo": "2y",
        "1y": "2y",
        "2y": "5y",
        "5y": "5y",
    }
    _visible_bars_map = {
        "1mo": 22,
        "3mo": 66,
        "6mo": 132,
        "1y": 252,
        "2y": 504,
    }

    try:
        t = yf.Ticker(norm_sym)
        fetch_p = _fetch_period_map.get(period, period)
        df_full = t.history(period=fetch_p)
        if df_full is None or df_full.empty:
            df_full = t.history(period=period)
        if df_full is None or df_full.empty:
            metrics["status"] = "no_data"
            return None, metrics

        # İndeksi datetime formatına garanti et ve boş/NaN kapanış satırlarını temizle
        df_full.index = pd.to_datetime(df_full.index)
        if "Close" in df_full.columns:
            df_full = df_full.dropna(subset=["Close"])
        if df_full.empty:
            metrics["status"] = "no_data"
            return None, metrics

        # Teknik göstergeleri TAM seri üzerinde hesapla (SMA 200 ilk günden itibaren kesintisiz çizilsin!)
        df_full["SMA20"] = df_full["Close"].rolling(window=20, min_periods=1).mean()
        df_full["SMA50"] = df_full["Close"].rolling(window=50, min_periods=1).mean()
        df_full["SMA200"] = df_full["Close"].rolling(window=200, min_periods=30).mean()
        df_full["RSI"] = calculate_rsi(df_full["Close"], 14)

        df_52w = df_full.tail(252)
        vis_bars = _visible_bars_map.get(period)
        df = df_full.tail(vis_bars).copy() if (vis_bars and len(df_full) > vis_bars) else df_full.copy()

        # Son gün değerleri
        last_row = df.iloc[-1]
        prev_close = df["Close"].iloc[-2] if len(df) > 1 else last_row["Close"]
        curr_price = float(last_row["Close"])
        change_val = curr_price - float(prev_close)
        change_pct = (change_val / float(prev_close)) * 100 if prev_close else 0.0

        metrics["current_price"] = curr_price
        metrics["previous_close"] = float(prev_close)
        metrics["change_val"] = change_val
        metrics["change_pct"] = change_pct
        metrics["day_low"] = float(last_row["Low"])
        metrics["day_high"] = float(last_row["High"])
        metrics["volume"] = int(last_row["Volume"])

        # 52 Haftalık aralık
        metrics["fifty_two_week_low"] = float(df_52w["Low"].min())
        metrics["fifty_two_week_high"] = float(df_52w["High"].max())

        # Son RSI ve SMA değerleri
        metrics["rsi_14"] = float(df["RSI"].dropna().iloc[-1]) if not df["RSI"].dropna().empty else None
        metrics["sma_50"] = float(df["SMA50"].dropna().iloc[-1]) if not df["SMA50"].dropna().empty else None
        metrics["sma_200"] = float(df["SMA200"].dropna().iloc[-1]) if not df["SMA200"].dropna().empty else None

        # Ticker info + fast_info + resmi ödenmiş sermaye (4 katmanlı Piyasa Değeri şelalesi)
        info: Dict[str, Any] = {}
        try:
            info = getattr(t, "info", {}) or {}
        except Exception as info_exc:
            logger.debug(f"Yahoo .info erişilemedi ({clean_sym}), fast_info/sermaye yedeği kullanılıyor: {info_exc}")

        fast_info: Dict[str, Any] = {}
        try:
            fi_obj = getattr(t, "fast_info", None)
            if fi_obj is not None:
                fast_info = {
                    "market_cap": fi_obj.get("market_cap") if hasattr(fi_obj, "get") else getattr(fi_obj, "market_cap", None),
                    "shares": fi_obj.get("shares") if hasattr(fi_obj, "get") else getattr(fi_obj, "shares", None),
                }
        except Exception:
            pass

        raw_mcap = info.get("marketCap") or fast_info.get("market_cap")
        if not (isinstance(raw_mcap, (int, float)) and raw_mcap > 0):
            shares = info.get("sharesOutstanding") or fast_info.get("shares") or BIST_PAID_IN_SHARES.get(clean_sym)
            if isinstance(shares, (int, float)) and shares > 0 and curr_price > 0:
                raw_mcap = float(curr_price) * float(shares)

        if isinstance(raw_mcap, (int, float)) and raw_mcap > 0:
            metrics["market_cap"] = float(raw_mcap)
            metrics["market_cap_str"] = _format_market_cap_tl(float(raw_mcap))

        pe = info.get("trailingPE") or info.get("forwardPE")
        if isinstance(pe, (int, float)) and pe > 0:
            metrics["pe_ratio"] = round(float(pe), 2)

        pb = info.get("priceToBook")
        if isinstance(pb, (int, float)) and pb > 0:
            metrics["pb_ratio"] = round(float(pb), 2)

        return df, metrics

    except Exception as e:
        logger.error(f"Piyasa verisi çekilirken hata ({ticker}): {e}")
        metrics["status"] = "error"
        metrics["error"] = str(e)
        return None, metrics


def create_candlestick_chart(
    df: pd.DataFrame,
    ticker: str,
    company_name: str,
    kap_events: Optional[list] = None,
) -> go.Figure:
    """
    Fiyat mumları, hareketli ortalamalar, işlem hacmi ve isteğe bağlı sıfır-taşmalı
    hover-only KAP olay pinlerini içeren interaktif Plotly grafiği üretir.
    """
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
        specs=[[{"secondary_y": False}], [{"secondary_y": False}]]
    )

    # 1. Mum Grafiği (Candlestick — Sanzo Wada Jasper Green & Pompeian Red)
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Fiyat",
            increasing_line_color=pal["semantic_pos"],
            increasing_fillcolor=pal["semantic_pos"],
            decreasing_line_color=pal["semantic_neg"],
            decreasing_fillcolor=pal["semantic_neg"],
        ),
        row=1, col=1
    )

    # 2. Hareketli Ortalamalar (SMA)
    if "SMA20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["SMA20"],
                mode="lines", name="SMA 20",
                line=dict(color=pal["accent_hover"], width=1.5)
            ),
            row=1, col=1
        )
    if "SMA50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["SMA50"],
                mode="lines", name="SMA 50",
                line=dict(color=pal["accent_secondary"], width=1.6)
            ),
            row=1, col=1
        )
    if "SMA200" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["SMA200"],
                mode="lines", name="SMA 200 (Ana Trend)",
                line=dict(color=pal["accent_tertiary"], width=1.9, dash="dot")
            ),
            row=1, col=1
        )

    # 2.5 Sıfır-Taşmalı KAP Olay Pinleri (Yalnızca zarif elmas işaretçi + hover kartı, metin etiketi YOK)
    has_kap_pins = False
    if kap_events and not df.empty and "High" in df.columns and "Close" in df.columns:
        idx_naive = df.index.tz_localize(None) if getattr(df.index, "tz", None) is not None else df.index
        close_pct = df["Close"].pct_change() * 100.0
        pin_x, pin_y, pin_colors, pin_hovers = [], [], [], []
        seen_days: Dict[Any, int] = {}

        for ev in kap_events[:15]:
            raw_dt = str(ev.get("time_str") or ev.get("Tarih") or ev.get("publish_date") or "").strip()
            if not raw_dt:
                continue
            ev_dt = pd.to_datetime(raw_dt, dayfirst=True, errors="coerce")
            if pd.isna(ev_dt):
                continue
            ev_day = ev_dt.normalize()
            if ev_day < idx_naive.min().normalize() or ev_day > idx_naive.max().normalize():
                continue
            pos = int(np.argmin(np.abs((idx_naive.normalize() - ev_day).days)))
            matched_x = df.index[pos]
            stack_i = seen_days.get(matched_x, 0)
            seen_days[matched_x] = stack_i + 1
            base_high = float(df["High"].iloc[pos])
            y_pin = base_high * (1.018 + 0.016 * stack_i)

            sent = str(ev.get("sentiment") or ev.get("Etki") or "Nötr").lower()
            p_col = pal["semantic_pos"] if "pozitif" in sent else (pal["semantic_neg"] if "negatif" in sent else pal["accent_hover"])
            cat_s = str(ev.get("category") or ev.get("Kategori") or "KAP")
            sum_s = str(ev.get("summary") or ev.get("Başlık") or ev.get("title") or "KAP Bildirimi").strip()
            if len(sum_s) > 95:
                sum_s = sum_s[:92].rstrip() + "..."
            day_ret = close_pct.iloc[pos]
            ret_s = f"%{float(day_ret):+.2f}" if pd.notna(day_ret) else "—"

            pin_x.append(matched_x)
            pin_y.append(y_pin)
            pin_colors.append(p_col)
            pin_hovers.append(
                f"<b>KAP · {cat_s}</b> ({raw_dt[:10]})<br>"
                f"{sum_s}<br>"
                f"Günlük Hisse Tepkisi: <b>{ret_s}</b>"
            )

        if pin_x:
            has_kap_pins = True
            fig.add_trace(
                go.Scatter(
                    x=pin_x,
                    y=pin_y,
                    mode="markers",
                    name="KAP Olayları",
                    marker=dict(
                        symbol="diamond",
                        size=9,
                        color=pin_colors,
                        line=dict(color=pal["text_primary"], width=1.1),
                    ),
                    text=pin_hovers,
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=1, col=1,
            )

    # 3. İşlem Hacmi (Volume)
    colors = [
        pal["semantic_pos"] if c >= o else pal["semantic_neg"]
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Hacim",
            marker=dict(color=colors, opacity=0.75),
        ),
        row=2, col=1
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{company_name} ({ticker})</b> Fiyat & Hacim Grafiği",
            font=dict(size=15, color=pal["text_primary"], family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.98,
            yanchor="top",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["text_muted"]),
        dragmode="pan",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.14,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            bordercolor=pal["border_subtle"],
            borderwidth=1,
            font=dict(size=11, color=pal["text_primary"]),
        ),
        margin=dict(l=45, r=55, t=105, b=72),
        height=560,
        xaxis=dict(
            gridcolor=pal["grid_color"],
            showgrid=True,
            rangeslider=dict(visible=False),
            rangeselector=dict(
                x=0.0,
                xanchor="left",
                y=1.03,
                yanchor="bottom",
                buttons=[
                    dict(count=1, label="1 Ay", step="month", stepmode="backward"),
                    dict(count=3, label="3 Ay", step="month", stepmode="backward"),
                    dict(count=6, label="6 Ay", step="month", stepmode="backward"),
                    dict(count=1, label="1 Yıl", step="year", stepmode="backward"),
                    dict(step="all", label="Tümü")
                ],
                bgcolor=pal["bg_elevated"],
                activecolor=pal["accent_primary"],
                font=dict(color=pal["text_primary"], size=10.5)
            )
        ),
        xaxis2=dict(
            gridcolor=pal["grid_color"],
            showgrid=True
        ),
        yaxis=dict(
            title="Fiyat (TL)",
            gridcolor=pal["grid_color"],
            showgrid=True,
            side="right"
        ),
        yaxis2=dict(
            title="Hacim",
            gridcolor=pal["grid_color"],
            showgrid=True,
            side="right"
        ),
    )

    if has_kap_pins and not df.empty:
        y_min = float(df["Low"].min())
        y_max = float(df["High"].max())
        pad_low = (y_max - y_min) * 0.04 if y_max > y_min else y_min * 0.02
        fig.update_yaxes(range=[max(0.0, y_min - pad_low), y_max * 1.07], row=1, col=1)

    return apply_wada_plotly_theme(fig, pal)
