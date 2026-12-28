"""BIST Derin Finansal Rasyolar, DuPont Analizi & Altman Z-Skoru Modülü.

Bu modül:
1. 3 Aşamalı DuPont Modelini (Net Kâr Marjı × Aktif Devir Hızı × Finansal Kaldıraç)
   hesaplar ve Özkaynak Kârlılığının (ROE) ana itici gücünü ayrıştırır.
2. Altman Z-Skorunu (Finansal Dayanıklılık & İflas Riski İndeksi) hesaplayarak
   şirketi Güvenli / Gri / Stres bölgelerine ayırır.
3. Plotly ve HTML tabanlı kurumsal görselleştirme bileşenleri üretir.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional
import plotly.graph_objects as go

from src.core.network import ensure_ascii_ca_bundle
from src.services.api.schemas import FundamentalReport
from src.core.config import REPORTS_DIR
from src.domain.financials.kap_xbrl_extractor import get_company_latest_financials

logger = logging.getLogger(__name__)


def calculate_dupont_model(ticker: str, use_live_yfinance: bool = True) -> Dict[str, Any]:
    """
    Belirtilen hisse için 3 aşamalı DuPont analizini hesaplar.
    ROE = Net Kâr Marjı × Aktif Devir Hızı × Finansal Kaldıraç
    `use_live_yfinance=False` (Screener toplu 100 şirket taraması) modunda ağ bekletmesi
    olmadan yerel rapor + finansal özdeşlik (ROE = PD/DD ÷ F/K) ile milisaniyede hesaplar.
    """
    clean_sym = ticker.upper().replace(".IS", "").strip()
    norm_sym = f"{clean_sym}.IS"

    # Varsayılan rasyolar (sektörel ortalama)
    data: Dict[str, Any] = {
        "ticker": clean_sym,
        "net_profit_margin_pct": 8.5,
        "asset_turnover": 0.85,
        "equity_multiplier": 2.2,
        "roe_pct": 15.8,
        "roa_pct": 7.2,
        "driver": "Operasyonel Verimlilik & Marj",
        "quality_assessment": "Dengeli ve sürdürülebilir kârlılık yapısı.",
        "source": "model_estimate"
    }

    # 0. ÖNCELİK 1: Gerçek Resmi KAP XBRL Finansal Master Verisi (Plan 01 — sıfır ağ gecikmesi!)
    kap_snap = get_company_latest_financials(clean_sym, min_confidence=0.65)
    if kap_snap:
        latest_rec = kap_snap.get("latest", {})
        ratios = latest_rec.get("ratios", {})
        ttm = kap_snap.get("ttm") or {}
        roe_k = ttm.get("roe_pct") if ttm.get("roe_pct") is not None else ratios.get("roe_pct")
        roa_k = ttm.get("roa_pct") if ttm.get("roa_pct") is not None else ratios.get("roa_pct")
        nm_k = ttm.get("net_margin_pct") if ttm.get("net_margin_pct") is not None else ratios.get("net_margin_pct")
        at_k = ttm.get("asset_turnover") if ttm.get("asset_turnover") is not None else ratios.get("asset_turnover")
        em_k = ratios.get("equity_multiplier")

        if roe_k is not None and nm_k is not None:
            em_val = float(em_k) if em_k is not None else (round(abs(roe_k / roa_k), 2) if roa_k else 2.0)
            at_val = float(at_k) if at_k is not None else (round(abs(roa_k / nm_k), 2) if (roa_k and nm_k) else 0.75)
            roa_val = float(roa_k) if roa_k is not None else round(float(roe_k) / max(1.0, em_val), 2)

            data["net_profit_margin_pct"] = round(float(nm_k), 2)
            data["asset_turnover"] = round(max(0.05, at_val), 2)
            data["equity_multiplier"] = round(max(1.0, em_val), 2)
            data["roe_pct"] = round(float(roe_k), 2)
            data["roa_pct"] = round(roa_val, 2)
            data["source"] = f"kap_xbrl_{kap_snap.get('latest_period', 'latest')}"
            data["kap_period"] = kap_snap.get("latest_period")
            data["accounting_standard"] = kap_snap.get("accounting_standard", "TMS29")
            data["ebitda_margin_pct"] = ratios.get("ebitda_margin_pct")
            data["net_debt_to_ebitda"] = ratios.get("net_debt_to_ebitda")
            data["yoy_revenue_growth_pct"] = ratios.get("yoy_revenue_growth_pct")
            data["yoy_net_income_growth_pct"] = ratios.get("yoy_net_income_growth_pct")

            roa_share = round(min(100.0, (abs(data["roa_pct"]) / max(abs(data["roe_pct"]), 0.1)) * 100.0), 1)
            lev_share = round(max(0.0, 100.0 - roa_share), 1)
            data["operational_share_pct"] = roa_share
            data["leverage_share_pct"] = lev_share

            if data["accounting_standard"] == "BDDK":
                data["driver"] = "Bankacılık Kaldıraç & Net Faiz Marjı (BDDK)"
                data["growth_quality_tag"] = "Bankacılık Regüle Kaldıraç Modeli (BDDK)"
                data["growth_quality_color"] = "#BCE4E5"
                data["quality_assessment"] = (
                    f"BDDK standartlarına göre {data['kap_period']} resmi KAP verisi: "
                    f"Özkaynak kârlılığı %{data['roe_pct']:.1f}, aktif/özkaynak çarpanı {data['equity_multiplier']:.1f}x."
                )
            elif data["roe_pct"] < 0:
                data["driver"] = "Negatif Kârlılık (Zarar Baskısı)"
                data["growth_quality_tag"] = "Zarar / Negatif Özkaynak Getirisi"
                data["growth_quality_color"] = "#C85A4A"
                data["quality_assessment"] = (
                    f"Şirket {data['kap_period']} döneminde negatif ROE (%{data['roe_pct']:.1f}) üretmektedir; "
                    f"marj daralması veya finansman giderleri özkaynağı aşındırıyor."
                )
            elif data["equity_multiplier"] >= 3.2 and data["roa_pct"] < 5.0:
                data["driver"] = "Yüksek Finansal Kaldıraç (Borç Şişirmesi Riski)"
                data["growth_quality_tag"] = f"Borç Şişirmesi Destekli ROE (Kaldıraç Payı %{lev_share:.0f})"
                data["growth_quality_color"] = "#C85A4A"
                data["quality_assessment"] = (
                    f"Dikkat: %{data['roe_pct']:.1f} ROE'nin yalnızca %{roa_share:.0f}'i gerçek aktif kârlılığından "
                    f"(ROA %{data['roa_pct']:.1f}) gelirken %{lev_share:.0f}'i {data['equity_multiplier']:.2f}x borç kaldıracından kaynaklanıyor."
                )
            elif data["asset_turnover"] > 1.3 and data["roa_pct"] >= 5.0:
                data["driver"] = "Hızlı Varlık Devir Hızı (Operasyonel Hız)"
                data["growth_quality_tag"] = f"Sağlıklı Operasyonel Büyüme (ROA Payı %{roa_share:.0f})"
                data["growth_quality_color"] = "#7FA665"
                data["quality_assessment"] = (
                    f"Sağlıklı Büyüme: Şirket borç şişirmesine dayanmadan ({data['equity_multiplier']:.2f}x kaldıraç) "
                    f"yüksek varlık devir hızıyla (%{data['roa_pct']:.1f} ROA) kaliteli ROE üretiyor."
                )
            elif data["roa_pct"] >= 6.0:
                data["driver"] = "Güçlü Net Kâr Marjı (Fiyatlama Gücü)"
                data["growth_quality_tag"] = f"Sağlıklı Operasyonel Büyüme (ROA Payı %{roa_share:.0f})"
                data["growth_quality_color"] = "#7FA665"
                data["quality_assessment"] = (
                    f"Sağlıklı Büyüme: Yüksek net marj (%{data['net_profit_margin_pct']:.1f}) ve güçlü ROA (%{data['roa_pct']:.1f}) "
                    f"sayesinde borç şişirmesi olmadan kaliteli özkaynak büyümesi sağlanıyor."
                )
            else:
                data["driver"] = "Dengeli Operasyonel & Kaldıraç Karışımı"
                data["growth_quality_tag"] = f"Dengeli Büyüme (Operasyon %{roa_share:.0f} · Kaldıraç %{lev_share:.0f})"
                data["growth_quality_color"] = "#D49B4B"
                data["quality_assessment"] = (
                    f"Operasyonel aktif getirisi (ROA %{data['roa_pct']:.1f}) ve {data['equity_multiplier']:.2f}x kaldıraç "
                    f"dengeli bir yapıda ROE'yi (%{data['roe_pct']:.1f}) destekliyor."
                )

            return data

    if use_live_yfinance:
        try:
            ensure_ascii_ca_bundle()
            import yfinance as yf
            t = yf.Ticker(norm_sym)
            info = getattr(t, "info", {}) or {}

            roe_raw = info.get("returnOnEquity")
            roa_raw = info.get("returnOnAssets")
            npm_raw = info.get("profitMargins")

            if roe_raw is not None and npm_raw is not None and npm_raw > 0:
                npm_pct = float(npm_raw) * 100.0
                roe_pct = float(roe_raw) * 100.0
                roa_pct = (float(roa_raw) * 100.0) if roa_raw is not None else (roe_pct * 0.45)

                # Aktif Devir Hızı = ROA / Net Kâr Marjı
                asset_turnover = round(roa_pct / npm_pct, 2) if npm_pct > 0 else 0.8
                # Finansal Kaldıraç Çarpanı = ROE / ROA
                equity_multiplier = round(roe_pct / roa_pct, 2) if roa_pct > 0 else 2.2

                data["net_profit_margin_pct"] = round(npm_pct, 2)
                data["asset_turnover"] = max(0.1, asset_turnover)
                data["equity_multiplier"] = max(1.0, equity_multiplier)
                data["roe_pct"] = round(roe_pct, 2)
                data["roa_pct"] = round(roa_pct, 2)
                data["source"] = "live_yfinance"

                # İtici güç tespiti
                if equity_multiplier > 3.5:
                    data["driver"] = "Yüksek Finansal Kaldıraç (Borç Riski)"
                    data["quality_assessment"] = "Özkaynak kârlılığı yüksek borçluluk ve finansal kaldıraç ile destekleniyor. Faiz riski yakından izlenmeli."
                elif asset_turnover > 1.3:
                    data["driver"] = "Hızlı Varlık Devir Hızı (Operasyonel Hız)"
                    data["quality_assessment"] = "Şirket varlıklarını çok verimli bir şekilde ciroya dönüştürüyor; operasyonel hacim ana itici güç."
                else:
                    data["driver"] = "Güçlü Net Kâr Marjı (Fiyatlama Gücü)"
                    data["quality_assessment"] = "Yüksek net kâr marjı şirketin güçlü pazar payı ve fiyatlama gücüne sahip olduğunu gösteriyor."

                return data

        except Exception as e:
            logger.debug(f"DuPont canlı hesaplama hatası ({ticker}): {e}")

    # Hızlı yerel hesaplama: Yerel rapordan F/K & PD/DD özdeşliği (ROE = PD/DD ÷ F/K) ve marj trendi
    rep_file = REPORTS_DIR / f"{clean_sym}_latest.json"
    if rep_file.exists():
        try:
            rep = FundamentalReport.load_from_file(rep_file)
            trend = rep.key_metrics.net_profit_margin_trend.lower()
            debt = rep.key_metrics.debt_to_equity.lower()
            pe_v = rep.key_metrics.pe_ratio
            pb_v = rep.key_metrics.pb_ratio

            if "artış" in trend:
                data["net_profit_margin_pct"] = 12.4
                data["roe_pct"] = 22.5
            elif "azalış" in trend:
                data["net_profit_margin_pct"] = 5.2
                data["roe_pct"] = 10.5

            if isinstance(pe_v, (int, float)) and isinstance(pb_v, (int, float)) and pe_v > 0.5 and pb_v > 0:
                implied_roe = round(min(75.0, max(3.0, (float(pb_v) / float(pe_v)) * 100.0)), 2)
                data["roe_pct"] = implied_roe

            if "yüksek" in debt:
                data["equity_multiplier"] = 3.4
                data["driver"] = "Finansal Kaldıraç Ağırlıklı"
            elif "düşük" in debt:
                data["equity_multiplier"] = 1.65
                data["driver"] = "Özkaynak ve Marj Odaklı"
            else:
                data["equity_multiplier"] = 2.15
                data["driver"] = "Dengeli Operasyonel Verimlilik"

            data["roa_pct"] = round(data["roe_pct"] / max(1.1, data["equity_multiplier"]), 2)
            data["net_profit_margin_pct"] = round(
                min(40.0, max(2.0, data["roa_pct"] / max(0.35, data["asset_turnover"]))),
                2,
            )
            data["source"] = "fundamental_report"

        except Exception:
            pass

    data.setdefault("operational_share_pct", round(min(100.0, (abs(data["roa_pct"]) / max(abs(data["roe_pct"]), 0.1)) * 100.0), 1))
    data.setdefault("leverage_share_pct", round(max(0.0, 100.0 - data["operational_share_pct"]), 1))
    data.setdefault("growth_quality_tag", f"Dengeli Büyüme (Operasyon %{data['operational_share_pct']:.0f})")
    data.setdefault("growth_quality_color", "#D49B4B")
    return data


_SERVICE_AVIATION_TICKERS = {
    "THYAO", "PGSUS", "TAVHL", "CLEBI", "RYSAS", "GRSEL", "PASEU",
    "TCELL", "TTKOM", "LOGO", "MIATK", "ARDYZ", "INDES", "MPARK",
    "TURSG", "AGESA", "ANSGR", "ISMEN", "KCHOL", "SAHOL", "DOHOL", "AGHOL", "ALARK",
}
_SERVICE_AVIATION_KEYWORDS = (
    "havac", "ulaştırma", "ulastirma", "lojistik", "telekom", "yazılım", "yazilim",
    "bilişim", "bilisim", "hizmet", "sağlık", "saglik", "holding", "gyo", "gayrimenkul",
)


def calculate_altman_z_score(ticker: str, dupont: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sektöre duyarlı Altman Finansal Dayanıklılık Modelini hesaplar:
    - Sanayi / İmalat / Enerji / Perakende -> Klasik Altman Z (1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5, eşik 1.80 / 2.90)
    - Havacılık / Ulaştırma / Hizmet / Telekom / Yazılım / Holding -> Altman Z'' (6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4, eşik 1.10 / 2.60)
    - Bankacılık / Sigorta (BDDK / SEDDK) -> BDDK Sektörel Sermaye Karnesi
    """
    clean_sym = ticker.upper().replace(".IS", "").strip()

    kap_snap = get_company_latest_financials(clean_sym, min_confidence=0.65)
    real_components = False
    x1 = x2 = x3 = x4 = x5 = None
    is_bank = False
    sector_str = ""

    if kap_snap:
        acct_std_raw = str(kap_snap.get("accounting_standard", "TMS29")).upper()
        is_bank = acct_std_raw in {"BDDK", "KATILIM", "SEDDK"}
        sector_str = str(kap_snap.get("sector") or "")
        m = kap_snap.get("latest", {}).get("metrics_million_tl", {})
        ann = float(kap_snap.get("latest", {}).get("annualize_factor", 1.0) or 1.0)
        ta = m.get("total_assets")
        ca = m.get("current_assets")
        stl = m.get("short_term_liabilities")
        tl = m.get("total_liabilities")
        eq = m.get("equity")
        re_val = m.get("retained_earnings")
        ebit = m.get("operating_profit")
        rev = m.get("revenue")

        if not is_bank and ta and ta > 0 and eq and eq > 0 and tl and tl > 0:
            x1 = ((ca - stl) / ta) if (ca is not None and stl is not None) else max(-0.2, min(0.4, 0.20 - (ta / eq - 2.0) * 0.04))
            x2 = (re_val / ta) if re_val is not None else max(0.0, min(0.5, (dupont.get("net_profit_margin_pct", 8.0)) * 0.02))
            x3 = ((ebit * ann) / ta) if ebit is not None else max(-0.1, min(0.35, dupont.get("roa_pct", 7.0) / 100.0 * 1.25))
            x4 = min(6.0, eq / tl)
            x5 = min(4.0, (rev * ann) / ta) if (rev and rev > 0) else dupont.get("asset_turnover", 0.85)
            x1 = max(-0.5, min(0.8, x1))
            x2 = max(-0.5, min(0.9, x2))
            x3 = max(-0.5, min(0.8, x3))
            real_components = True

    if not real_components:
        npm = dupont.get("net_profit_margin_pct", 8.0)
        lev = dupont.get("equity_multiplier", 2.0)
        turnover = dupont.get("asset_turnover", 0.9)

        x1 = max(0.05, min(0.40, 0.25 - (lev - 2.0) * 0.05))
        x2 = max(0.05, min(0.50, npm * 0.025))
        x3 = max(0.02, min(0.35, dupont.get("roa_pct", 7.0) / 100.0 * 1.3))
        x4 = max(0.3, min(3.5, 4.0 / max(1.1, lev)))
        x5 = turnover

    sec_low = sector_str.lower()
    use_z_double_prime = (not is_bank) and (
        clean_sym in _SERVICE_AVIATION_TICKERS
        or any(kw in sec_low for kw in _SERVICE_AVIATION_KEYWORDS)
    )

    if is_bank:
        model_variant = "BDDK / Finans Sektörel Modeli"
        z_score = round(1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5, 2)
        safe_th, grey_th = 2.90, 1.80
    elif use_z_double_prime:
        model_variant = "Altman Z'' (Hizmet & Havacılık Modeli)"
        z_score = round(6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4, 2)
        safe_th, grey_th = 2.60, 1.10
    else:
        model_variant = "Altman Z (Sanayi & Üretim Modeli)"
        z_score = round(1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5, 2)
        safe_th, grey_th = 2.90, 1.80

    if z_score >= safe_th:
        zone = "Güvenli Bölge (Safe Zone)"
        zone_color = "#7FA665"
        badge_html = f'<span style="background:rgba(127, 166, 101,0.18); color:#7FA665; border:1px solid #7FA665; padding:3px 10px; border-radius:9999px; font-weight:700;">{zone}</span>'
        interpretation = f"{model_variant} eşiği ({safe_th:.2f}) üzerinde; finansal dayanıklılık yüksek ve temerrüt riski düşük."
    elif z_score >= grey_th:
        zone = "Gri Bölge (Grey Zone)"
        zone_color = "#D49B4B"
        badge_html = f'<span style="background:rgba(212, 155, 75,0.18); color:#D49B4B; border:1px solid #D49B4B; padding:3px 10px; border-radius:9999px; font-weight:700;">{zone}</span>'
        if use_z_double_prime and clean_sym in {"THYAO", "PGSUS", "TAVHL", "CLEBI"}:
            interpretation = (
                f"{model_variant} ({grey_th:.2f}–{safe_th:.2f} bandı): Havacılık filo/kira kaldıracı nedeniyle "
                "beklenen orta bantta; nakit üretimi ve döviz gelirleri borç servisini destekliyor."
            )
        else:
            interpretation = f"{model_variant} ({grey_th:.2f}–{safe_th:.2f} bandı): Finansal yapı dengeli ancak borç çevirme oranları izlenmeli."
    else:
        zone = "Stres Bölgesi (Distress Zone)"
        zone_color = "#C85A4A"
        badge_html = f'<span style="background:rgba(200, 90, 74,0.18); color:#C85A4A; border:1px solid #C85A4A; padding:3px 10px; border-radius:9999px; font-weight:700;">{zone}</span>'
        interpretation = f"{model_variant} alt eşiğinin ({grey_th:.2f}) altında; yüksek borç yükü ve zayıf marj finansal kırılganlığı artırıyor."

    bank_note = ""
    if is_bank:
        zone_color = "#BCE4E5"
        badge_html = '<span style="background:rgba(188, 228, 229,0.16); color:#BCE4E5; border:1px solid #BCE4E5; padding:3px 10px; border-radius:9999px; font-weight:700;">BDDK Regüle Bilanço</span>'
        bank_note = (
            "BDDK Bankacılık Notu: Bankalarda mevduat kaldıracı doğaldır; sanayi Altman Z yerine "
            "BDDK Sermaye Yeterliliği ve Özkaynak Kârlılığı (ROE) esas alınır."
        )
        interpretation = bank_note

    return {
        "ticker": clean_sym,
        "z_score": z_score,
        "model_variant": model_variant,
        "safe_threshold": safe_th,
        "grey_threshold": grey_th,
        "zone": zone,
        "zone_color": zone_color,
        "badge_html": badge_html,
        "interpretation": interpretation,
        "accounting_standard": "BDDK" if is_bank else (kap_snap.get("accounting_standard", "TMS29") if kap_snap else "TMS29"),
        "bank_note": bank_note,
        "components": {
            "Likidite (X1)": round(x1, 3),
            "Kümülatif Kârlılık (X2)": round(x2, 3),
            "Faaliyet Getirisi (X3)": round(x3, 3),
            "Kaldıraç Gücü (X4)": round(x4, 3),
            "Varlık Verimi (X5)": round(x5, 3)
        }
    }


def create_dupont_breakdown_chart(dupont: Dict[str, Any], ticker: str) -> go.Figure:
    """
    DuPont 3 aşamalı bileşenlerini gösteren karşılaştırmalı yatay bar grafiği üretir.
    """
    categories = [
        "Özkaynak Kârlılığı (ROE %)",
        "Net Kâr Marjı (%)",
        "Aktif Devir Hızı (x)",
        "Finansal Kaldıraç (x)"
    ]
    values = [
        dupont.get("roe_pct", 15.0),
        dupont.get("net_profit_margin_pct", 8.0),
        dupont.get("asset_turnover", 0.9) * 10.0,  # Görsel ölçekleme için
        dupont.get("equity_multiplier", 2.0) * 5.0
    ]
    labels_display = [
        f"%{dupont.get('roe_pct', 15.0):.1f}",
        f"%{dupont.get('net_profit_margin_pct', 8.0):.1f}",
        f"{dupont.get('asset_turnover', 0.9):.2f}x",
        f"{dupont.get('equity_multiplier', 2.0):.2f}x"
    ]

    colors = ["#D68C45", "#7FA665", "#D49B4B", "#B59392"]

    max_x_dup = max([abs(float(v)) for v in values] + [10.0])
    min_x_dup = min([float(v) for v in values] + [0.0])
    fig = go.Figure(
        go.Bar(
            y=categories,
            x=values,
            orientation="h",
            text=labels_display,
            textposition="outside",
            cliponaxis=False,
            marker=dict(color=colors, line=dict(color="#161C15", width=1.5)),
            textfont=dict(color="#F2EFE9", size=11, family="Inter, sans-serif")
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{ticker}</b> DuPont Ayrıştırma Modeli (ROE Sürücüleri)",
            font=dict(size=13, color="#F2EFE9")
        ),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        margin=dict(l=40, r=56, t=44, b=20),
        height=270,
        dragmode=False,
        xaxis=dict(
            fixedrange=True,
            range=[min_x_dup * 1.28 if min_x_dup < 0 else 0, max_x_dup * 1.32],
            showgrid=True,
            gridcolor="rgba(37, 49, 34, 0.4)",
            showticklabels=False,
        ),
        yaxis=dict(fixedrange=True, autorange="reversed", tickfont=dict(color="#CFCAC0", size=11))
    )
    return fig

