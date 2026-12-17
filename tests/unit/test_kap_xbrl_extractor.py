"""Plan 01 — Deterministik KAP XBRL Finansal Tablo Çıkarıcı & DuPont/Screener Entegrasyon Testleri."""

from __future__ import annotations

import pytest

from src.domain.financials.kap_xbrl_extractor import (
    MASTER_FINANCIALS_PATH,
    detect_unit_to_million_tl,
    extract_statement_from_pages,
    get_company_latest_financials,
    load_master_financials,
    parse_turkish_number,
)
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.domain.market.screener import build_screener_universe


def test_parse_turkish_number_variants():
    assert parse_turkish_number("618.870.910") == 618870910.0
    assert parse_turkish_number("(4.210)") == -4210.0
    assert parse_turkish_number("-870.644") == -870644.0
    assert parse_turkish_number("1.234,56") == 1234.56
    assert parse_turkish_number("-") is None
    assert parse_turkish_number("") is None


def test_detect_unit_to_million_tl():
    assert detect_unit_to_million_tl("Sunum Para Birimi 1.000 TL\nKonsolide") == 0.001
    assert detect_unit_to_million_tl("Sunum Para Birimi 1.000.000 TL\nKonsolide") == 1.0
    assert detect_unit_to_million_tl("Sunum Para Birimi TL\nKonsolide") == 1e-6
    assert detect_unit_to_million_tl("Sadece metin", metadata_unit="Bin TL") == 0.001
    assert detect_unit_to_million_tl("Sadece metin", metadata_unit="Milyon TL") == 1.0


def test_extract_industrial_statement_normalizes_and_validates_identity():
    pages = [
        {
            "page": 2,
            "monetary_unit": "",
            "content": (
                "Sunum Para Birimi 1.000 TL\n"
                "Finansal Durum Tablosu\n"
                "Nakit ve Nakit Benzerleri 3 31.845.162 36.159.144\n"
                "TOPLAM DÖNEN VARLIKLAR 250.000.000 210.000.000\n"
                "TOPLAM VARLIKLAR 618.870.910 536.532.103\n"
            ),
        },
        {
            "page": 3,
            "monetary_unit": "",
            "content": (
                "TOPLAM KISA VADELİ YÜKÜMLÜLÜKLER 193.955.131 156.923.254\n"
                "Kısa Vadeli Borçlanmalar 20 25.688.821 16.317.607\n"
                "Uzun Vadeli Borçlanmalar 20 18.910.830 6.251.061\n"
                "TOPLAM UZUN VADELİ YÜKÜMLÜLÜKLER 84.847.406 66.598.200\n"
                "Ana Ortaklığa Ait Özkaynaklar 334.974.960 311.325.001\n"
                "Geçmiş Yıllar Karları veya Zararları 167.752.740 132.642.898\n"
                "TOPLAM ÖZKAYNAKLAR 340.068.373 313.010.649\n"
            ),
        },
        {
            "page": 4,
            "monetary_unit": "",
            "content": (
                "Sunum Para Birimi 1.000 TL\n"
                "Cari Dönem 3 Aylık\n"
                "KAR VEYA ZARAR KISMI\n"
                "Hasılat 14 151.486.106 117.890.283 58.062.724 42.982.813\n"
                "BRÜT KAR (ZARAR) 47.496.247 36.438.999 17.834.570 12.467.626\n"
                "ESAS FAALİYET KARI (ZARARI) 36.000.000 25.000.000 12.000.000 9.000.000\n"
                "Ana Ortaklık Payları 19 26.470.603 15.114.555 11.227.027 6.182.113\n"
            ),
        },
        {
            "page": 6,
            "monetary_unit": "",
            "content": (
                "Sunum Para Birimi 1.000 TL\n"
                "Nakit Akış Tablosu\n"
                "Amortisman ve İtfa Gideri İle İlgili Düzeltmeler 8 7.832.289 4.862.684\n"
                "İşletme Faaliyetlerinden Nakit Akışları 32.000.000 18.000.000\n"
                "Maddi ve Maddi Olmayan Duran Varlıkların Alımından Kaynaklanan Nakit Çıkışları -12.000.000 -9.000.000\n"
            ),
        },
    ]

    rec = extract_statement_from_pages(pages, ticker="ASELS", year=2026, period="9A", accounting_standard="TMS29")
    m = rec["metrics_million_tl"]
    r = rec["ratios"]

    assert rec["extraction_confidence"] >= 0.95
    assert rec["balance_sheet_identity_ok"] is True
    assert m["total_assets"] == pytest.approx(618870.91, rel=1e-3)
    assert m["equity"] == pytest.approx(334974.96, rel=1e-3)
    assert m["revenue"] == pytest.approx(151486.11, rel=1e-3)
    assert m["net_income"] == pytest.approx(26470.60, rel=1e-3)
    assert m["ebitda"] == pytest.approx(43832.29, rel=1e-3)
    assert m["free_cash_flow"] == pytest.approx(20000.0, rel=1e-3)
    assert r["net_margin_pct"] == pytest.approx(17.47, abs=0.1)
    assert r["yoy_revenue_growth_pct"] == pytest.approx(28.5, abs=0.2)


def test_extract_bddk_bank_6col_and_footnote_code():
    pages = [
        {
            "page": 5,
            "monetary_unit": "",
            "content": (
                "Sunum Para Birimi 1.000.000 TL\n"
                "TP YP Toplam TP YP Toplam\n"
                "VARLIKLAR TOPLAMI 3.368.113 1.275.848 4.643.961 2.575.883 1.245.059 3.820.942\n"
                "ÖZKAYNAKLAR 5.2.13 520.566 -450 520.116 442.139 2.231 444.370\n"
            ),
        },
        {
            "page": 11,
            "monetary_unit": "",
            "content": (
                "GELİR VE GİDER KALEMLERİ\n"
                "FAİZ GELİRLERİ 5.4.1 659.430 518.777 247.452 190.009\n"
                "Mevduata Verilen Faizler -426.110 -363.853 -158.527 -128.422\n"
                "SÜRDÜRÜLEN FAALİYETLER DÖNEM NET KARI (ZARARI) 5.4.10 97.193 84.042 33.487 30.429\n"
            ),
        },
    ]

    rec = extract_statement_from_pages(pages, ticker="GARAN", year=2026, period="9A", accounting_standard="BDDK")
    m = rec["metrics_million_tl"]
    assert rec["accounting_standard"] == "BDDK"
    assert m["total_assets"] == pytest.approx(4643961.0, rel=1e-3)
    assert m["equity"] == pytest.approx(520116.0, rel=1e-3)
    assert m["revenue"] == pytest.approx(659430.0, rel=1e-3)
    assert m["net_income"] == pytest.approx(97193.0, rel=1e-3)
    assert rec["ratios"]["roe_pct"] == pytest.approx(24.92, abs=0.2)


def test_master_file_and_dupont_screener_wiring():
    if not MASTER_FINANCIALS_PATH.exists():
        pytest.skip("kap_financials_master.json henüz üretilmemiş")

    master = load_master_financials()
    assert master["summary"]["total_companies"] >= 90
    assert master["summary"]["high_confidence_companies"] >= 85

    asels = get_company_latest_financials("ASELS")
    assert asels is not None
    assert asels["latest_period"] in {"2026-9A", "2025-12A"}

    dup = calculate_dupont_model("ASELS", use_live_yfinance=False)
    assert str(dup.get("source", "")).startswith("kap_xbrl_")
    assert dup["net_profit_margin_pct"] > 5.0

    alt_bank = calculate_altman_z_score("GARAN", calculate_dupont_model("GARAN", use_live_yfinance=False))
    assert alt_bank["accounting_standard"] == "BDDK"
    assert "BDDK" in alt_bank["bank_note"]

    df = build_screener_universe()
    assert "kap_period" in df.columns
    assert "accounting_standard" in df.columns
    assert len(df) >= 90
