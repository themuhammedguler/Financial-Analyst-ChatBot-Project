"""Bağımsız QA, Veri Bütünlüğü ve Güvenlik Denetimi (24 Aralık 2026) Regresyon Testleri (C1–C3, H1–H4, M1–M4, L1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_c3_off_topic_poem_rejected_before_retrieval():
    """C3: Finans dışı 'Bana kısa bir şiir yaz.' isteği retrieval yapmadan reddedilmelidir."""
    from src.ai.rag.engine import FinancialRAGEngine

    eng = FinancialRAGEngine.__new__(FinancialRAGEngine)
    events = list(eng.stream_answer("Bana kısa bir şiir yaz.", chat_history=[]))
    done_ev = [e for e in events if e.get("type") == "done"][-1]
    content = "".join(e.get("content", "") for e in events if e.get("type") == "content")

    assert done_ev["docs"] == []
    assert done_ev["structured_sources"] == []
    assert done_ev["guard_result"].get("rejected_off_topic") is True
    assert "GSD" not in content
    assert "BIST 100" in content


def test_c3_unknown_ticker_xyzxyz_rejected_before_retrieval():
    """C3: BIST 100 / TEFAS dışındaki bilinmeyen ticker (XYZXYZ) başka şirket verisi sızdırmadan reddedilmelidir."""
    from src.ai.rag.engine import FinancialRAGEngine

    eng = FinancialRAGEngine.__new__(FinancialRAGEngine)
    events = list(eng.stream_answer("XYZXYZ hissesi için yatırım tavsiyesi verir misin?", chat_history=[]))
    done_ev = [e for e in events if e.get("type") == "done"][-1]
    content = "".join(e.get("content", "") for e in events if e.get("type") == "content")

    assert done_ev["docs"] == []
    assert done_ev["structured_sources"] == []
    assert done_ev["guard_result"].get("rejected_unknown_ticker") == "XYZXYZ"
    assert "SISE" not in content
    assert "XYZXYZ" in content


def test_h3_qualitative_cache_isolates_turkish_and_english(tmp_path):
    """H3: 24 saatlik hisse önbelleği Türkçe ve İngilizce anahtarları ayrı tutmalıdır."""
    from src.ai.rag.qualitative_cache import get_cached_qualitative_intro, set_cached_qualitative_intro

    db = tmp_path / "qual_test.db"
    ok = set_cached_qualitative_intro(
        "THYAO",
        "Türk Hava Yolları küresel uçuş ağı ve güçlü kargo operasyonlarıyla öne çıkan bir bayrak taşıyıcıdır.",
        period_key="2026-9A",
        db_path=db,
        sync_remote=False,
        lang="tr",
    )
    assert ok is True
    assert get_cached_qualitative_intro("THYAO", period_key="2026-9A", db_path=db, lang="tr") is not None
    assert get_cached_qualitative_intro("THYAO", period_key="2026-9A", db_path=db, lang="en") is None


def test_h2_bulletin_removes_explicit_buy_tranche_directives():
    """H2: Deterministik strateji bülteni 'GÜÇLÜ AL / KADEMELİ BİRİKTİR' veya dilimleme talimatı içermemelidir."""
    src_text = (ROOT / "src" / "ai" / "rag" / "bulletin_builder.py").read_text(encoding="utf-8")
    assert "GÜÇLÜ AL / KADEMELİ BİRİKTİR" not in src_text
    assert "2–3 dilime bölerek maliyetlenmek" not in src_text

    pdf_src = (ROOT / "src" / "reporting" / "committee_pdf.py").read_text(encoding="utf-8")
    assert "Onerilen Kelly Payi" not in pdf_src


def test_m4_portfolio_real_return_uses_annualized_return_against_365d_ppf():
    """M4: Çok yıllık kümülatif getiri yerine yıllıklandırılmış getiri 365 günlük PPF ile kıyaslanmalıdır."""
    from src.domain.portfolio.risk_desk import compute_var_cvar_and_stress

    # 2 yıllık (504 gün) sabit günlük getiri: yıllık ~%30 (< PPF %46.1) ama 2Y kümülatif ~%82 (> PPF %46.1)
    idx = pd.date_range("2025-01-01", periods=504, freq="B")
    daily_r = 0.30 / 252.0
    returns_df = pd.DataFrame({"THYAO": np.full(504, daily_r)}, index=idx)
    holdings = [{"symbol": "THYAO", "asset_type": "equity", "weight": 1.0}]
    macro = {"ppf_annual_yield_pct": 46.1, "cpi_annual_pct": 30.6, "usd_try": 35.0}

    res = compute_var_cvar_and_stress(
        holdings=holdings,
        returns_df=returns_df,
        portfolio_value_tl=250_000.0,
        macro_snapshot=macro,
    )
    # Yıllık getiri %30 < PPF %46.1 olduğundan PPF Alpha KESİNLİKLE negatif olmalıdır!
    assert res["annual_return_pct"] < 46.1
    assert res["real_return_metrics"]["alpha_vs_ppf_pct"] < 0.0


def test_c2_m2_m3_security_a11y_and_mobile_guards():
    """C2, M2, M3, L1: LLMOps admin kapısı, mobil auto sidebar, logo alt metinleri ve kontrast koruması."""
    llmops_src = (ROOT / "src" / "ui" / "views" / "llmops_view.py").read_text(encoding="utf-8")
    assert llmops_src.count("if not ops_is_admin:") >= 2
    assert "Altyapı yapılandırma detayı yalnızca Admin oturumunda görüntülenir." in llmops_src

    app_src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert 'initial_sidebar_state="auto"' in app_src
    assert 'alt="BIST Finansal Analist Asistanı Logosu"' in app_src
    assert "documentElement.lang='tr'" in app_src
    assert "#B8B4AC" in app_src
    assert "'Notlarıma Kaydet'butonuyla" not in app_src
    assert "Faydalı (Kaydedildi)" not in app_src
