"""Sprint 1–4 Veri Doğruluğu, Dürüst Fallback, Yedekleme ve API Güvenlik Testleri."""

from __future__ import annotations

import json
import pandas as pd

from src.domain.equity.earnings_surprise import analyze_earnings_surprise
from src.domain.market.screener import filter_and_rank_screener
from src.core.storage import (
    export_user_workspace_backup,
    import_user_workspace_backup,
    load_watchlist,
    load_saved_notes,
    load_user_portfolio,
)


def test_earnings_surprise_uses_kap_master_and_never_fabricates_fake_data():
    """THYAO resmi KAP XBRL verisini kullanmalı; bilinmeyen hisse uydurma %35.8 üretmemelidir."""
    thyao = analyze_earnings_surprise("THYAO", allow_live_yfinance=False)
    assert thyao["data_available"] is True
    assert "KAP" in thyao["source"]

    unknown = analyze_earnings_surprise("ZZZZZ", allow_live_yfinance=False)
    assert unknown["data_available"] is False
    assert unknown["current_net_profit_million"] == 0.0
    assert unknown["net_profit_growth_pct"] == 0.0
    assert unknown["surprise_category"] == "Veri Bekleniyor"


def test_screener_filter_and_rank_handles_none_multiples_cleanly():
    """F/K veya temettü değeri None olan hisseler filtre/sıralamada çökmeden listelenmelidir."""
    df = pd.DataFrame([
        {"ticker": "THYAO", "sector": "Ulaştırma", "roe_pct": 14.0, "z_score": 1.8, "pe_ratio": 4.5, "pb_ratio": 0.42, "dividend_yield_pct": None, "composite_score": 70.0},
        {"ticker": "ASELS", "sector": "Savunma", "roe_pct": 12.5, "z_score": 1.9, "pe_ratio": None, "pb_ratio": None, "dividend_yield_pct": None, "composite_score": 65.0},
    ])
    ranked = filter_and_rank_screener(df, sector="Tümü", min_roe=10.0, min_z_score=1.2, sort_by="pe_ratio", ascending=True, top_n=10)
    assert len(ranked) == 2
    assert ranked.iloc[0]["ticker"] == "THYAO"
    assert ranked.iloc[1]["ticker"] == "ASELS"


def test_user_workspace_backup_and_restore_roundtrip(tmp_path, monkeypatch):
    """Portföy, izleme listesi ve analist notları JSON olarak dışa aktarılıp eksiksiz geri yüklenebilmelidir."""
    monkeypatch.setattr("src.core.storage.USER_DATA_DIR", tmp_path)
    monkeypatch.setattr("src.core.storage._get_pg_connection", lambda: None)
    uid = "test_backup_uid"
    payload = {
        "schema_version": 1,
        "watchlist": ["THYAO", "ASELS"],
        "notes": [{"ticker": "THYAO", "title": "Filo", "content": "Güçlü nakit"}],
        "portfolio": [
            {"asset_type": "BIST", "symbol": "THYAO", "weight_pct": 60.0},
            {"asset_type": "TEFAS", "symbol": "AFA", "weight_pct": 40.0},
        ],
    }
    stats = import_user_workspace_backup(json.dumps(payload), user_id=uid)
    assert stats["watchlist"] == 2
    assert stats["notes"] == 1
    assert stats["portfolio"] == 2

    wl = load_watchlist(user_id=uid)
    assert "THYAO" in wl and "ASELS" in wl
    assert len(load_saved_notes(user_id=uid)) == 1
    assert len(load_user_portfolio(user_id=uid)) == 2

    exported = json.loads(export_user_workspace_backup(user_id=uid))
    assert "THYAO" in exported["watchlist"]
    assert len(exported["notes"]) == 1
