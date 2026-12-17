"""Plan 10 — Hafif Dahili Auth, 4 Sayfalık Yatırım Komitesi PDF & Forecaster Köprüsü Testleri."""

from __future__ import annotations

from pathlib import Path

from src.core.auth import (
    authenticate_user,
    create_guest_session,
    hash_password,
    migrate_guest_data_to_user,
    register_user,
    verify_password,
)
from src.reporting.committee_pdf import generate_committee_html_bulletin, generate_committee_pdf_bytes
from src.services.api.forecaster_bridge import get_bidirectional_forecaster_signal
from src.services.api.schemas import FundamentalReport, KeyMetrics


def _sample_report() -> FundamentalReport:
    return FundamentalReport(
        ticker="THYAO",
        company_name="Türk Hava Yolları A.O.",
        report_date="2026-12-11",
        sentiment_score=0.68,
        sentiment_label="Pozitif",
        fundamental_summary="Güçlü yolcu hacmi, döviz bazlı ciro ve yüksek özkaynak üretimi ile öne çıkmaktadır.",
        key_metrics=KeyMetrics(
            pe_ratio=5.4,
            pb_ratio=1.1,
            net_profit_margin_trend="Artış",
            debt_to_equity="Düşük/Yönetilebilir",
        ),
        catalysts=["Uluslararası transit yolcu büyümesi", "Kargo gelirlerindeki güçlü seyir"],
        risk_factors=["Akaryakıt fiyat oynaklığı", "Küresel jeopolitik gelişmeler"],
    )


def test_internal_auth_register_login_bruteforce_and_guest_migration(tmp_path: Path):
    db = tmp_path / "auth_test.db"

    h = hash_password("GucluParola2026!")
    assert verify_password("GucluParola2026!", h) is True
    assert verify_password("YanlisParola", h) is False

    ok, _msg, user = register_user("analist_mg", "Bist2026!", db_path=db)
    assert ok is True and user is not None and user["username"] == "analist_mg"

    ok_dup, _, _ = register_user("analist_mg", "Bist2026!", db_path=db)
    assert ok_dup is False

    ok_login, _, logged = authenticate_user("analist_mg", "Bist2026!", db_path=db)
    assert ok_login is True and logged["user_id"] == user["user_id"]

    # Brute-force koruması: 5 hatalı deneme -> 6. deneme kilitli
    for _ in range(5):
        ok_bad, _, _ = authenticate_user("analist_mg", "wrong", db_path=db)
        assert ok_bad is False
    ok_locked, lock_msg, _ = authenticate_user("analist_mg", "Bist2026!", db_path=db)
    assert ok_locked is False and "60 saniye" in lock_msg

    guest = create_guest_session()
    assert guest["is_guest"] is True
    migrated = migrate_guest_data_to_user(guest["user_id"], user["user_id"], db_path=db)
    assert migrated >= 0


def test_4page_committee_pdf_and_html_bulletin():
    rep = _sample_report()
    fc = get_bidirectional_forecaster_signal(
        "THYAO",
        market_info={"current_price": 332.75, "change_pct": 5.97, "sma_50": 310.0, "sma_200": 295.0, "rsi_14": 60.3},
        fundamental_sentiment=0.68,
        use_live_network=False,
    )
    assert fc["combined_decision"] in {"GÜÇLÜ AL", "AL / BİRİKTİR", "TUT / İZLE", "DİKKAT / AZALT"}
    assert 0.0 <= fc["kelly_pct"] <= 20.0

    pdf_bytes = generate_committee_pdf_bytes(
        rep,
        market_data={"current_price": 332.75, "market_cap_str": "459.2 Milyar TL", "pe_ratio": 5.4, "pb_ratio": 1.1},
        forecaster_signal=fc,
    )
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes
    assert b"/Count 4" in pdf_bytes
    assert len(pdf_bytes) > 2500

    html_doc = generate_committee_html_bulletin(rep, market_data={"current_price": 332.75}, forecaster_signal=fc)
    assert html_doc.count('<section class="page">') == 4
    assert "Türk Hava Yolları" in html_doc
