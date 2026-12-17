"""Gerçek Zamanlı Canlı KAP Bildirim Motoru Test Paketi (`src/kap_feed.py`)."""

from __future__ import annotations

from src.data_providers.kap_feed import (
    classify_kap_disclosure,
    fetch_live_kap_disclosures,
    get_recent_kap_disclosures,
    parse_kap_api_item,
)
from src.core.network import KAP_API_BREAKER


def test_classify_kap_disclosure_categories_and_sentiments():
    cat1, sent1, sc1 = classify_kap_disclosure(
        "Yeni İş İlişkisi",
        "75 Milyon USD tutarında savunma ihracat sözleşmesi imzalanmıştır.",
        "ODA",
    )
    assert cat1 == "Yeni İş İlişkisi"
    assert sent1 == "Pozitif" and sc1 > 0

    cat2, sent2, sc2 = classify_kap_disclosure(
        "Özel Durum Açıklaması",
        "Rekabet Kurumu tarafından idari para cezası tebliğ edilmiştir.",
        "ODA",
    )
    assert sent2 == "Riskli" and sc2 < 0

    cat3, sent3, _ = classify_kap_disclosure("SPK Bülteni", "Yatırım fonu izahname değişikliği", "DUY", member_type="YF")
    assert cat3 == "SPK / Fon Bildirimi"
    assert sent3 == "Nötr"


def test_parse_kap_api_item_builds_direct_disclosure_url():
    sample = {
        "disclosureBasic": {
            "title": "Özel Durum Açıklaması (Yeni İş İlişkisi)",
            "companyTitle": "PEGASUS HAVA TAŞIMACILIĞI A.Ş.",
            "stockCode": "PGSUS",
            "disclosureClass": "ODA",
            "publishDate": "10.12.2026 20:07:45",
            "disclosureIndex": 1710181,
            "summary": "Yeni uçak alım sözleşmesi imzalanmıştır.",
        }
    }
    parsed = parse_kap_api_item(sample, member_type="IGS", source="kap_live")
    assert parsed is not None
    assert parsed["ticker"] == "PGSUS"
    assert parsed["time_str"] == "10.12.2026 20:07:45"
    assert parsed["kap_url"] == "https://www.kap.org.tr/tr/Bildirim/1710181"
    assert parsed["sentiment"] == "Pozitif"


def test_live_kap_sqlite_cache_scope_filtering_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data_providers.kap_feed.KAP_CACHE_DB", tmp_path / "kap_test.db")
    KAP_API_BREAKER.reset()

    fake_live_items = [
        parse_kap_api_item(
            {
                "disclosureBasic": {
                    "title": "Kâr Payı Dağıtım Teklifi",
                    "companyTitle": "TÜRK HAVA YOLLARI A.O.",
                    "stockCode": "THYAO",
                    "disclosureClass": "ODA",
                    "publishDate": "10.12.2026 19:30:00",
                    "disclosureIndex": 1710201,
                    "summary": "Nakit temettü dağıtımı kararı alınmıştır.",
                }
            }
        ),
        parse_kap_api_item(
            {
                "disclosureBasic": {
                    "title": "Esas Sözleşme Tadili",
                    "companyTitle": "ÖRNEK BIST DIŞI A.Ş.",
                    "stockCode": "XYZ99",
                    "disclosureClass": "ODA",
                    "publishDate": "10.12.2026 19:25:00",
                    "disclosureIndex": 1710202,
                    "summary": "Esas sözleşme değişikliği.",
                }
            }
        ),
    ]

    monkeypatch.setattr("src.data_providers.kap_feed._fetch_kap_raw_from_api", lambda days_back=7, member_type="IGS": fake_live_items)

    # 1. BIST 100 kapsamı sadece THYAO'yu döndürmeli (XYZ99 elenmeli)
    bist100_res = get_recent_kap_disclosures(scope="BIST 100", days_back=7, allow_live=True)
    assert len(bist100_res) == 1
    assert bist100_res[0]["ticker"] == "THYAO"
    assert bist100_res[0]["kap_url"] == "https://www.kap.org.tr/tr/Bildirim/1710201"

    # 2. Tüm BIST kapsamı ikisini de döndürmeli (SQLite cache'ten hızlı okunur)
    all_res = get_recent_kap_disclosures(scope="Tüm BIST (500+)", days_back=7, allow_live=True)
    assert len(all_res) == 2

    # 3. Ağ tamamen hata verse bile SQLite cache'teki canlı veriden servis devam etmeli
    KAP_API_BREAKER.reset()
    monkeypatch.setattr("src.data_providers.kap_feed._fetch_kap_raw_from_api", lambda **kwargs: (_ for _ in ()).throw(ConnectionError("offline")))
    stale_items, src = fetch_live_kap_disclosures(days_back=7, member_type="IGS", force_refresh=True)
    assert len(stale_items) == 2
    assert src == "kap_sqlite_cache"


def test_kap_offline_archive_fallback_still_works():
    res = get_recent_kap_disclosures(ticker_filter="THYAO", allow_live=False)
    assert len(res) >= 1
    assert res[0]["ticker"] == "THYAO"
    assert res[0]["source"] == "fallback_archive"
