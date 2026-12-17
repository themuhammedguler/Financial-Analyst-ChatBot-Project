"""24 Saatlik Hisse-Bazlı Niteliksel Önbellek (Zero-Wakeup FinOps Cache) Testleri."""

from __future__ import annotations

from pathlib import Path
import time

from src.ai.rag.qualitative_cache import (
    clear_qualitative_cache,
    get_cached_qualitative_intro,
    get_qualitative_cache_stats,
    set_cached_qualitative_intro,
)


def test_qualitative_cache_roundtrip_period_invalidation_and_clear(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    db = tmp_path / "qual_cache.db"

    intro = (
        "Aselsan Elektronik Sanayi ve Ticaret A.Ş., savunma elektroniği ve yüksek katma değerli "
        "ihracat sözleşmeleriyle güçlü rekabet avantajını korumaktadır."
    )
    assert get_cached_qualitative_intro("ASELS", period_key="2026-9A", db_path=db) is None

    ok = set_cached_qualitative_intro(
        ticker="ASELS",
        intro_text=intro,
        think_text="1. Savunma elektroniği lideri incelendi.",
        period_key="2026-9A",
        provider="mg_llm",
        model="mg-llm-bist-analyst",
        ttl_seconds=3600,
        db_path=db,
    )
    assert ok is True

    # Aynı hisse + aynı KAP dönemi -> HIT (farklı soru cümlesi olsa bile!)
    hit = get_cached_qualitative_intro("asels.is", period_key="2026-9A", db_path=db)
    assert hit is not None
    assert hit["intro_text"] == intro
    assert hit["backend"] == "sqlite"

    # Yeni KAP dönemi (2026-12A) geldiğinde otomatik MISS (asla bayat dönem dönmez!)
    assert get_cached_qualitative_intro("ASELS", period_key="2026-12A", db_path=db) is None

    stats = get_qualitative_cache_stats(db_path=db)
    assert stats["active_entries"] == 1

    deleted = clear_qualitative_cache(db_path=db)
    assert deleted == 1
    assert get_qualitative_cache_stats(db_path=db)["active_entries"] == 0


def test_qualitative_cache_rejects_short_text_and_respects_expiry(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    db = tmp_path / "qual_exp.db"

    assert set_cached_qualitative_intro("THYAO", "Çok kısa", period_key="2026-9A", db_path=db) is False

    # Süresi dolmuş kayıt döndürülmemelidir
    valid_text = "Türk Hava Yolları küresel hub ağı ve geniş kargo filosuyla uluslararası yolcu pazarında liderdir."
    assert set_cached_qualitative_intro("THYAO", valid_text, period_key="2026-9A", ttl_seconds=60, db_path=db) is True

    # Zamanı 2 saat ileri sar
    real_time = time.time()
    monkeypatch.setattr("src.ai.rag.qualitative_cache.time.time", lambda: real_time + 7200)
    assert get_cached_qualitative_intro("THYAO", period_key="2026-9A", db_path=db) is None
