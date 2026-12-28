"""Ziyaretçi Analitiği (Mobil/Masaüstü/Konum/Kaynak), Anahtar Koruması ve Sınırsız Hızlı Karar Testleri."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.services.api.server import app
from src.services.observability.visitor_analytics import (
    get_analytics_summary,
    normalize_referrer,
    parse_user_agent,
    record_visit,
)

client = TestClient(app)


def test_parse_user_agent_and_referrer():
    """Mobil, Tablet ve Masaüstü User-Agent ayrımı ile trafik kaynağı normalizasyonu doğru çalışmalıdır."""
    ios = parse_user_agent("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Safari/604.1")
    assert ios["device_type"] == "Mobil"
    assert ios["os_name"] == "iOS"
    assert ios["browser_name"] == "Safari"

    android = parse_user_agent("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/125.0.0.0 Mobile Safari/537.36")
    assert android["device_type"] == "Mobil"
    assert android["os_name"] == "Android"
    assert android["browser_name"] == "Chrome"

    desktop = parse_user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36")
    assert desktop["device_type"] == "Masaüstü"
    assert desktop["os_name"] == "Windows"

    assert normalize_referrer("https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project") == "GitHub"
    assert normalize_referrer("https://www.linkedin.com/feed/") == "LinkedIn"
    assert normalize_referrer("") == "Doğrudan"
    assert normalize_referrer("https://github.com", utm_source="twitter_bio") == "twitter_bio"


def test_record_visit_and_summary_in_isolated_db(tmp_path):
    """Ziyaret kayıtları tekil ziyaretçi, cihaz ve ülke dağılımını doğru özetlemelidir."""
    db = tmp_path / "analytics_test.db"
    record_visit(
        client_ip="198.51.100.10",
        user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) Safari/604.1",
        route="chat",
        referrer="https://github.com/repo",
        headers={"x-appengine-country": "TR", "x-appengine-city": "istanbul"},
        allow_geo_lookup=False,
        db_path=db,
    )
    record_visit(
        client_ip="198.51.100.10",
        user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) Safari/604.1",
        route="market",
        referrer="https://github.com/repo",
        headers={"x-appengine-country": "TR", "x-appengine-city": "istanbul"},
        allow_geo_lookup=False,
        db_path=db,
    )
    record_visit(
        client_ip="198.51.100.22",
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0.0.0",
        route="quick",
        referrer="",
        headers={"cf-ipcountry": "DE"},
        allow_geo_lookup=False,
        db_path=db,
    )

    summary = get_analytics_summary(days=30, db_path=db)
    assert summary["total_visits"] == 3
    assert summary["unique_visitors"] == 2
    assert summary["by_device"]["Mobil"] == 2
    assert summary["by_device"]["Masaüstü"] == 1
    assert summary["by_country"]["TR"] == 2
    assert summary["by_country"]["DE"] == 1
    assert summary["by_referrer"]["GitHub"] == 2


def test_analytics_api_endpoints_and_admin_key_guard(monkeypatch):
    """POST /api/v1/analytics/visit ve anahtar korumalı GET /api/v1/analytics/summary doğru çalışmalıdır."""
    r_post = client.post(
        "/api/v1/analytics/visit",
        json={"route": "quick", "referrer": "https://github.com/test", "utm_source": ""},
        headers={"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0) Safari/604.1", "X-Appengine-Country": "TR"},
    )
    assert r_post.status_code == 200
    assert r_post.json()["status"] == "ok"

    monkeypatch.setenv("ADMIN_ANALYTICS_KEY", "secret-analytics-key-2026")
    r_unauth = client.get("/api/v1/analytics/summary")
    assert r_unauth.status_code == 401

    r_ok = client.get("/api/v1/analytics/summary", headers={"X-API-Key": "secret-analytics-key-2026"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["total_visits"] >= 1
    assert body["auth_configured"] is True


def test_quick_decision_returns_unlimited_strong_and_risky_lists():
    """GET /api/v1/quick-decision hem geriye dönük 5'li listeleri hem sınırsız strong/risky listelerini dönmelidir."""
    r = client.get("/api/v1/quick-decision")
    assert r.status_code == 200
    d = r.json()
    assert len(d["top_stocks"]) == 5
    assert len(d["strong_stocks"]) >= 5
    assert len(d["risky_stocks"]) >= 5
    assert len(d["strong_funds"]) >= 5
