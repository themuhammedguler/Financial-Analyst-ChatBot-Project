"""ControlCenter HMAC-SHA256 İmzalı GitHub Actions Push Webhook Gönderici.

`themuhammedguler/ControlCenter` (`POST /api/v1/webhooks/github-action`) sözleşmesiyle
%100 uyumludur:
- Header: `X-ControlCenter-Signature: sha256=<HMAC_HEX>`
- Dead-Man's Switch heartbeat sıfırlama (`heartbeat_id`)
- Anlık `github_workflow` probe durumu güncelleme ve sayısal `metrics` iletimi.

Ortam değişkenleri (`CONTROLCENTER_WEBHOOK_URL` ve `CONTROLCENTER_WEBHOOK_SECRET`)
tanımlı değilse hata üretmeden temiz şekilde atlanır (CI güvenli).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import requests


def sign_payload(raw_body: bytes, secret: str) -> str:
    """ControlCenter `verify_hmac_signature` ile birebir uyumlu HMAC-SHA256 imzası üretir."""
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def extract_numeric_metrics(metrics_file: Optional[str]) -> Dict[str, float]:
    """JSON anlık görüntü dosyasından yalnızca sayısal (Zero-PII) metrikleri çıkarır."""
    if not metrics_file:
        return {}
    path = Path(metrics_file)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    raw_metrics = data.get("metrics") if isinstance(data, dict) else None
    source = raw_metrics if isinstance(raw_metrics, dict) else (data if isinstance(data, dict) else {})
    out: Dict[str, float] = {}
    for k, v in source.items():
        if isinstance(v, bool):
            out[str(k)] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            out[str(k)] = round(float(v), 4)
    return out


def build_webhook_payload(
    *,
    project_id: str,
    workflow: str,
    conclusion: str,
    heartbeat_id: Optional[str] = None,
    metrics: Optional[Dict[str, float]] = None,
    duration_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    repo = os.environ.get("GITHUB_REPOSITORY", "themuhammedguler/Financial-Analyst-ChatBot-Project")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    branch = os.environ.get("GITHUB_REF_NAME", "main")
    html_url = f"https://github.com/{repo}/actions/runs/{run_id}" if run_id else None

    payload: Dict[str, Any] = {
        "project_id": project_id,
        "workflow": workflow,
        "run_id": run_id or None,
        "branch": branch,
        "conclusion": (conclusion or "unknown").strip().lower(),
        "heartbeat_id": heartbeat_id or None,
        "html_url": html_url,
        "metrics": metrics or {},
    }
    if duration_seconds is not None:
        payload["duration_seconds"] = round(float(duration_seconds), 2)
    return payload


def send_controlcenter_webhook(
    *,
    url: str,
    secret: str,
    payload: Dict[str, Any],
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = sign_payload(raw, secret)
    resp = requests.post(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "X-ControlCenter-Signature": sig,
            "User-Agent": "FinancialAnalyst-ControlCenterWebhook/1.0",
        },
        timeout=timeout_seconds,
    )
    return {
        "status_code": resp.status_code,
        "ok": 200 <= resp.status_code < 300,
        "body": resp.text[:400],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ControlCenter HMAC-SHA256 imzalı GitHub Actions push webhook gönderici"
    )
    parser.add_argument("--project-id", default="financial-analyst-chatbot")
    parser.add_argument("--workflow", required=True, help="Örn: scheduled_data_refresh.yml")
    parser.add_argument("--conclusion", default=os.environ.get("JOB_STATUS", "success"))
    parser.add_argument("--heartbeat-id", default="", help="ControlCenter projects.yaml heartbeat ID")
    parser.add_argument("--metrics-file", default="", help="Sayısal metrik okunacak JSON dosyası")
    args = parser.parse_args()

    url = os.environ.get("CONTROLCENTER_WEBHOOK_URL", "").strip()
    secret = os.environ.get("CONTROLCENTER_WEBHOOK_SECRET", "").strip()
    if not url or not secret:
        print("[ControlCenter Webhook] CONTROLCENTER_WEBHOOK_URL / SECRET tanımlı değil; atlanıyor.")
        return 0

    metrics = extract_numeric_metrics(args.metrics_file or None)
    payload = build_webhook_payload(
        project_id=args.project_id,
        workflow=args.workflow,
        conclusion=args.conclusion,
        heartbeat_id=args.heartbeat_id.strip() or None,
        metrics=metrics,
    )
    try:
        res = send_controlcenter_webhook(url=url, secret=secret, payload=payload)
        print(f"[ControlCenter Webhook] HTTP {res['status_code']} | ok={res['ok']} | {res['body']}")
    except Exception as exc:
        print(f"[ControlCenter Webhook] Bildirim gönderilemedi (non-blocking): {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
