"""ControlCenter Derin Sağlık & Bileşen Tanılama CLI Aracı.

Kullanım:
    python scripts/controlcenter_health_probe.py --output reports/health_snapshot.json
    python scripts/controlcenter_health_probe.py --live-checks --output reports/health_snapshot.json

Üretilen `reports/health_snapshot.json` dosyası, `themuhammedguler/ControlCenter`
içindeki `github_json_artifact` probe'u ile doğrudan okunur (`created_at`, `version`,
`data_cutoff_date`, `dependencies`, `metrics`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.services.observability.health_contract import HEALTH_SNAPSHOT_PATH, build_health_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Financial Analyst ChatBot — ControlCenter derin sağlık tanılama CLI"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(HEALTH_SNAPSHOT_PATH),
        help="Sağlık anlık görüntüsünün yazılacağı JSON dosya yolu",
    )
    parser.add_argument(
        "--live-checks",
        action="store_true",
        help="Yahoo Finance, KAP ve Streamlit Cloud hafif canlı erişim testlerini de çalıştır (Modal GPU uyandırmaz)",
    )
    parser.add_argument(
        "--strict-degraded",
        action="store_true",
        help="Genel durum 'degraded' ise çıkış kodunu 1 yap (varsayılan: yalnızca 'error' için 1)",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="JSON dosyasına yazmadan yalnızca standart çıktıya özet bas",
    )
    args = parser.parse_args()

    payload = build_health_payload(include_live_checks=args.live_checks)

    if not args.no_write and args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summary = payload["summary"]
    print(
        f"[ControlCenter Probe] status={payload['status'].upper()} | "
        f"version={payload['version']} | "
        f"health={summary['healthy']}/{summary['total']} ({summary['health_score_pct']}%)"
    )
    for comp in payload["components"]:
        crit_tag = "[CRITICAL]" if comp.get("critical") else "[OPTIONAL]"
        print(
            f"  - {comp['id']:<24} {comp['status'].upper():<9} {crit_tag:<10} {comp['detail']}"
        )

    status = payload["status"]
    if status == "error":
        return 1
    if args.strict_degraded and status != "ok":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
