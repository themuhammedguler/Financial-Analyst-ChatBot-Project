r"""Kapalı Döngü DPO Flywheel Aktarıcısı (`scripts/training/export_live_dpo_flywheel.py`).

`user_data/bist_telemetry.db` içindeki gerçek kullanıcı geri bildirimlerinden (👎 + ideal yanıt)
temiz, doğrulanmış ve `0-ungrounded` DPO çiftleri üretip `data/mg_llm_v3/dpo_flywheel_live.jsonl`
dosyasına aktarır. Colab defteri bu dosya mevcutsa Cerrahi DPO setine otomatik ekler.

Kullanım:
    python scripts/training/export_live_dpo_flywheel.py
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.training.build_mg_llm_v2_dataset import _find_ungrounded_decimals

DEFAULT_DB = ROOT_DIR / "user_data" / "bist_telemetry.db"
DEFAULT_OUT = ROOT_DIR / "data" / "mg_llm_v3" / "dpo_flywheel_live.jsonl"


def export_live_dpo_pairs(db_path: Path = DEFAULT_DB, out_path: Path = DEFAULT_OUT) -> Dict[str, Any]:
    """SQLite DPO havuzundan doğrulanmış (chosen/rejected) çiftlerini JSONL olarak dışa aktarır."""
    if not db_path.exists():
        return {"exported": 0, "skipped_ungrounded": 0, "reason": "db_not_found"}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "dpo_feedback_pairs" not in tables:
            return {"exported": 0, "skipped_ungrounded": 0, "reason": "table_not_found"}

        rows = conn.execute(
            "SELECT prompt, chosen, rejected, ticker FROM dpo_feedback_pairs "
            "WHERE TRIM(COALESCE(prompt, '')) != '' "
            "AND TRIM(COALESCE(chosen, '')) != '' "
            "AND TRIM(COALESCE(rejected, '')) != ''"
        ).fetchall()
    finally:
        conn.close()

    exported: List[Dict[str, Any]] = []
    skipped_ungrounded = 0
    for row in rows:
        prompt = str(row["prompt"]).strip()
        chosen = str(row["chosen"]).strip()
        rejected = str(row["rejected"]).strip()
        ticker = str(row["ticker"] or "LIVE").strip().upper()
        if chosen == rejected or len(chosen) < 40:
            continue
        if _find_ungrounded_decimals({"input": prompt, "instruction": "", "output": chosen}):
            skipped_ungrounded += 1
            continue
        exported.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "category": "live_dpo_flywheel",
            "ticker": ticker,
        })

    if exported:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in exported) + "\n",
            encoding="utf-8",
        )
    return {
        "exported": len(exported),
        "skipped_ungrounded": skipped_ungrounded,
        "output_path": str(out_path) if exported else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Canlı DPO Flywheel SQLite -> JSONL Aktarıcısı")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = export_live_dpo_pairs(db_path=args.db, out_path=args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
