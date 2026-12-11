"""MG LLM LoRA Ağırlıklarını Modal Volume'a Yükleme & Canlı Smoke Test Betiği (Plan 07).

Kullanım:
    python scripts/upload_lora_to_modal.py --lora-dir C:/path/to/bist_finans_lora_weights --dry-run
    python scripts/upload_lora_to_modal.py --lora-dir C:/path/to/bist_finans_lora_weights --deploy
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED_LORA_FILES = ("adapter_config.json",)
WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def validate_lora_directory(lora_dir: Path) -> tuple[bool, str]:
    """LoRA klasörünün vLLM yüklemesine uygun olduğunu doğrular."""
    if not lora_dir.exists() or not lora_dir.is_dir():
        return False, f"LoRA klasörü bulunamadı: {lora_dir}"
    for req in REQUIRED_LORA_FILES:
        if not (lora_dir / req).exists():
            return False, f"Zorunlu dosya eksik: {req}"
    if not any((lora_dir / w).exists() for w in WEIGHT_FILES):
        return False, f"Ağırlık dosyası eksik ({' veya '.join(WEIGHT_FILES)})"
    return True, "LoRA adaptör dizini doğrulandı"


def build_upload_commands(lora_dir: Path, volume_name: str = "mg-llm-weights", remote_subpath: str = "/lora") -> list[list[str]]:
    modal_cmd = [sys.executable, "-m", "modal"]
    return [
        [*modal_cmd, "volume", "create", volume_name],
        [*modal_cmd, "volume", "put", volume_name, str(lora_dir), remote_subpath, "--force"],
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="MG LLM LoRA -> Modal Volume Yükleyici")
    parser.add_argument("--lora-dir", type=Path, required=True, help="Google Drive'dan indirilen bist_finans_lora_weights klasörü")
    parser.add_argument("--volume", default="mg-llm-weights", help="Modal Volume adı")
    parser.add_argument("--remote-path", default="/lora", help="Volume içi hedef yol (v2 için /lora_v2)")
    parser.add_argument("--deploy", action="store_true", help="Yükleme sonrası deploy/modal_vllm_server.py dağıtımını başlat")
    parser.add_argument("--dry-run", action="store_true", help="Komutları çalıştırmadan önizle")
    args = parser.parse_args()

    ok, msg = validate_lora_directory(args.lora_dir)
    if not ok:
        print(f"❌ {msg}")
        return 1
    print(f"✅ {msg}: {args.lora_dir}")

    cmds = build_upload_commands(args.lora_dir, args.volume, args.remote_path)
    if args.deploy:
        cmds.append([sys.executable, "-m", "modal", "deploy", "deploy/modal_vllm_server.py"])

    if args.dry_run:
        print("\n🔎 Dry-Run Komut Planı:")
        for c in cmds:
            print("  $", " ".join(c))
        return 0

    try:
        __import__("modal")
    except ImportError:
        print("❌ 'modal' paketi kurulu değil. Önce çalıştırın: .\\venv\\Scripts\\python.exe -m pip install modal")
        return 2

    for idx, cmd in enumerate(cmds):
        print(f"🚀 Çalıştırılıyor: {' '.join(cmd)}")
        res = subprocess.run(cmd, check=False)
        # volume create zaten varsa non-zero dönebilir -> sadece ilk komutta tolere et
        if res.returncode != 0 and idx > 0:
            print(f"❌ Komut başarısız oldu (kod {res.returncode})")
            return res.returncode

    print("\n🎉 Modal yükleme tamamlandı! Streamlit Secrets içine `MG_LLM_MODAL_URL` adresini eklemeniz yeterli.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
