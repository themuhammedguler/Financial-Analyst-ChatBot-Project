"""Deterministik KAP XBRL Finansal Tablo Çıkarıcı & Rasyo Motoru (Plan 01).

Bu modül, `data/kap_fulltext_fts.db` içinde indekslenmiş 97 BIST 100 şirketinin
resmi KAP Finansal Rapor PDF sayfalarından (2024-12A, 2025-12A, 2026-9A) sıfır
LLM halüsinasyonu ile deterministik olarak temel bilanço, gelir tablosu ve nakit
akış kalemlerini çıkarır.

Özellikler:
- Sunum para birimi normalizasyonu (`1.000 TL`, `1.000.000 TL`, `TL`, `Bin TL`, `Milyon TL`)
  -> Tüm parasal değerler standart **Milyon TL** cinsine çevrilir.
- Standart & Sektör Ayrımı: `TMS29` (Sanayi/Hizmet Enflasyon Muhasebesi), `BDDK`
  (Bankacılık — 6 sütunlu TP/YP/Toplam bilanço), `SEDDK` (Sigorta), `USD/EUR Fonksiyonel`.
- 9 Aylık (9A) Akım Kalemleri Yıllıklandırma / TTM: `TTM = 2026-9A + 2025-12A - 2025-9A`
  (veya 2025-9A yoksa `9A * (12/9)`) ile doğru ROE ve Aktif Devir Hızı hesabı.
- Matematiksel Çapraz Sağlama (`Aktif ≈ Kısa + Uzun Yükümlülük + Özkaynak`) ve
  satır bazlı güven skoru (`extraction_confidence`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.config import DATA_DIR, ROOT_DIR
from src.data_providers.kap_downloader import BIST_100_COMPANIES

logger = logging.getLogger(__name__)

FTS_DB_PATH = DATA_DIR / "kap_fulltext_fts.db"
MASTER_FINANCIALS_PATH = DATA_DIR / "kap_financials_master.json"

# Fonksiyonel para birimi ağırlıklı USD/EUR olan büyük BIST şirketleri
FX_FUNCTIONAL_TICKERS = {
    "THYAO", "PGSUS", "TAVHL", "CLEBI", "SISE", "EREGL", "ISDMR", "KRDMD",
    "FROTO", "TOASO", "ARCLK", "VESTL", "VESBE", "TUPRS", "PETKM", "ASELS",
    "ENKAI", "GESAN", "ASTOR", "KONTR", "KCAER", "BRSAN", "SASA",
}

BANK_TICKERS = {
    "AKBNK", "GARAN", "ISCTR", "YKBNK", "VAKBN", "HALKB", "TSKB", "ALBRK", "SKBNK",
}

INSURANCE_TICKERS = {
    "TURSG", "ANSGR", "AGESA", "ANHYT", "AKGRT",
}

from src.core.utils import normalize_tr as _norm_tr

_MASTER_CACHE_LOCK = threading.RLock()
_MASTER_CACHE: Optional[Dict[str, Any]] = None
_MASTER_CACHE_MTIME: float = -1.0


def parse_turkish_number(token: str) -> Optional[float]:
    """Türkçe finansal sayı dizgesini (`151.486.106`, `(4.210)`, `-870.644`, `1.234,56`) float'a çevirir."""
    if not token:
        return None
    s = token.strip().replace("\u00a0", "").replace(" ", "")
    if not s or s in {"-", "--", "—", "–", ".", ","}:
        return None

    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    elif s.startswith("-"):
        neg = True
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()

    if not s:
        return None

    # Hem nokta hem virgül varsa -> nokta binlik, virgül ondalık (1.234.567,89)
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        # 1.234.567 veya 12.345 -> binlik ayırıcı (her parça 3 haneli)
        if len(parts) >= 2 and all(len(p) == 3 and p.isdigit() for p in parts[1:]) and parts[0].isdigit():
            s = "".join(parts)
        # 4.2 gibi dipnot numarası değilse float olarak bırak
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            s = f"{parts[0]}.{parts[1]}"
        elif len(parts) >= 2 and all(len(p) == 3 and p.isdigit() for p in parts[1:]):
            s = "".join(parts)

    try:
        val = float(s)
        return -val if neg else val
    except ValueError:
        return None


def detect_unit_to_million_tl(page_text: str, metadata_unit: str = "") -> Optional[float]:
    """
    Sayfa metninden veya DB metadata'sından parasal büyüklüğü **Milyon TL**'ye
    dönüştürecek çarpanı çıkarır:
    - `1.000.000 TL` / `Milyon TL` -> `1.0`
    - `1.000 TL` / `Bin TL`        -> `0.001`
    - `TL` (tam TL)                -> `1e-6`
    """
    head = _norm_tr((page_text or "")[:1400])
    # 1. Doğrudan KAP XBRL 'Sunum Para Birimi ...' satırı (en güvenilir)
    m = re.search(r"sunum para birimi\s*[:\-]?\s*([0-9.,\s]*(?:milyon|bin)?\s*(?:tl|türk lirası|usd|abd doları|eur))", head)
    if m:
        raw = m.group(1).strip()
        if "1.000.000" in raw or "milyon" in raw:
            return 1.0
        if "1.000" in raw or "bin" in raw:
            return 0.001
        if "tl" in raw or "türk lirası" in raw:
            return 1e-6

    # 2. Dipnot / tablo üst başlığı ('Tutarlar aksi belirtilmedikçe Bin TL / Milyon TL...')
    if re.search(r"(milyon\s+türk\s+lirası|milyon\s+tl|\(milyon\s*tl\)|1\.000\.000\s*tl)", head):
        return 1.0
    if re.search(r"(bin\s+türk\s+lirası|bin\s+tl|\(bin\s*tl\)|1\.000\s*tl)", head):
        return 0.001
    if re.search(r"(tutarlar\s+türk\s+lirası|para\s+birimi\s*[:\-]?\s*tl\b)", head):
        return 1e-6

    # 3. DB metadata fallback
    mu = _norm_tr(metadata_unit)
    if "milyon" in mu:
        return 1.0
    if "bin" in mu:
        return 0.001
    if mu == "tl":
        return 1e-6
    return None


# Bir satırdaki parasal sayı adaylarını yakalayan regex
_NUM_TOKEN_RE = re.compile(
    r"(?<!\w)(?:\(\s*\d{1,3}(?:\.\d{3})*(?:,\d+)?\s*\)|[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d+(?:,\d+)?)(?!\w)"
)


def _extract_numeric_columns_from_line(
    line: str,
    label_end_pos: int,
    expect_bank_6col: bool = False,
) -> List[float]:
    """
    Etiket bittikten sonra satırdaki parasal sütunları çıkarır.
    Dipnot referans numaralarını (`3`, `14`, `20`, `5.2.13`, `4.2`, `V-II-h`, `(I-f)`)
    gerçek 3'lü binlik ayırıcılı parasal değerlerden (`618.870.910`) güvenle ayırır.
    """
    tail = line[label_end_pos:].strip()
    if not tail:
        return []

    # 0. Etiket devamı parantezleri (`(Zararı)`, `(I+II)`, `(A-B)`, `(C+F+I)`, `(Net)`) temizle
    tail = re.sub(
        r"^\s*\((?:zararı|zarar|gider|gelir|kayıp|net|brüt|[a-z0-9+\-\/\s]{1,12})\)\s*",
        " ",
        tail,
        flags=re.IGNORECASE,
    )
    # 0. Katılım bankaları ve BDDK bölüm dipnotlarını temizle: (Beşinci Bölüm-IV)(12), (Beşinci Bölüm-IV)(1)
    tail = re.sub(
        r"^\s*\([^)]*bölüm[^)]*\)\s*(?:\(\d{1,3}\))?\s*",
        " ",
        tail,
        flags=re.IGNORECASE,
    )
    # 1. Parantezli veya Roma rakamlı banka dipnot kodlarını temizle: (I-f), (IV-a), V-II-h, IV-b-4
    tail = re.sub(
        r"^\s*(?:\([IVX0-9a-z,\-\s]+\)|[IVX]+-[IVX]+-[a-z0-9]+|[IVX]+-[a-z0-9]+)\s+",
        " ",
        tail,
        flags=re.IGNORECASE,
    )
    # 2. Noktalı dipnot kodları (`5.2.13`, `5.4.11`, `4.2`, `15.2`) — her parçası 1-2 haneli!
    #    DİKKAT: `618.870.910` (3 haneli binlik gruplar) ASLA temizlenmez!
    tail = re.sub(
        r"^\s*(?:\d{1,2}\.\d{1,2}\.\d{1,2}|\d{1,2}\.\d{1,2})(?=\s)",
        " ",
        tail,
    )

    raw_tokens = _NUM_TOKEN_RE.findall(tail)
    if not raw_tokens:
        return []

    parsed: List[Tuple[str, float]] = []
    for tok in raw_tokens:
        val = parse_turkish_number(tok)
        if val is not None:
            parsed.append((tok.strip(), val))

    if not parsed:
        return []

    # Eğer ilk token küçük bir tam sayı dipnot numarasıysa (1..99, binlik noktasız)
    # ve arkasında 2, 4 veya 6 sütun sayı varsa ilk token dipnot referansıdır -> at!
    if len(parsed) in {3, 5, 7}:
        first_tok, first_val = parsed[0]
        if (
            "." not in first_tok
            and "," not in first_tok
            and "(" not in first_tok
            and 0 < first_val <= 99
            and any(abs(v) >= 100 for _, v in parsed[1:])
        ):
            parsed = parsed[1:]
    elif len(parsed) >= 4 and expect_bank_6col:
        first_tok, first_val = parsed[0]
        if "." not in first_tok and 0 < first_val <= 99 and len(parsed) == 7:
            parsed = parsed[1:]

    return [v for _, v in parsed]


def _pick_current_and_previous(
    nums: List[float],
    is_bank_balance_sheet: bool = False,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Sütun listesinden `(cari_dönem, önceki_dönem)` çiftini seçer:
    - Banka bilançosu (6 sütun: TP_c, YP_c, Toplam_c, TP_p, YP_p, Toplam_p) -> `(nums[2], nums[5])`
    - Standart bilanço / nakit akış (2 sütun: Cari, Önceki) -> `(nums[0], nums[1])`
    - 9A gelir tablosu (4 sütun: 9A_c, 9A_p, 3A_c, 3A_p) -> `(nums[0], nums[1])`
    """
    if not nums:
        return None, None
    if is_bank_balance_sheet and len(nums) >= 6:
        return nums[2], nums[5]
    if is_bank_balance_sheet and len(nums) == 3:
        # Sadece cari 3 sütun (TP, YP, Toplam)
        return nums[2], None
    if len(nums) >= 2:
        return nums[0], nums[1]
    return nums[0], None


# ==============================================================================
# KAP XBRL KALEM EŞLEŞTİRME KURALLARI (Öncelik Sırasıyla)
# ==============================================================================
# Her kural: (field_name, allowed_stmt_types, list_of_regex_patterns, exclude_patterns)
# stmt_types: "bs" (Bilanço), "is" (Gelir Tablosu), "cf" (Nakit Akış)
_STANDARD_RULES: List[Tuple[str, Tuple[str, ...], List[str], List[str]]] = [
    (
        "total_assets",
        ("bs",),
        [
            r"^toplam\s+varlıklar\b",
            r"^varlıklar\s+toplamı\b",
            r"^aktif\s+toplamı\b",
            r"^toplam\s+aktifler\b",
            r"^toplam\s+yükümlülükler\s+ve\s+özsermaye\b",
            r"^toplam\s+kaynaklar\b",
            r"^total\s+assets\b",
        ],
        ["dönen", "duran", "vergi", "finansal"],
    ),
    (
        "current_assets",
        ("bs",),
        [
            r"^toplam\s+dönen\s+varlıklar\b",
            r"^dönen\s+varlıklar\s+toplamı\b",
        ],
        ["diğer", "satış amaçlı"],
    ),
    (
        "cash_and_equivalents",
        ("bs",),
        [
            r"^nakit\s+ve\s+nakit\s+benzerleri\b",
            r"^nakit\s+ve\s+bankalar\b",
        ],
        ["artış", "azalış", "etki", "başındaki", "sonundaki", "değişim", "mutabakat", "akış"],
    ),
    (
        "short_term_liabilities",
        ("bs",),
        [
            r"^toplam\s+kısa\s+vadeli\s+yükümlülükler\b",
            r"^kısa\s+vadeli\s+yükümlülükler\s+toplamı\b",
        ],
        ["diğer", "borçlanmalar"],
    ),
    (
        "long_term_liabilities",
        ("bs",),
        [
            r"^toplam\s+uzun\s+vadeli\s+yükümlülükler\b",
            r"^uzun\s+vadeli\s+yükümlülükler\s+toplamı\b",
        ],
        ["diğer", "borçlanmalar"],
    ),
    (
        "short_term_debt",
        ("bs",),
        [
            r"^kısa\s+vadeli\s+borçlanmalar\b",
            r"^finansal\s+borçlar\b",
        ],
        ["ilişkili", "diğer", "kısa vadeli kısımları"],
    ),
    (
        "current_portion_long_term_debt",
        ("bs",),
        [
            r"^uzun\s+vadeli\s+borçlanmaların\s+kısa\s+vadeli\s+kısımları\b",
        ],
        ["ilişkili"],
    ),
    (
        "long_term_debt",
        ("bs",),
        [
            r"^uzun\s+vadeli\s+borçlanmalar\b",
        ],
        ["kısa vadeli kısımları", "ilişkili", "diğer"],
    ),
    (
        "equity_parent",
        ("bs",),
        [
            r"^ana\s+ortaklığa\s+ait\s+özkaynaklar\b",
        ],
        ["değişim", "transfer"],
    ),
    (
        "equity_total",
        ("bs",),
        [
            r"^toplam\s+özkaynaklar\b",
            r"^özsermaye\s+toplamı\b",
            r"^özkaynaklar\s+toplamı\b",
            r"^total\s+shareholders['’]?\s+equity\b",
            r"^total\s+equity\b",
        ],
        ["yükümlülük", "kaynak", "değişim"],
    ),
    (
        "retained_earnings",
        ("bs",),
        [
            r"^geçmiş\s+yıllar\s+karları\s+veya\s+zararları\b",
            r"^geçmiş\s+yıllar\s+kârları\s+veya\s+zararları\b",
            r"^geçmiş\s+yıllar\s+kar/zararları\b",
        ],
        [],
    ),
    (
        "revenue",
        ("is",),
        [
            r"^(?:kar\s+veya\s+zarar\s+kısmı\s+)?hasılat\b",
            r"^satış\s+gelirleri\b",
            r"^(?:[a-z]-\s*)?hayat\s+teknik\s+gelir\b",
            r"^(?:[a-z]-\s*)?(?:hayat\s+dışı\s+)?teknik\s+gelir\b",
            r"^(?:1-\s*)?kazanılmış\s+primler\b",
            r"^(?:[a-z]-\s*)?(?:life\s+|non-life\s+)?technical\s+income\b",
            r"^(?:1-\s*)?earned\s+premiums\b",
            r"^revenue\b",
        ],
        ["maliyet", "ertelenmiş", "ilişkili", "faiz", "diğer"],
    ),
    (
        "gross_profit",
        ("is",),
        [
            r"^brüt\s+kar\s*\(zarar\)",
            r"^brüt\s+kâr\s*\(zarar\)",
            r"^ticari\s+faaliyetlerden\s+brüt\s+kar\b",
            r"^ticari\s+faaliyetlerden\s+brüt\s+kâr\b",
            r"^teknik\s+bölüm\s+dengesi\b",
        ],
        ["finans", "durdurulan"],
    ),
    (
        "operating_profit",
        ("is",),
        [
            r"^esas\s+faaliyet\s+karı\s*\(zararı\)",
            r"^esas\s+faaliyet\s+kârı\s*\(zararı\)",
            r"^faaliyet\s+karı\s*\(zararı\)",
            r"^faaliyet\s+kârı\s*\(zararı\)",
        ],
        ["öncesi", "finansman", "durdurulan", "vergi"],
    ),
    (
        "net_income_parent",
        ("is",),
        [
            r"^(?:dönem\s+k[aâ]rının\s+dağılımı\s+)?[-•]?\s*ana\s+ortaklık\s+payları\b",
        ],
        ["kapsamlı", "özkaynak"],
    ),
    (
        "net_income_total",
        ("is",),
        [
            r"^dönem\s+net\s+karı\s+veya\s+zararı\b",
            r"^dönem\s+net\s+kârı\s+veya\s+zararı\b",
            r"^dönem\s+karı\s*(?:\(zararı\)|\b)",
            r"^dönem\s+kârı\s*(?:\(zararı\)|\b)",
            r"^sürdürülen\s+faaliyetler\s+dönem\s+karı\b",
            r"^sürdürülen\s+faaliyetler\s+dönem\s+net\s+karı\b",
            r"^net\s+dönem\s+karı/zararı\b",
            r"^(?:[a-z]-\s*|1-\s*)?net\s+profit\s+(?:of|for)\s+the\s+period\b",
            r"^profit\s+for\s+the\s+period\b",
        ],
        ["vergi", "mutabakat", "düzeltme", "kapsamlı", "dağılım", "durdurulan", "öncesi", "peşin"],
    ),
    (
        "net_income_bs_fallback",
        ("bs",),
        [
            r"^(?:[a-z]-\s*|1-\s*)?net\s+profit\s+of\s+the\s+period\b",
            r"^net\s+dönem\s+karı\b",
            r"^net\s+dönem\s+kârı\b",
        ],
        ["vergi", "not subject"],
    ),
    (
        "depreciation_amortization",
        ("cf",),
        [
            r"^amortisman\s+ve\s+itfa\s+gideri\s+ile\s+ilgili\s+düzeltmeler\b",
            r"^amortisman\s+ve\s+itfa\s+giderleri\b",
        ],
        ["birikmiş"],
    ),
    (
        "operating_cash_flow",
        ("cf",),
        [
            r"^işletme\s+faaliyetlerinden\s+nakit\s+akışları\b",
            r"^işletme\s+faaliyetlerinden\s+kaynaklanan\s+nakit\s+akışları\b",
        ],
        ["öncesi"],
    ),
    (
        "capex",
        ("cf",),
        [
            r"^maddi\s+ve\s+maddi\s+olmayan\s+duran\s+varlıkların\s+alımından\s+kaynaklanan\s+nakit\s+çıkışları\b",
            r"^maddi\s+ve\s+maddi\s+olmayan\s+duran\s+varlıkların\s+alımı\b",
        ],
        ["satış"],
    ),
]

# BDDK Bankacılık özel kuralları
_BANK_RULES: List[Tuple[str, Tuple[str, ...], List[str], List[str]]] = [
    (
        "total_assets",
        ("bs",),
        [
            r"^varlıklar\s+toplamı\b",
            r"^toplam\s+varlıklar\b",
            r"^aktif\s+toplamı\b",
            r"^toplam\s+aktifler\b",
            r"^pasif\s+toplamı\b",
            r"^toplam\s+pasifler\b",
            r"^yükümlülükler\s+toplamı\b",
        ],
        ["dışı", "nazım"],
    ),
    (
        "equity_total",
        ("bs",),
        [
            r"^(?:[iıvx]+\.\s*)?özkaynaklar\b",
            r"^xv[iı]\.\s*\([iı]{2}-k\)",
        ],
        ["değişim", "karşılık", "transfer", "yöntem", "altında", "hariç", "dahil", "yükümlülük", "dışı"],
    ),
    (
        "loans",
        ("bs",),
        [
            r"^(?:[0-9.]+\s*)?krediler\b",
        ],
        ["banka", "alınan", "kullanılan", "gayri", "faiz", "artış", "azalış", "değer", "karşılık", "takipteki"],
    ),
    (
        "deposits",
        ("bs",),
        [
            r"^(?:[iıvx]+\.\s*)?mevduat\b",
        ],
        ["verilen", "faiz", "bankaların", "artış", "azalış", "vadeli", "dışında", "kabul"],
    ),
    (
        "revenue",
        ("is",),
        [
            r"^(?:gelir\s+ve\s+gider\s+kalemleri\s+)?(?:[iıvx]+\.\s*)?faiz\s+gelirleri\b",
            r"^(?:gelir\s+ve\s+gider\s+kalemleri\s+)?(?:[iıvx]+\.\s*)?k[aâ]r\s+payı\s+gelirleri\b",
            r"^[iı]\.\s*\([iı]v-a\)",
        ],
        ["diğer", "kiralama", "net", "düzeltme"],
    ),
    (
        "operating_profit",
        ("is",),
        [
            r"^(?:[iıvx]+\.\s*)?net\s+faiz\s+geliri\b",
            r"^(?:[iıvx]+\.\s*)?net\s+k[aâ]r\s+payı\s+geliri\b",
            r"^(?:[iıvx]+\.\s*)?brüt\s+faaliyet\s+karı\b",
            r"^(?:[iıvx]+\.\s*)?net\s+faaliyet\s+karı\b",
            r"^[iı]{3}\.\s+(?=\d)",
        ],
        [],
    ),
    (
        "net_income_total",
        ("is",),
        [
            r"^(?:[iıvx]+\.\s*)?dönem\s+net\s+karı\s+veya\s+zararı\b",
            r"^(?:[iıvx]+\.\s*)?dönem\s+net\s+kârı\s+veya\s+zararı\b",
            r"^sürdürülen\s+faaliyetler\s+dönem\s+net\s+karı\b",
        ],
        ["vergi", "durdurulan", "öncesi", "kapsamlı"],
    ),
    (
        "net_income_bs_fallback",
        ("bs",),
        [
            r"^16\.6\.2\b",
            r"^dönem\s+net\s+kar\s+veya\s+zararı\b",
            r"^dönem\s+net\s+kâr\s+veya\s+zararı\b",
        ],
        [],
    ),
]


def _classify_statement_page(page_text: str, page_no: int, current_stmt: str, is_bank: bool = False) -> str:
    """Sayfanın hangi ana finansal tabloya (`bs`, `is`, `cf`, `eq`, `notes`) ait olduğunu belirler."""
    low = _norm_tr(page_text)
    head = low[:1000]

    # İçindekiler sayfasını tablo olarak sınıflandırma
    if "içindekiler" in head or "..........." in head:
        return "cover"

    # Denetçi / inceleme raporu giriş sayfalarını tablo olarak sınıflandırma
    if page_no <= 6 and any(w in head for w in ["bağımsız denetim", "sınırlı denetim", "inceleme raporu", "denetçinin sorumluluğu"]):
        if "varlıklar toplamı" not in low and "toplam varlıklar" not in low and "hasılat" not in low:
            return "cover"

    # Dipnot başlangıcı: ana tablolar bittiğinde dipnot metinlerindeki sayıları yanlış çekmemek için kes
    if page_no > (20 if is_bank else 16):
        if (
            "hasılat" not in low
            and "nakit akış tablosu" not in head
            and "finansal durum tablosu" not in head
            and re.search(r"(finansal\s+tablolara\s+ilişkin\s+dipnotlar|açıklama\s+ve\s+dipnotlar|1\.\s*(?:grup|şirket|banka))", head)
        ):
            return "notes"

    # Özkaynak değişim tablosu (sadece gerçek tablo başlığı ise — denetim raporu veya içindekiler değil!)
    if ("özkaynaklar değişim tablosu" in head or "özkaynak değişim tablosu" in head) and "denetim" not in head and "inceleme" not in head and "içindekiler" not in head:
        if "varlıklar toplamı" not in low and "faiz gelirleri" not in low and "toplam varlıklar" not in low:
            return "eq"

    if "nakit akış tablosu" in head or "işletme faaliyetlerinden nakit akışları" in low or "dönem sonundaki nakit ve nakit benzerleri" in low:
        return "cf"
    if (
        "kâr veya zarar tablosu" in head
        or "kar veya zarar tablosu" in head
        or "gelir tablosu" in head
        or "statement of profit or loss" in head
        or "income statement" in head
        or "technical division" in head
        or ("hasılat" in low and ("brüt kar" in low or "brüt kâr" in low))
        or ("faiz gelirleri" in low and ("faiz giderleri" in low or "mevduata verilen faizler" in low))
        or ("kar payı gelirleri" in low and ("kar payı giderleri" in low or "katılma hesaplarına" in low))
        or ("hayat teknik gelir" in low or "hayat dışı teknik gelir" in low)
        or ("(ıv-a)" in low and "(ıv-b)" in low)
        or ("(iv-a)" in low and "(iv-b)" in low)
        or ("cari dönem 3 aylık" in head)
    ):
        return "is"
    if (
        "finansal durum tablosu" in head
        or "bilanço" in head
        or "balance sheet" in head
        or "statement of financial position" in head
        or "toplam dönen varlıklar" in low
        or "toplam kısa vadeli yükümlülükler" in low
        or "toplam varlıklar" in low
        or "varlıklar toplamı" in low
        or "aktif toplamı" in low
        or "total assets" in low
        or "ana ortaklığa ait özkaynaklar" in low
        or ("tp yp toplam" in head)
    ):
        return "bs"
    return current_stmt


def _stitch_wrapped_lines(page_text: str) -> List[str]:
    """
    PDF'te iki satıra bölünmüş tablo başlıklarını tek satırda birleştirir;
    ancak büyük harfli bölüm başlıklarını (`KAR VEYA ZARAR KISMI`, `VARLIKLAR` vb.)
    asla altındaki veri satırına yapıştırmaz.
    """
    raw_lines = [ln.strip() for ln in (page_text or "").splitlines() if ln.strip()]
    merged: List[str] = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        is_all_caps_header = (
            len(line) <= 65
            and line == line.upper()
            and any(c.isalpha() for c in line)
            and not re.search(r"\d", line)
        )
        line_low = _norm_tr(line)
        is_section_title = any(
            line_low.endswith(suf) or line_low == suf
            for suf in (
                "finansal durum tablosu",
                "nakit akış tablosu",
                "gelir tablosu",
                "kâr veya zarar tablosu",
                "kar veya zarar tablosu",
                "özkaynaklar değişim tablosu",
                "cari dönem 3 aylık",
            )
        )
        if (
            not is_all_caps_header
            and not is_section_title
            and i + 1 < len(raw_lines)
            and not re.search(r"\d{2,}", line)
            and len(line) < 85
        ):
            nxt = raw_lines[i + 1]
            # Sonraki satırda rakam varsa ve kendi başına bilinen ana kalem değilse birleştir
            nxt_low = _norm_tr(nxt)
            nxt_is_standalone = any(
                nxt_low.startswith(p)
                for p in (
                    "hasılat", "toplam ", "brüt ", "esas faaliyet", "dönem ",
                    "ana ortaklık", "ana ortaklığa", "nakit ", "özkaynak",
                    "varlıklar toplamı", "aktif toplamı", "amortisman ", "işletme faaliyet",
                )
            )
            if re.search(r"\d", nxt) and not nxt_is_standalone:
                merged.append(f"{line} {nxt}")
                i += 2
                continue
        merged.append(line)
        i += 1
    return merged


def extract_statement_from_pages(
    pages: List[Dict[str, Any]],
    *,
    ticker: str,
    year: int,
    period: str,
    accounting_standard: str = "TMS29",
    disclosure_index: int = 0,
    kap_url: str = "",
) -> Dict[str, Any]:
    """
    Tek bir (ticker, year, period) KAP Finansal Raporunun sayfalarından
    deterministik finansal tablo kalemlerini çıkarır ve Milyon TL'ye normalize eder.
    """
    sym = ticker.upper().strip()
    is_bank = sym in BANK_TICKERS or accounting_standard.upper() == "BDDK"
    is_insurance = sym in INSURANCE_TICKERS

    # Standart etiketini zenginleştir
    std = "BDDK" if is_bank else ("SEDDK" if is_insurance else (accounting_standard or "TMS29"))

    sorted_pages = sorted(pages, key=lambda x: int(x.get("page", 0)))
    # Yıllık (12A) bağımsız denetim raporları 7-10 sayfa sürebildiği için gelir/nakit akış tabloları
    # 13-18. sayfalarda yer alabilir; dipnot koruyucusu (`stmt == "notes"`) erken çıkışı yönetir.
    max_scan_page = 22 if is_bank else 18
    scan_pages = [p for p in sorted_pages if int(p.get("page", 0)) <= max_scan_page]
    if not scan_pages:
        scan_pages = sorted_pages[:max_scan_page]

    # Sticky para birimi ve tablo tipi
    current_mult: Optional[float] = None
    current_stmt = "bs"
    rules = _BANK_RULES if is_bank else _STANDARD_RULES

    curr_vals: Dict[str, float] = {}
    prev_vals: Dict[str, float] = {}
    unit_label = "Milyon TL"
    detected_mult_used: Optional[float] = None
    seen_comprehensive_section = False

    for pg in scan_pages:
        page_no = int(pg.get("page", 0))
        content = pg.get("content", "") or ""
        meta_unit = pg.get("monetary_unit", "") or ""

        # Para birimi çarpanını güncelle
        page_mult = detect_unit_to_million_tl(content, meta_unit)
        if page_mult is not None:
            current_mult = page_mult
            detected_mult_used = page_mult

        stmt = _classify_statement_page(content, page_no, current_stmt, is_bank=is_bank)
        if stmt == "notes":
            break
        if stmt != current_stmt:
            seen_comprehensive_section = False
        current_stmt = stmt
        if stmt in {"eq", "cover"}:
            continue

        # Banka bilançosunda 6 sütun (TP, YP, Toplam × 2) kontrolü
        is_bank_bs = is_bank and stmt == "bs"
        lines = _stitch_wrapped_lines(content)

        for line in lines:
            norm_line = _norm_tr(line)

            # Gelir tablosu üst başlığı ("Kar veya Zarar ve Diğer Kapsamlı Gelir Tablosu")
            # içindeki ifadeyi alt bölüm sanma; yalnızca gerçek alt bölüm başlığında tetikle.
            if stmt == "is":
                if "kar veya zarar kısmı" in norm_line or "kâr veya zarar kısmı" in norm_line:
                    seen_comprehensive_section = False
                elif (
                    "tablosu" not in norm_line
                    and ("diğer kapsamlı gelir" in norm_line or "toplam kapsamlı gelir" in norm_line)
                ):
                    seen_comprehensive_section = True
                    continue

            for field, allowed_stmts, patterns, excludes in rules:
                if stmt not in allowed_stmts:
                    continue
                if field in curr_vals:
                    continue
                if field == "net_income_parent" and seen_comprehensive_section:
                    continue
                if any(ex in norm_line for ex in excludes):
                    continue

                matched_end: Optional[int] = None
                for pat in patterns:
                    m = re.search(pat, norm_line)
                    if m:
                        matched_end = m.end()
                        break

                if matched_end is None:
                    continue

                nums = _extract_numeric_columns_from_line(
                    line,
                    matched_end,
                    expect_bank_6col=is_bank_bs,
                )
                if not nums:
                    continue

                c_val, p_val = _pick_current_and_previous(nums, is_bank_balance_sheet=is_bank_bs)
                if c_val is None:
                    continue

                # Bankalarda dipnot numaraları / yüzdeler için mantıksız küçük sıfırları ele
                if field in {"total_assets", "equity_total", "equity_parent", "revenue"} and abs(c_val) < 1e-6:
                    continue

                # Çarpan bilinmiyorsa sayının büyüklüğünden akıllı çıkarım (son çare)
                mult = current_mult
                if mult is None:
                    if abs(c_val) > 5e9:
                        mult = 1e-6  # Tam TL
                    elif abs(c_val) > 5e6:
                        mult = 0.001  # Bin TL
                    else:
                        mult = 1.0  # Milyon TL

                curr_vals[field] = round(c_val * mult, 2)
                if p_val is not None:
                    prev_vals[field] = round(p_val * mult, 2)

    # Birleştirilmiş türev kalemler
    equity = curr_vals.get("equity_parent") or curr_vals.get("equity_total")
    equity_prev = prev_vals.get("equity_parent") or prev_vals.get("equity_total")
    equity_total = curr_vals.get("equity_total") or equity

    net_income = (
        curr_vals.get("net_income_parent")
        if "net_income_parent" in curr_vals
        else (
            curr_vals.get("net_income_total")
            if "net_income_total" in curr_vals
            else curr_vals.get("net_income_bs_fallback")
        )
    )
    net_income_prev = (
        prev_vals.get("net_income_parent")
        if "net_income_parent" in prev_vals
        else (
            prev_vals.get("net_income_total")
            if "net_income_total" in prev_vals
            else prev_vals.get("net_income_bs_fallback")
        )
    )

    # Toplam Varlıklar eksikse Bilanço Özdeşliğinden hesapla: Kısa + Uzun Yükümlülük + Toplam Özkaynaklar
    st_liab = curr_vals.get("short_term_liabilities")
    lt_liab = curr_vals.get("long_term_liabilities")
    total_assets = curr_vals.get("total_assets")
    balance_sheet_identity_ok: Optional[bool] = None

    if st_liab is not None and lt_liab is not None and equity_total is not None:
        implied_assets = round(st_liab + lt_liab + equity_total, 2)
        if total_assets is None and implied_assets > 0:
            total_assets = implied_assets
            balance_sheet_identity_ok = True
        elif total_assets and total_assets > 0:
            diff_ratio = abs(total_assets - implied_assets) / total_assets
            balance_sheet_identity_ok = diff_ratio <= 0.035

    total_liabilities = (
        round(st_liab + lt_liab, 2)
        if (st_liab is not None and lt_liab is not None)
        else (round(total_assets - equity_total, 2) if (total_assets and equity_total) else None)
    )

    # Toplam Finansal Borç & Net Borç
    debt_parts = [
        curr_vals.get("short_term_debt"),
        curr_vals.get("current_portion_long_term_debt"),
        curr_vals.get("long_term_debt"),
    ]
    present_debt = [d for d in debt_parts if d is not None]
    financial_debt = round(sum(present_debt), 2) if present_debt else None
    cash = curr_vals.get("cash_and_equivalents")
    net_debt = round(financial_debt - cash, 2) if (financial_debt is not None and cash is not None) else None

    # FAVÖK (EBITDA = Esas Faaliyet Kârı + Amortisman)
    ebit = curr_vals.get("operating_profit")
    da = curr_vals.get("depreciation_amortization")
    ebitda = round(ebit + abs(da), 2) if (ebit is not None and da is not None and not is_bank) else None

    # Serbest Nakit Akışı (FCF = OCF - |CAPEX|)
    ocf = curr_vals.get("operating_cash_flow")
    capex = curr_vals.get("capex")
    fcf = round(ocf - abs(capex), 2) if (ocf is not None and capex is not None) else None

    revenue = curr_vals.get("revenue")
    revenue_prev = prev_vals.get("revenue")
    gross_profit = curr_vals.get("gross_profit")

    # 9A / 6A / 3A akım kalemleri için yıllıklandırma faktörü
    period_up = (period or "12A").upper().strip()
    annualize_factor = 1.0
    if period_up == "9A":
        annualize_factor = 12.0 / 9.0
    elif period_up == "6A":
        annualize_factor = 2.0
    elif period_up == "3A":
        annualize_factor = 4.0

    # Temel Rasyolar (Milyon TL üzerinden — birim bağımsız!)
    net_margin_pct: Optional[float] = None
    if revenue and revenue > 0 and net_income is not None:
        raw_nm = (net_income / revenue) * 100.0
        if -250.0 <= raw_nm <= 200.0:
            net_margin_pct = round(raw_nm, 2)

    ebitda_margin_pct: Optional[float] = None
    if revenue and revenue > 0 and ebitda is not None:
        raw_em = (ebitda / revenue) * 100.0
        if -150.0 <= raw_em <= 150.0:
            ebitda_margin_pct = round(raw_em, 2)

    gross_margin_pct: Optional[float] = None
    if revenue and revenue > 0 and gross_profit is not None:
        raw_gm = (gross_profit / revenue) * 100.0
        if -100.0 <= raw_gm <= 100.0:
            gross_margin_pct = round(raw_gm, 2)

    roe_pct: Optional[float] = None
    if equity and equity > 0 and net_income is not None:
        ann_ni = net_income * annualize_factor
        raw_roe = (ann_ni / equity) * 100.0
        if -200.0 <= raw_roe <= 250.0:
            roe_pct = round(raw_roe, 2)

    roa_pct: Optional[float] = None
    if total_assets and total_assets > 0 and net_income is not None:
        ann_ni = net_income * annualize_factor
        raw_roa = (ann_ni / total_assets) * 100.0
        if -100.0 <= raw_roa <= 100.0:
            roa_pct = round(raw_roa, 2)

    asset_turnover: Optional[float] = None
    if total_assets and total_assets > 0 and revenue and revenue > 0:
        ann_rev = revenue * annualize_factor
        raw_at = ann_rev / total_assets
        if 0.01 <= raw_at <= 10.0:
            asset_turnover = round(raw_at, 2)

    equity_multiplier: Optional[float] = None
    if total_assets and total_assets > 0 and equity and equity > 0:
        raw_emult = total_assets / equity
        if 1.0 <= raw_emult <= 40.0:
            equity_multiplier = round(raw_emult, 2)

    net_debt_to_ebitda: Optional[float] = None
    if net_debt is not None and ebitda and ebitda > 0 and not is_bank:
        ann_ebitda = ebitda * annualize_factor
        net_debt_to_ebitda = round(net_debt / ann_ebitda, 2)

    current_ratio: Optional[float] = None
    cur_assets = curr_vals.get("current_assets")
    if cur_assets and st_liab and st_liab > 0:
        current_ratio = round(cur_assets / st_liab, 2)

    # YoY Aynı Dönem Büyümesi (ör. 2026-9A vs 2025-9A veya 2025-12A vs 2024-12A)
    yoy_revenue_growth_pct: Optional[float] = None
    if revenue is not None and revenue_prev and revenue_prev > 0:
        yoy_revenue_growth_pct = round(((revenue - revenue_prev) / abs(revenue_prev)) * 100.0, 2)

    yoy_net_income_growth_pct: Optional[float] = None
    if net_income is not None and net_income_prev and abs(net_income_prev) > 0:
        yoy_net_income_growth_pct = round(((net_income - net_income_prev) / abs(net_income_prev)) * 100.0, 2)

    # Güven skoru (0.0 – 1.0)
    core_hits = sum(
        1
        for x in [total_assets, equity, net_income, revenue]
        if x is not None
    )
    confidence = 0.0
    if core_hits == 4:
        confidence = 0.90
    elif core_hits == 3:
        confidence = 0.78
    elif core_hits == 2:
        confidence = 0.60
    elif core_hits == 1:
        confidence = 0.35

    if balance_sheet_identity_ok is True:
        confidence = min(1.0, confidence + 0.08)
    elif balance_sheet_identity_ok is False:
        confidence = max(0.0, confidence - 0.15)
    if detected_mult_used is not None:
        confidence = min(1.0, confidence + 0.02)

    return {
        "ticker": sym,
        "year": int(year),
        "period": period_up,
        "period_key": f"{int(year)}-{period_up}",
        "accounting_standard": std,
        "fx_functional": sym in FX_FUNCTIONAL_TICKERS,
        "unit": unit_label,
        "source_unit_multiplier": detected_mult_used,
        "disclosure_index": int(disclosure_index or 0),
        "kap_url": kap_url or (f"https://www.kap.org.tr/tr/Bildirim/{disclosure_index}" if disclosure_index else ""),
        "annualize_factor": round(annualize_factor, 4),
        "extraction_confidence": round(confidence, 2),
        "balance_sheet_identity_ok": balance_sheet_identity_ok,
        "metrics_million_tl": {
            "total_assets": total_assets,
            "current_assets": cur_assets,
            "cash_and_equivalents": cash,
            "short_term_liabilities": st_liab,
            "long_term_liabilities": lt_liab,
            "total_liabilities": total_liabilities,
            "financial_debt": financial_debt,
            "net_debt": net_debt,
            "equity": equity,
            "equity_total": equity_total,
            "retained_earnings": curr_vals.get("retained_earnings"),
            "revenue": revenue,
            "revenue_prev_same_period": revenue_prev,
            "gross_profit": gross_profit,
            "operating_profit": ebit,
            "depreciation_amortization": da,
            "ebitda": ebitda,
            "net_income": net_income,
            "net_income_prev_same_period": net_income_prev,
            "operating_cash_flow": ocf,
            "capex": capex,
            "free_cash_flow": fcf,
            "loans": curr_vals.get("loans"),
            "deposits": curr_vals.get("deposits"),
        },
        "ratios": {
            "net_margin_pct": net_margin_pct,
            "gross_margin_pct": gross_margin_pct,
            "ebitda_margin_pct": ebitda_margin_pct,
            "roe_pct": roe_pct,
            "roa_pct": roa_pct,
            "asset_turnover": asset_turnover,
            "equity_multiplier": equity_multiplier,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "current_ratio": current_ratio,
            "yoy_revenue_growth_pct": yoy_revenue_growth_pct,
            "yoy_net_income_growth_pct": yoy_net_income_growth_pct,
        },
        "prev_equity_million_tl": equity_prev,
    }


def _compute_ttm_overlay(periods_map: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Eğer hem `2026-9A` (içinde `2025-9A` önceki dönem sütunuyla) hem de `2025-12A`
    mevcutsa gerçek **TTM (Son 12 Ay)** akım büyüklüklerini hesaplar:
    `TTM = 2026-9A + 2025-12A - 2025-9A`
    """
    p_9a = periods_map.get("2026-9A")
    p_12a = periods_map.get("2025-12A")
    if not p_9a or not p_12a:
        return None

    m9 = p_9a.get("metrics_million_tl", {})
    m12 = p_12a.get("metrics_million_tl", {})

    rev_9_curr = m9.get("revenue")
    rev_9_prev = m9.get("revenue_prev_same_period")
    rev_12_prev = m12.get("revenue")

    ni_9_curr = m9.get("net_income")
    ni_9_prev = m9.get("net_income_prev_same_period")
    ni_12_prev = m12.get("net_income")

    ttm_rev = None
    if rev_9_curr is not None and rev_9_prev is not None and rev_12_prev is not None:
        cand = round(rev_9_curr + rev_12_prev - rev_9_prev, 2)
        if cand > 0:
            ttm_rev = cand

    ttm_ni = None
    if ni_9_curr is not None and ni_9_prev is not None and ni_12_prev is not None:
        ttm_ni = round(ni_9_curr + ni_12_prev - ni_9_prev, 2)

    if ttm_rev is None and ttm_ni is None:
        return None

    equity = m9.get("equity") or m12.get("equity")
    assets = m9.get("total_assets") or m12.get("total_assets")

    ttm_roe = round((ttm_ni / equity) * 100.0, 2) if (ttm_ni is not None and equity and equity > 0) else None
    ttm_roa = round((ttm_ni / assets) * 100.0, 2) if (ttm_ni is not None and assets and assets > 0) else None
    ttm_nm = round((ttm_ni / ttm_rev) * 100.0, 2) if (ttm_ni is not None and ttm_rev and ttm_rev > 0) else None
    ttm_at = round(ttm_rev / assets, 2) if (ttm_rev is not None and assets and assets > 0) else None

    return {
        "period_key": "2026-TTM",
        "method": "2026-9A + 2025-12A - 2025-9A",
        "revenue_million_tl": ttm_rev,
        "net_income_million_tl": ttm_ni,
        "roe_pct": ttm_roe,
        "roa_pct": ttm_roa,
        "net_margin_pct": ttm_nm,
        "asset_turnover": ttm_at,
    }


def _period_sort_key(period_key: str) -> Tuple[int, int]:
    """`2026-9A` -> `(2026, 9)` kronolojik sıralama anahtarı."""
    m = re.match(r"(\d{4})-(\d+)A", period_key or "")
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def extract_company_financials_from_db(
    ticker: str,
    db_path: Path = FTS_DB_PATH,
) -> Dict[str, Any]:
    """Tek bir şirketin `kap_fulltext_fts.db` içindeki tüm dönem finansallarını çıkarır."""
    sym = ticker.upper().replace(".IS", "").strip()
    if not db_path.exists():
        return {"ticker": sym, "periods": {}, "latest_period": None}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT ticker, company, year, period, disclosure_index, accounting_standard,
                   monetary_unit, page, section, kap_url, content
            FROM kap_pages
            WHERE ticker = ?
              AND doc_type = 'Finansal Tablolar ve Dipnotlar'
              AND page <= 20
            ORDER BY year DESC, period DESC, page ASC
            """,
            (sym,),
        ).fetchall()
    finally:
        conn.close()

    grouped: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    company_name = BIST_100_COMPANIES.get(sym, {}).get("name", sym)
    sector = BIST_100_COMPANIES.get(sym, {}).get("sector", "Genel")

    for r in rows:
        key = (int(r["year"]), str(r["period"]).upper())
        grouped.setdefault(key, []).append(dict(r))
        if r["company"]:
            company_name = r["company"]

    periods_map: Dict[str, Dict[str, Any]] = {}
    for (yr, per), pg_list in grouped.items():
        first = pg_list[0]
        rec = extract_statement_from_pages(
            pg_list,
            ticker=sym,
            year=yr,
            period=per,
            accounting_standard=first.get("accounting_standard", "TMS29"),
            disclosure_index=int(first.get("disclosure_index") or 0),
            kap_url=first.get("kap_url", ""),
        )
        periods_map[rec["period_key"]] = rec

    ordered_keys = sorted(periods_map.keys(), key=_period_sort_key, reverse=True)
    # En güncel ve güveni >= 0.60 olan dönemi seç (yoksa en güncel dönemi)
    latest_key = None
    for k in ordered_keys:
        if periods_map[k].get("extraction_confidence", 0.0) >= 0.60:
            latest_key = k
            break
    if latest_key is None and ordered_keys:
        latest_key = ordered_keys[0]

    ttm_overlay = _compute_ttm_overlay(periods_map)
    latest_std = (
        periods_map[latest_key]["accounting_standard"]
        if latest_key
        else ("BDDK" if sym in BANK_TICKERS else "TMS29")
    )

    return {
        "ticker": sym,
        "company_name": company_name,
        "sector": sector,
        "accounting_standard": latest_std,
        "fx_functional": sym in FX_FUNCTIONAL_TICKERS,
        "latest_period": latest_key,
        "available_periods": sorted(periods_map.keys(), key=_period_sort_key),
        "ttm": ttm_overlay,
        "periods": periods_map,
    }


def extract_all_companies_financials(
    db_path: Path = FTS_DB_PATH,
    output_path: Optional[Path] = MASTER_FINANCIALS_PATH,
) -> Dict[str, Any]:
    """
    `kap_fulltext_fts.db` içindeki tüm şirketleri tarayıp kurumsal
    `kap_financials_master.json` dosyasını atomik olarak üretir.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"KAP FTS5 veritabanı bulunamadı: {db_path}")

    conn = sqlite3.connect(str(db_path))
    try:
        tickers = [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT ticker FROM kap_pages WHERE doc_type = 'Finansal Tablolar ve Dipnotlar' ORDER BY ticker"
            ).fetchall()
        ]
    finally:
        conn.close()

    companies: Dict[str, Dict[str, Any]] = {}
    high_conf = 0
    medium_conf = 0
    low_conf = 0
    total_periods = 0

    for t in tickers:
        comp = extract_company_financials_from_db(t, db_path=db_path)
        companies[t] = comp
        total_periods += len(comp.get("periods", {}))
        lp = comp.get("latest_period")
        conf = comp["periods"][lp]["extraction_confidence"] if lp and lp in comp["periods"] else 0.0
        if conf >= 0.75:
            high_conf += 1
        elif conf >= 0.55:
            medium_conf += 1
        else:
            low_conf += 1

    payload = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_db": str(db_path.name),
        "summary": {
            "total_companies": len(companies),
            "total_company_periods": total_periods,
            "high_confidence_companies": high_conf,
            "medium_confidence_companies": medium_conf,
            "low_confidence_companies": low_conf,
        },
        "companies": companies,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_kap_fin_", suffix=".json", dir=str(output_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_name, str(output_path))
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        # Bellek önbelleğini tazele
        global _MASTER_CACHE, _MASTER_CACHE_MTIME
        with _MASTER_CACHE_LOCK:
            _MASTER_CACHE = payload
            _MASTER_CACHE_MTIME = output_path.stat().st_mtime

    return payload


def load_master_financials(path: Path = MASTER_FINANCIALS_PATH) -> Dict[str, Any]:
    """`data/kap_financials_master.json` dosyasını mtime tabanlı bellek önbelleğiyle okur."""
    global _MASTER_CACHE, _MASTER_CACHE_MTIME
    if not path.exists():
        return {"companies": {}, "summary": {}}
    mtime = path.stat().st_mtime
    with _MASTER_CACHE_LOCK:
        if _MASTER_CACHE is not None and _MASTER_CACHE_MTIME == mtime:
            return _MASTER_CACHE
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            _MASTER_CACHE = data
            _MASTER_CACHE_MTIME = mtime
            return data
        except Exception as exc:
            logger.warning("kap_financials_master.json okunamadı: %s", exc)
            return {"companies": {}, "summary": {}}


def get_company_latest_financials(
    ticker: str,
    min_confidence: float = 0.60,
    path: Path = MASTER_FINANCIALS_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Şirketin en güncel doğrulanmış KAP finansal kaydını (TTM katmanı dahil) döner.
    Güven skoru `min_confidence` altındaysa `None` döner (mevcut fallback korunur).
    """
    sym = (ticker or "").upper().replace(".IS", "").strip()
    master = load_master_financials(path)
    comp = master.get("companies", {}).get(sym)
    if not comp:
        return None
    lp = comp.get("latest_period")
    if not lp:
        return None
    rec = comp.get("periods", {}).get(lp)
    if not rec or float(rec.get("extraction_confidence", 0.0)) < min_confidence:
        return None

    return {
        "ticker": sym,
        "company_name": comp.get("company_name", sym),
        "sector": comp.get("sector", "Genel"),
        "accounting_standard": comp.get("accounting_standard", "TMS29"),
        "fx_functional": bool(comp.get("fx_functional", False)),
        "latest_period": lp,
        "available_periods": comp.get("available_periods", []),
        "ttm": comp.get("ttm"),
        "latest": rec,
    }


def get_company_period_history(
    ticker: str,
    path: Path = MASTER_FINANCIALS_PATH,
) -> Optional[Dict[str, Any]]:
    """Şirketin tüm dönemlerini (2024-12A, 2025-12A, 2026-9A, TTM) kronolojik olarak döner."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    master = load_master_financials(path)
    return master.get("companies", {}).get(sym)
