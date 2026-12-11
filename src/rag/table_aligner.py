"""KAP PDF Finansal Tablo Markdown Hizalayıcı (Plan 03).

`pypdfium2` ile düz metne çevrilmiş KAP XBRL finansal tablo sayfalarındaki
sayısal satırları (`<Kalem> [Dipnot] <Cari> <Önceki> ...`) LLM'in sütunları
karıştırmaması için temiz Markdown tablolarına (`| Kalem | Dipnot | Cari Dönem | Önceki Dönem |`)
dönüştürür. Düz anlatım paragraflarına (Faaliyet Raporu yorumlarına) dokunmaz.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# Bir satırda 2 ila 6 adet Türkçe binlik formatlı/negatif sayı yakalama
_ROW_NUMS_RE = re.compile(
    r"(?:\(\s*\d{1,3}(?:\.\d{3})+(?:,\d+)?\s*\)|[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|\b0\b)"
)

# Satır sonunda en az 2 parasal sayı taşıyan finansal tablo satırı
_TABLE_LINE_RE = re.compile(
    r"^(?P<label>[A-Za-zÇĞİÖŞÜçğıöşü0-9\s\(\)\/\-\.,&'%]+?)\s+"
    r"(?:(?P<note>\d{1,2}(?:\.\d{1,2}){0,2})\s+)?"
    r"(?P<nums>(?:(?:\(\s*\d{1,3}(?:\.\d{3})*(?:,\d+)?\s*\)|[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d+)\s+){1,5}"
    r"(?:\(\s*\d{1,3}(?:\.\d{3})*(?:,\d+)?\s*\)|[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d+))$"
)


def _detect_unit_header(text: str) -> str:
    m = re.search(
        r"Sunum\s+Para\s+Birimi\s*[:\-]?\s*([0-9.,\s]*(?:Milyon|Bin)?\s*(?:TL|USD|EUR|Türk\s+Lirası))",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    if re.search(r"\bBin\s+(?:TL|Türk\s+Lirası)\b", text, flags=re.IGNORECASE):
        return "1.000 TL"
    if re.search(r"\bMilyon\s+(?:TL|Türk\s+Lirası)\b", text, flags=re.IGNORECASE):
        return "Milyon TL"
    return ""


def _parse_financial_row(line: str) -> Optional[Tuple[str, str, List[str]]]:
    """
    Satır bir KAP finansal tablo satırıysa `(etiket, dipnot, [sayı1, sayı2, ...])` döner;
    normal düz metin paragrafıysa `None`.
    """
    s = line.strip()
    if len(s) < 8 or len(s) > 220:
        return None
    # Zaten Markdown tablosuysa dokunma
    if s.startswith("|") or s.startswith("---"):
        return None
    # En az bir binlik noktalı finansal sayı içermeli (normal cümledeki yılları 2024/2025 yanlış dönüştürmemek için)
    if not re.search(r"\d{1,3}\.\d{3}", s):
        return None

    m = _TABLE_LINE_RE.match(s)
    if not m:
        return None

    label = m.group("label").strip(" -:")
    if len(label) < 3 or len(label) > 105:
        return None
    # Uzun düz cümleleri (nokta ile biten veya çok kelimeli anlatım) tablo satırı sanma
    if label.count(".") >= 2 or len(label.split()) > 13:
        return None

    note = (m.group("note") or "").strip()
    raw_nums = m.group("nums").split()
    # Eğer note yoksa ve ilk sayı 1-2 haneli binlik noktasız bir tamsayıysa (dipnot), ayır
    if not note and len(raw_nums) in {3, 5, 7} and re.fullmatch(r"\d{1,2}", raw_nums[0]):
        note = raw_nums[0]
        raw_nums = raw_nums[1:]

    if len(raw_nums) < 2 or len(raw_nums) > 6:
        return None

    return label, note, raw_nums


def align_financial_tables_in_text(text: str, min_consecutive_rows: int = 2) -> str:
    """
    Metin içindeki ardışık KAP finansal tablo satırlarını tespit edip
    sütunları hizalı Markdown tablosuna çevirir.
    Düz metin bloklarını bozulmadan korur.
    """
    if not text or not re.search(r"\d{1,3}\.\d{3}", text):
        return text

    unit = _detect_unit_header(text)
    unit_suffix = f" ({unit})" if unit else ""

    lines = text.splitlines()
    out_lines: List[str] = []
    buf_raw: List[str] = []
    buf_parsed: List[Tuple[str, str, List[str]]] = []

    def _flush_buffer() -> None:
        if not buf_parsed:
            return
        if len(buf_parsed) < min_consecutive_rows:
            out_lines.extend(buf_raw)
        else:
            max_cols = max(len(r[2]) for r in buf_parsed)
            has_notes = any(bool(r[1]) for r in buf_parsed)
            if max_cols == 2:
                col_headers = ["Cari Dönem", "Önceki Dönem"]
            elif max_cols == 4:
                col_headers = ["Cari Dönem", "Önceki Dönem", "Cari 3A", "Önceki 3A"]
            elif max_cols == 6:
                col_headers = ["Cari TP", "Cari YP", "Cari Toplam", "Önceki TP", "Önceki YP", "Önceki Toplam"]
            else:
                col_headers = [f"Sütun {i + 1}" for i in range(max_cols)]

            headers = [f"Finansal Kalem{unit_suffix}"]
            if has_notes:
                headers.append("Dipnot")
            headers.extend(col_headers)

            out_lines.append("| " + " | ".join(headers) + " |")
            out_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for lbl, nt, nums in buf_parsed:
                padded = nums + ["—"] * (max_cols - len(nums))
                row_cells = [lbl]
                if has_notes:
                    row_cells.append(nt or "—")
                row_cells.extend(padded[:max_cols])
                out_lines.append("| " + " | ".join(row_cells) + " |")

        buf_raw.clear()
        buf_parsed.clear()

    for ln in lines:
        parsed = _parse_financial_row(ln)
        if parsed is not None:
            buf_raw.append(ln)
            buf_parsed.append(parsed)
        else:
            _flush_buffer()
            out_lines.append(ln)

    _flush_buffer()
    return "\n".join(out_lines)
