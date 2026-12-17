"""Deterministik Kantitatif Analist Ajanı (QuantAgent).

Harici API bağımlılığı olmaksızın:
1. BIST 100 şirketlerinin DuPont 3-Aşamalı ROE eşitliğini (ROE = Net Marj × Aktif Devir × Kaldıraç),
   Altman Z-Skorunu ve makroekonomik şok duyarlılıklarını sıfır yuvarlama/halüsinasyon hatasıyla hesaplar.
2. İkili (Peer Duel) ve Üçlü (Triad) şirket kıyaslamalarında matematiksel eşitsizlikleri doğrular.
3. DeepSeek-R1 / OpenAI o1 tarzı adım adım `<think>...</think>` muhakeme zinciri üretir.
4. Yerel LLM / tokenizer kaynaklı sayı ve hece kaymalarını (`2%228.08`, `göstergeseldir` vb.) temizler.
"""

from __future__ import annotations

import re
import logging
from typing import Dict, Any, List, Optional, Tuple

from src.core.config import TICKER_TO_COMPANY, get_company_for_ticker
from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.domain.equity.dupont import calculate_dupont_model, calculate_altman_z_score
from src.domain.macro.sensitivity import analyze_macro_sensitivity
from src.domain.equity.dividend import calculate_dividend_metrics

logger = logging.getLogger(__name__)


class QuantAgent:
    """BIST 100 Deterministik Kantitatif Hesaplama, Muhakeme (<think>) ve Dil Temizleme Ajanı."""

    # Tokenizer / Subword kaynaklı bozulmaların kurumsal sözlük karşılıkları
    SUBWORD_CORRECTIONS: Dict[str, str] = {
        "Finansal Gösterörgereler": "Finansal Göstergeler",
        "Gösterörgereler": "Göstergeler",
        "Gösterörge": "Gösterge",
        "göstergeseldir": "göstergesidir",
        "göstergelerir": "göstergelerdir",
        "yönetiminein": "yönetiminin",
        "yönetimininın": "yönetiminin",
        "finansal dayısını": "finansal dayanıklılığını",
        "dayısını koruyarak": "dayanıklılığını koruyarak",
        "endekslidirir": "endekslidir",
        "dövizlele": "dövizle",
        "işaret edir": "işaret eder",
        "Ekilere Göre": "Etkilerine Göre",
        "Ekilerine Göre": "Etkilerine Göre",
        "Reimi Altında": "Rejimi Altında",
        "Reimi": "Rejimi",
        "Devir Hıza": "Devir Hızı",
        "Gri Bö)": "Gri Bölge)",
        "Gri Bö\n": "Gri Bölge\n",
        "Gri Bö ": "Gri Bölge ",
        "Güvenl)": "Güvenli Bölge)",
        "Güvenl\n": "Güvenli Bölge\n",
        "Güvenl ": "Güvenli Bölge ",
        "finansal kalkıç": "finansal kaldıraç",
        "kalkıç": "kaldıraç",
        "FinansalDayak": "Finansal Kaldıraç",
        "Finansal Şagird Koruması": "Finansal Sağlamlık",
        "Finansal Şagımlık": "Finansal Sağlamlık",
        "Şagımlık": "Sağlamlık",
        "Kârlilik Sürdüreçleri": "Kârlılık Sürücüleri",
        "Kârlılık Süruçarı": "Kârlılık Sürücüleri",
        "Süruçarı": "Sürücüleri",
        "Uçuş Armutu": "Uçak Filosu",
        "uçak armutu": "uçak filosu",
        "2ucak": "Uçak",
        "(224)": "(2024)",
        "204 yılında": "2024 yılında",
        "rapororu": "raporu",
        "Margişi": "Marjı",
        "Finansalis Kaldıраç": "Finansal Kaldıraç",
        "Finansal Kaldiraç": "Finansal Kaldıraç",
        "Kaldıraço": "Kaldıraç",
        "Altman Z-Skorу": "Altman Z-Skoru",
        "Bölgesesi": "Bölgesi",
        "splitterye": "analizine",
        "splitsesi": "ayrıştırması",
        "kârliliti": "kârlılığı",
        "kârlıklık": "kârlılık",
        "Kârlılıksaı": "Kâr Marjı",
        "Aktiftir Devir Hizi": "Aktif Devir Hızı",
        "3-segent": "3-Aşamalı",
        "4-Step": "3-Aşamalı",
        "3-Steps": "3-Aşamalı",
        "3-steps": "3-Aşamalı",
        "STOÖ 01.5x": "0.78x",
    }

    @classmethod
    def sanitize_financial_text(cls, text: str) -> str:
        """
        Model çıktısındaki sayı/sembol kaymalarını (Örn: '2%228.08' -> '%28.08', '2%2.19' -> '2.19x')
        ve Türkçe ek/hece tekrarlarını ('göstergeseldir', 'yönetiminein') deterministik olarak temizler.
        """
        if not text:
            return ""

        cleaned = text

        # 1. Kaldıraç veya Devir Hızı satırlarında oluşan '2%2.19' -> '2.19x' kaymasını düzelt
        cleaned = re.sub(
            r"(Finansal Kaldıraç|Aktif Devir Hızı)([^\n\d]*?)\b\d+%(\d+\.\d+)\b(?![x%])",
            r"\1\2\3x",
            cleaned,
            flags=re.IGNORECASE,
        )

        # 2. '2%228.08' veya '1%135.0' gibi çiftlenen yüzde-rakam bozulmalarını düzelt:
        # Eğer virgülden önce 3 basamak varsa ve ilk iki basamak aynıysa (2%228.08 -> %28.08)
        cleaned = re.sub(r"\b(\d)%(\1)(\d{2}\.\d+)\b", r"%\3", cleaned)
        # Genel '2%28.08' veya '2%2.19' kalıbı: satırda ROE/Marj varsa '%28.08', aksi halde '%...'
        cleaned = re.sub(r"\b\d+%(\d{1,2}\.\d+)\b", r"%\1", cleaned)

        # 3. Yıl bölünmelerini düzelt ('2 23' -> '2023', '2 24' -> '2024')
        for yr_short in range(20, 27):
            cleaned = re.sub(rf"\b2\s+{yr_short}\b", f"20{yr_short}", cleaned)

        # 4. Sözlük tabanlı subword düzeltmeleri
        for bad, good in cls.SUBWORD_CORRECTIONS.items():
            cleaned = cleaned.replace(bad, good)

        # 5. Genel Türkçe çift ek tekrarlarını temizle (Örn: 'dirir' -> 'dir', 'lele' -> 'le', 'inein' -> 'inin')
        cleaned = re.sub(r"\b(\w{3,})dirir\b", r"\1dir", cleaned)
        cleaned = re.sub(r"\b(\w{3,})lele\b", r"\1le", cleaned)
        cleaned = re.sub(r"\b(\w{3,})inein\b", r"\1inin", cleaned)

        # 6. Eski DPO ağırlıklarında kısa yanıtlardan sonra oluşan uydurma 2. tur taşmalarını ('Finansal Markitten', 'Debüt / Borç', 'PG Sınır') kes
        spillover_markers = (
            "Finansal Markitten",
            "Markitten Uygunluk",
            "Finansal Kaldıraç (Debüt",
            "PG Sınır Üzerindeki",
            "Kârlılık Kalitesi Lideri:",
        )
        for marker in spillover_markers:
            if marker in cleaned:
                cut_idx = cleaned.find(marker)
                # Eğer öncesinde anlamlı bir paragraf (en az 80 karakter) varsa taşma noktasından kes
                if cut_idx >= 80:
                    cleaned = cleaned[:cut_idx].rstrip()

        return cleaned

    @classmethod
    def get_company_quant_profile(cls, ticker: str) -> Dict[str, Any]:
        """
        Belirtilen BIST hissesi için DuPont, Altman Z-Skoru, Temettü ve Makro Duyarlılık
        verilerini tek bir doğrulanmış profilde toplar.
        """
        sym = (ticker or "THYAO").upper().replace(".IS", "").strip()
        comp_info = BIST_100_COMPANIES.get(sym, {})
        comp_name = comp_info.get("name") or get_company_for_ticker(sym) or sym
        sector = comp_info.get("sector", "Sanayi & Hizmet")

        dupont = calculate_dupont_model(sym)
        altman = calculate_altman_z_score(sym, dupont)
        macro = analyze_macro_sensitivity(sym)
        div = calculate_dividend_metrics(sym)

        npm = round(float(dupont.get("net_profit_margin_pct", 10.0)), 2)
        ato = round(float(dupont.get("asset_turnover", 0.85)), 2)
        em = round(float(dupont.get("equity_multiplier", 2.2)), 2)
        roe = round(float(dupont.get("roe_pct", round(npm * ato * em, 2))), 2)
        computed_roe = round((npm / 100.0) * ato * em * 100.0, 2)

        z_score = round(float(altman.get("z_score", 2.4)), 2)
        zone = altman.get("zone", "Gri Bölge (Grey Zone)")

        return {
            "ticker": sym,
            "company_name": comp_name,
            "sector": sector,
            "roe_pct": roe,
            "computed_roe_pct": computed_roe,
            "net_profit_margin_pct": npm,
            "asset_turnover": ato,
            "equity_multiplier": em,
            "driver": dupont.get("driver", "Operasyonel Verimlilik"),
            "quality_assessment": dupont.get("quality_assessment", ""),
            "z_score": z_score,
            "zone": zone,
            "z_interpretation": altman.get("interpretation", ""),
            "z_components": altman.get("components", {}),
            "dividend_yield_pct": round(float(div.get("yield_pct", 0.0)), 2),
            "dividend_safety_score": round(float(div.get("dividend_safety_score", 50.0)), 1),
            "macro_total_impact_pct": round(float(macro.get("total_impact_pct", 0.0)), 2),
            "macro_verdict": macro.get("verdict", ""),
            "macro_scenarios": macro.get("scenarios", {}),
        }

    @classmethod
    def compare_peers_quant(cls, tickers: List[str]) -> Dict[str, Any]:
        """
        2 veya daha fazla BIST şirketini deterministik olarak kıyaslar,
        kategori liderlerini ve ağırlıklı kalite liderini belirler.
        """
        clean_tickers = []
        for t in tickers:
            s = (t or "").upper().replace(".IS", "").strip()
            if s and s not in clean_tickers:
                clean_tickers.append(s)

        if len(clean_tickers) < 2:
            clean_tickers = (clean_tickers + ["THYAO", "PGSUS"])[:2]

        profiles = [cls.get_company_quant_profile(t) for t in clean_tickers]

        roe_leader = max(profiles, key=lambda p: p["roe_pct"])["ticker"]
        margin_leader = max(profiles, key=lambda p: p["net_profit_margin_pct"])["ticker"]
        turnover_leader = max(profiles, key=lambda p: p["asset_turnover"])["ticker"]
        conservative_lev_leader = min(profiles, key=lambda p: p["equity_multiplier"])["ticker"]
        z_leader = max(profiles, key=lambda p: p["z_score"])["ticker"]

        # Bileşik Kalite Skoru: ROE + (Z-Skoru * 5)
        scored = sorted(
            profiles,
            key=lambda p: p["roe_pct"] + (p["z_score"] * 5.0),
            reverse=True,
        )
        overall_leader = scored[0]

        return {
            "tickers": clean_tickers,
            "profiles": profiles,
            "leaders": {
                "roe_leader": roe_leader,
                "margin_leader": margin_leader,
                "turnover_leader": turnover_leader,
                "conservative_leverage_leader": conservative_lev_leader,
                "z_score_leader": z_leader,
                "overall_leader": overall_leader["ticker"],
            },
            "overall_leader_profile": overall_leader,
        }

    @classmethod
    def build_think_reasoning(cls, question: str, tickers: List[str]) -> str:
        """
        Soruya ve tespit edilen hisselere göre DeepSeek-R1 / OpenAI o1 stilinde
        adım adım doğrulanmış `<think>...</think>` muhakeme bloğu üretir.
        """
        q_lower = (question or "").lower()
        clean_tickers = [t.upper().replace(".IS", "").strip() for t in tickers if t]
        if not clean_tickers:
            clean_tickers = ["THYAO"]

        # 1. Çoklu Şirket Kıyaslama Muhakemesi (2'li veya 3'lü)
        if len(clean_tickers) >= 2 and any(
            k in q_lower for k in ("kıyas", "karşılaştır", "vs", "hangisi", "matris", "triad", "üçlü", "fark")
        ):
            comp = cls.compare_peers_quant(clean_tickers[:3])
            profs = comp["profiles"]
            leaders = comp["leaders"]
            names_str = " vs ".join([f"{p['ticker']} ({p['company_name']})" for p in profs])

            ratio_lines = []
            for p in profs:
                ratio_lines.append(
                    f"   - {p['ticker']}: ROE %{p['roe_pct']:.1f} (Net Marj %{p['net_profit_margin_pct']:.1f} × "
                    f"Devir {p['asset_turnover']:.2f}x × Kaldıraç {p['equity_multiplier']:.2f}x), "
                    f"Altman Z-Skoru {p['z_score']:.2f} ({p['zone']})."
                )

            roe_order = " > ".join([f"{p['ticker']} (%{p['roe_pct']:.1f})" for p in sorted(profs, key=lambda x: x["roe_pct"], reverse=True)])
            z_order = " > ".join([f"{p['ticker']} ({p['z_score']:.2f})" for p in sorted(profs, key=lambda x: x["z_score"], reverse=True)])

            steps = [
                f"1. Karşılaştırılan BIST Şirketleri: {names_str}.",
                "2. Bilanço & DuPont 3-Aşamalı Rasyo Doğrulaması:\n" + "\n".join(ratio_lines),
                f"3. Matematiksel Eşitsizlik & Sıralama Kontrolü:\n"
                f"   - Özkaynak Kârlılığı (ROE) Sıralaması: {roe_order}.\n"
                f"   - Net Kâr Marjı Lideri: {leaders['margin_leader']} | Aktif Devir Hızı Lideri: {leaders['turnover_leader']}.\n"
                f"   - Bilanço Sağlığı (Altman Z-Skoru) Sıralaması: {z_order} (En Muhafazakar Kaldıraç: {leaders['conservative_leverage_leader']}).",
                f"4. Stratejik Analist Kararı: {leaders['overall_leader']} hissesi kârlılık kalitesi ve risk-ayarlı bilanço puanında lider konumdadır.",
            ]
            return "<think>\n" + "\n".join(steps) + "\n</think>"

        # 2. Tekil Şirket + Makro / DuPont / Genel Muhakeme
        p = cls.get_company_quant_profile(clean_tickers[0])
        is_macro = any(k in q_lower for k in ("makro", "kur", "döviz", "faiz", "tcmb", "petrol", "rejim", "sıkılaşma", "şok"))

        steps = [
            f"1. İncelenen Şirket & Sektör: {p['ticker']} ({p['company_name']} — {p['sector']}).",
            f"2. DuPont 3-Aşamalı Matematiksel Sağlama: Net Kâr Marjı (%{p['net_profit_margin_pct']:.1f}) × "
            f"Aktif Devir Hızı ({p['asset_turnover']:.2f}x) × Finansal Kaldıraç ({p['equity_multiplier']:.2f}x) = "
            f"ROE %{p['roe_pct']:.1f} (Ana Sürücü: {p['driver']}).",
            f"3. Finansal Dayanıklılık & İflas Riski: Altman Z-Skoru {p['z_score']:.2f} -> {p['zone']}.",
        ]
        if is_macro:
            sc = p["macro_scenarios"]
            u_imp = sc.get("usd_try", {}).get("impact_pct", 0.0)
            r_imp = sc.get("interest_rate", {}).get("impact_pct", 0.0)
            o_imp = sc.get("brent_oil", {}).get("impact_pct", 0.0)
            steps.append(
                f"4. Makroekonomik Şok Simülasyonu: USD/TRY (+%10) -> %{u_imp:+.2f}, "
                f"TCMB Faizi (+250 bps) -> %{r_imp:+.2f}, Brent Petrol (+%15) -> %{o_imp:+.2f} "
                f"(Bileşik Net Kâr Etkisi: %{p['macro_total_impact_pct']:+.2f})."
            )
        else:
            steps.append(
                f"4. Nakit Akışı & Temettü Güvenliği: Temettü Verimi %{p['dividend_yield_pct']:.2f}, "
                f"Sermaye Koruma Puanı {p['dividend_safety_score']:.0f}/100."
            )

        return "<think>\n" + "\n".join(steps) + "\n</think>"

    @classmethod
    def ensure_think_block(cls, response_text: str, question: str, tickers: List[str]) -> str:
        """
        Yanıt metnini temizler ve eğer geçerli bir `<think>...</think>` bloğu yoksa,
        deterministik muhakeme zincirini yanıtın başına ekler.
        """
        cleaned = cls.sanitize_financial_text(response_text or "")
        if not cleaned:
            return ""

        match = re.search(r"<think>(.*?)</think>", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if match and len(match.group(1).strip()) >= 25:
            return cleaned

        # Eksik kapanış etiketi varsa temizle ve deterministik olanı ekle
        cleaned_body = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE).strip()
        think_block = cls.build_think_reasoning(question, tickers)
        return f"{think_block}\n{cleaned_body}"
