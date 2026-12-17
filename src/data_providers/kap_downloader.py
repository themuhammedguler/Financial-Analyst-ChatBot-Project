import os
import sys
import re
import time
import random
import hashlib
import logging
import argparse
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Sequence, Tuple
import requests

logger = logging.getLogger(__name__)
_PDFIUM_VERIFY_LOCK = threading.Lock()
_KAP_RATE_LOCK = threading.Lock()
_KAP_NEXT_ALLOWED_AT = 0.0


def _kap_polite_wait(min_interval: float = 1.85) -> None:
    """kap.org.tr WAF (~40 istek/dk) sınırının altında kalmak için global kibar zamanlayıcı."""
    global _KAP_NEXT_ALLOWED_AT
    with _KAP_RATE_LOCK:
        now = time.monotonic()
        if now < _KAP_NEXT_ALLOWED_AT:
            time.sleep(_KAP_NEXT_ALLOWED_AT - now)
        _KAP_NEXT_ALLOWED_AT = time.monotonic() + min_interval + random.uniform(0.05, 0.25)


def _kap_trigger_429_cooldown(cooldown_seconds: float = 65.0) -> None:
    """HTTP 429 alındığında kayan 60 sn WAF penceresini tamamen sıfırlamak için global bekleme ayarlar."""
    global _KAP_NEXT_ALLOWED_AT
    with _KAP_RATE_LOCK:
        target = time.monotonic() + cooldown_seconds
        if target > _KAP_NEXT_ALLOWED_AT:
            _KAP_NEXT_ALLOWED_AT = target

# BIST 30 Çekirdek Endeks Sembolleri
BIST_30_TICKERS: List[str] = [
    "AKBNK", "ALARK", "ARCLK", "ASELS", "ASTOR", "BIMAS", "BRSAN", "DOAS",
    "EKGYO", "ENKAI", "EREGL", "FROTO", "GARAN", "GUBRF", "HEKTS", "ISCTR",
    "KCHOL", "KONTR", "KOZAL", "KRDMD", "MGROS", "OYAKC", "PETKM", "PGSUS",
    "SAHOL", "SASA", "SISE", "TCELL", "THYAO", "TOASO", "TTKOM", "TUPRS",
    "ULKER", "YKBNK",
]

# BDDK Muhasebe Standardına Tabi Bankalar (TMS 29 Enflasyon Muhasebesinden Muaf)
BANKING_TICKERS = {"AKBNK", "GARAN", "ISCTR", "YKBNK", "HALKB", "VAKBN", "TSKB", "ALBRK"}

KAP_MAIN_DISCLOSURE_API = "https://www.kap.org.tr/tr/api/disclosure/list/main"
DONEM_TO_PERIOD = {1: "3A", 2: "6A", 3: "9A", 4: "12A"}


def get_accounting_standard(ticker: str, fiscal_year: int) -> str:
    """BIST şirketi ve mali yıl için geçerli muhasebe standardını (BDDK / TMS29 / TFRS) belirler."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    if sym in BANKING_TICKERS:
        return "BDDK"
    return "TMS29" if int(fiscal_year or 2025) >= 2023 else "TFRS"


def get_default_archive_dir() -> Path:
    """
    Ham KAP PDF soğuk arşiv klasörünü döner.
    Windows'ta OneDrive kotasını ve senkronizasyonunu kilitlememek için varsayılan olarak
    OneDrive dışındaki C:\\BIST_KAP_Arsiv dizinini kullanır.
    """
    env_dir = os.getenv("KAP_ARCHIVE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        return Path(r"C:\BIST_KAP_Arsiv")
    from src.core.config import DATA_DIR
    return DATA_DIR / "kap_cache"

# BIST 100 Şirketleri Tam Kataloğu (Sembol, Şirket Adı, Sektör)
BIST_100_COMPANIES: Dict[str, Dict[str, str]] = {
    # Bankacılık & Finans
    "AKBNK": {"name": "Akbank T.A.Ş.", "sector": "Bankacılık", "slug": "2413-akbank-t-a-s"},
    "GARAN": {"name": "Türkiye Garanti Bankası A.Ş.", "sector": "Bankacılık", "slug": "1111-turkiye-garanti-bankasi-a-s"},
    "ISCTR": {"name": "Türkiye İş Bankası A.Ş.", "sector": "Bankacılık", "slug": "1112-turkiye-is-bankasi-a-s"},
    "YKBNK": {"name": "Yapı ve Kredi Bankası A.Ş.", "sector": "Bankacılık", "slug": "1115-yapi-ve-kredi-bankasi-a-s"},
    "HALKB": {"name": "Türkiye Halk Bankası A.Ş.", "sector": "Bankacılık", "slug": "1130-turkiye-halk-bankasi-a-s"},
    "VAKBN": {"name": "Türkiye Vakıflar Bankası T.A.O.", "sector": "Bankacılık", "slug": "1131-turkiye-vakiflar-bankasi-t-a-o"},
    "TSKB": {"name": "Türkiye Sınai Kalkınma Bankası A.Ş.", "sector": "Bankacılık", "slug": "1132-turkiye-sinai-kalkinma-bankasi-a-s"},
    "ALBRK": {"name": "Albaraka Türk Katılım Bankası A.Ş.", "sector": "Bankacılık", "slug": "1133-albaraka-turk-katilim-bankasi-a-s"},
    
    # Havacılık & Ulaştırma
    "THYAO": {"name": "Türk Hava Yolları A.O.", "sector": "Ulaştırma / Havacılık", "slug": "1107-turk-hava-yollari-a-o"},
    "PGSUS": {"name": "Pegasus Hava Taşımacılığı A.Ş.", "sector": "Ulaştırma / Havacılık", "slug": "1710-pegasus-hava-tasimaciligi-a-s"},
    "TAVHL": {"name": "TAV Havalimanları Holding A.Ş.", "sector": "Ulaştırma / Havacılık", "slug": "1134-tav-havalimanlari-holding-a-s"},
    "CLEBI": {"name": "Çelebi Hava Servisi A.Ş.", "sector": "Ulaştırma / Havacılık", "slug": "1135-celebi-hava-servisi-a-s"},

    # Enerji, Petrol, Rafineri & Doğalgaz
    "TUPRS": {"name": "Tüpraş - Türkiye Petrol Rafinerileri A.Ş.", "sector": "Petrol & Enerji", "slug": "1105-tupras-turkiye-petrol-rafinerileri-a-s"},
    "PETKM": {"name": "Petkim Petrokimya Holding A.Ş.", "sector": "Petrokimya", "slug": "1116-petkim-petrokimya-holding-a-s"},
    "ENKAI": {"name": "Enka İnşaat ve Sanayi A.Ş.", "sector": "İnşaat & Enerji", "slug": "1119-enka-insaat-ve-sanayi-a-s"},
    "ASTOR": {"name": "Astor Enerji A.Ş.", "sector": "Elektrik & Enerji", "slug": "2501-astor-enerji-a-s"},
    "EUPWR": {"name": "Europower Enerji ve Otomasyon A.Ş.", "sector": "Elektrik & Enerji", "slug": "2502-europower-enerji-a-s"},
    "CWENE": {"name": "CW Enerji Yağmur Mühendislik A.Ş.", "sector": "Güneş Enerjisi", "slug": "2503-cw-enerji-a-s"},
    "AKFYE": {"name": "Akfen Yenilenebilir Enerji A.Ş.", "sector": "Yenilenebilir Enerji", "slug": "2504-akfen-yenilenebilir-a-s"},
    "GWIND": {"name": "Galata Wind Enerji A.Ş.", "sector": "Rüzgar & Temiz Enerji", "slug": "2505-galata-wind-enerji-a-s"},
    "ODAS": {"name": "Odaş Elektrik Üretim Sanayi A.Ş.", "sector": "Elektrik Üretim", "slug": "1136-odas-elektrik-uretim-a-s"},
    "ZOREN": {"name": "Zorlu Enerji Elektrik Üretim A.Ş.", "sector": "Elektrik Üretim", "slug": "1137-zorlu-enerji-elektrik-a-s"},
    "ENJSA": {"name": "Enerjisa Enerji A.Ş.", "sector": "Elektrik Dağıtım", "slug": "2101-enerjisa-enerji-a-s"},
    "AKSEN": {"name": "Aksa Enerji Üretim A.Ş.", "sector": "Elektrik Üretim", "slug": "1138-aksa-enerji-uretim-a-s"},
    "ALARK": {"name": "Alarko Holding A.Ş.", "sector": "Holding & Enerji", "slug": "1139-alarko-holding-a-s"},
    "CANTE": {"name": "Çan2 Termik A.Ş.", "sector": "Termik Enerji", "slug": "2506-can2-termik-a-s"},
    "AYDEM": {"name": "Aydem Yenilenebilir Enerji A.Ş.", "sector": "Yenilenebilir Enerji", "slug": "2507-aydem-enerji-a-s"},

    # Demir Çelik & Ağır Sanayi
    "EREGL": {"name": "Ereğli Demir ve Çelik Fabrikaları T.A.Ş.", "sector": "Demir Çelik", "slug": "1109-eregli-demir-ve-celik-fabrikalari-t-a-s"},
    "KRDMD": {"name": "Kardemir Karabük Demir Çelik Sanayi D", "sector": "Demir Çelik", "slug": "1140-kardemir-karabuk-demir-celik-a-s"},
    "KCAER": {"name": "Kocaer Çelik Sanayi ve Ticaret A.Ş.", "sector": "Çelik Profil", "slug": "2508-kocaer-celik-a-s"},
    "BRSAN": {"name": "Borusan Birleşik Boru Fabrikaları Sanayi", "sector": "Boru Sanayi", "slug": "1141-borusan-boru-sanayi-a-s"},

    # Savunma, Teknoloji & Telekomünikasyon
    "ASELS": {"name": "Aselsan Elektronik Sanayi ve Ticaret A.Ş.", "sector": "Savunma & Teknoloji", "slug": "1002-aselsan-elektronik-sanayi-ve-ticaret-a-s"},
    "MIATK": {"name": "Mia Teknoloji A.Ş.", "sector": "Bilişim & Yazılım", "slug": "2509-mia-teknoloji-a-s"},
    "REEDR": {"name": "Reeder Teknoloji Sanayi ve Ticaret A.Ş.", "sector": "Tüketici Elektroniği", "slug": "2510-reeder-teknoloji-a-s"},
    "SDTTR": {"name": "SDT Uzay ve Savunma Teknolojileri A.Ş.", "sector": "Savunma Teknolojisi", "slug": "2511-sdt-uzay-savunma-a-s"},
    "LOGO": {"name": "Logo Yazılım Sanayi ve Ticaret A.Ş.", "sector": "Kurumsal Yazılım", "slug": "1142-logo-yazilim-a-s"},
    "KFEIN": {"name": "Kafein Yazılım Hizmetleri Ticaret A.Ş.", "sector": "Yazılım & Danışmanlık", "slug": "2512-kafein-yazilim-a-s"},
    "TCELL": {"name": "Turkcell İletişim Hizmetleri A.Ş.", "sector": "Telekomünikasyon", "slug": "1117-turkcell-iletisim-hizmetleri-a-s"},
    "TTKOM": {"name": "Türk Telekomünikasyon A.Ş.", "sector": "Telekomünikasyon", "slug": "1118-turk-telekomunikasyon-a-s"},

    # Perakende, Gıda & İçecek
    "BIMAS": {"name": "BİM Birleşik Mağazalar A.Ş.", "sector": "Perakende Market", "slug": "1004-bim-birlesik-magazalar-a-s"},
    "MGROS": {"name": "Migros Ticaret A.Ş.", "sector": "Perakende Market", "slug": "1126-migros-ticaret-a-s"},
    "SOKM": {"name": "Şok Marketler Ticaret A.Ş.", "sector": "Perakende Market", "slug": "1125-sok-marketler-ticaret-a-s"},
    "CCOLA": {"name": "Coca-Cola İçecek A.Ş.", "sector": "İçecek Sanayi", "slug": "1143-coca-cola-icecek-a-s"},
    "AEFES": {"name": "Anadolu Efes Biracılık ve Malt Sanayii", "sector": "İçecek Sanayi", "slug": "1144-anadolu-efes-biracilik-a-s"},
    "ULKER": {"name": "Ülker Bisküvi Sanayi A.Ş.", "sector": "Gıda Sanayi", "slug": "1145-ulker-biskuvi-sanayi-a-s"},
    "TABGD": {"name": "TAB Gıda Sanayi ve Ticaret A.Ş.", "sector": "Restoran & Hızlı Servis", "slug": "2513-tab-gida-a-s"},
    "EBEBK": {"name": "Ebebek Mağazacılık A.Ş.", "sector": "Bebek & Anne Perakende", "slug": "2514-ebebek-magazacilik-a-s"},

    # Otomotiv & Dayanıklı Tüketim
    "FROTO": {"name": "Ford Otomotiv Sanayi A.Ş.", "sector": "Otomotiv", "slug": "1110-ford-otomotiv-sanayi-a-s"},
    "TOASO": {"name": "Tofaş Türk Otomobil Fabrikası A.Ş.", "sector": "Otomotiv", "slug": "1122-tofas-turk-otomobil-fabrikasi-a-s"},
    "TTRAK": {"name": "Türk Traktör ve Ziraat Makineleri A.Ş.", "sector": "Traktör & Tarım", "slug": "1146-turk-traktor-a-s"},
    "DOAS": {"name": "Doğuş Otomotiv Servis ve Ticaret A.Ş.", "sector": "Oto Dağıtım & İthalat", "slug": "1147-dogus-otomotiv-a-s"},
    "OTKAR": {"name": "Otokar Otomotiv ve Savunma Sanayi A.Ş.", "sector": "Savunma Araçları & Otobüs", "slug": "1148-otokar-otomotiv-a-s"},
    "ARCLK": {"name": "Arçelik A.Ş.", "sector": "Beyaz Eşya & Tüketim", "slug": "1120-arcelik-a-s"},
    "VESTL": {"name": "Vestel Elektronik Sanayi ve Ticaret A.Ş.", "sector": "Elektronik & Ekran", "slug": "1121-vestel-elektronik-a-s"},
    "VESBE": {"name": "Vestel Beyaz Eşya Sanayi ve Ticaret A.Ş.", "sector": "Beyaz Eşya", "slug": "1149-vestel-beyaz-esya-a-s"},

    # Holdingler & Yatırım
    "KCHOL": {"name": "Koç Holding A.Ş.", "sector": "Holding", "slug": "1113-koc-holding-a-s"},
    "SAHOL": {"name": "Hacı Ömer Sabancı Holding A.Ş.", "sector": "Holding", "slug": "1114-haci-omer-sabanci-holding-a-s"},
    "DOHOL": {"name": "Doğan Şirketler Grubu Holding A.Ş.", "sector": "Holding", "slug": "1150-dogan-holding-a-s"},
    "AGHOL": {"name": "AG Anadolu Grubu Holding A.Ş.", "sector": "Holding", "slug": "1151-ag-anadolu-grubu-holding-a-s"},
    "GSDHO": {"name": "GSD Holding A.Ş.", "sector": "Holding & Denizcilik", "slug": "1152-gsd-holding-a-s"},
    "BERA": {"name": "Bera Holding A.Ş.", "sector": "Holding & Kağıt", "slug": "1153-bera-holding-a-s"},
    "TKFEN": {"name": "Tekfen Holding A.Ş.", "sector": "Holding & Taahhüt", "slug": "1154-tekfen-holding-a-s"},

    # Cam, Çimento & Yapı Malzemeleri
    "SISE": {"name": "Türkiye Şişe ve Cam Fabrikaları A.Ş.", "sector": "Cam & Sanayi", "slug": "1108-turkiye-sise-ve-cam-fabrikalari-a-s"},
    "OYAKC": {"name": "Oyak Çimento Fabrikaları A.Ş.", "sector": "Çimento Sanayi", "slug": "1155-oyak-cimento-a-s"},
    "CIMSA": {"name": "Çimsa Çimento Sanayi ve Ticaret A.Ş.", "sector": "Beyaz Çimento", "slug": "1156-cimsa-cimento-a-s"},
    "BUCIM": {"name": "Bursa Çimento Fabrikası A.Ş.", "sector": "Çimento Sanayi", "slug": "1157-bursa-cimento-a-s"},
    "NUHCM": {"name": "Nuh Çimento Sanayi A.Ş.", "sector": "Çimento Sanayi", "slug": "1158-nuh-cimento-a-s"},
    "BSOKE": {"name": "Batısöke Söke Çimento Sanayii T.A.Ş.", "sector": "Çimento Sanayi", "slug": "1159-batisoke-cimento-a-s"},

    # Kimya, Gübre, Polyester & Plastik
    "SASA": {"name": "SASA Polyester Sanayi A.Ş.", "sector": "Polyester & Elyaf", "slug": "1160-sasa-polyester-a-s"},
    "HEKTS": {"name": "Hektaş Ticaret T.A.Ş.", "sector": "Tarım & Gübre", "slug": "1161-hektas-ticaret-t-a-s"},
    "GUBRF": {"name": "Gübre Fabrikaları T.A.Ş.", "sector": "Kimyevi Gübre", "slug": "1162-gubre-fabrikalari-t-a-s"},
    "KORDS": {"name": "Kordsa Teknik Tekstil A.Ş.", "sector": "Teknik Tekstil & Kompozit", "slug": "1163-kordsa-teknik-tekstil-a-s"},
    "KONTR": {"name": "Kontrolmatik Teknoloji Enerji ve Mühendislik", "sector": "Enerji & Batarya", "slug": "2515-kontrolmatik-teknoloji-a-s"},
    "GESAN": {"name": "Girişim Elektrik Sanayi Taahhüt ve Ticaret", "sector": "Elektrik Santralleri", "slug": "2516-girisim-elektrik-a-s"},
    "ALFAS": {"name": "Alfa Solar Enerji Sanayi ve Ticaret A.Ş.", "sector": "Fotovoltaik Panel", "slug": "2517-alfa-solar-enerji-a-s"},
    "YEOTK": {"name": "YEO Teknoloji Enerji ve Endüstri A.Ş.", "sector": "Otomasyon & Yeşil Enerji", "slug": "2518-yeo-teknoloji-a-s"},

    # Madencilik & Kıymetli Madenler
    "KOZAL": {"name": "Koza Altın İşletmeleri A.Ş.", "sector": "Altın Madenciliği", "slug": "1123-koza-altin-isletmeleri-a-s"},
    "KOZAA": {"name": "Koza Anadolu Metal Madencilik İşletmeleri", "sector": "Metal Madenciliği", "slug": "1164-koza-anadolu-madencilik-a-s"},
    "IPEKE": {"name": "İpek Doğal Enerji Kaynakları Araştırma", "sector": "Petrol Arama & Madencilik", "slug": "1165-ipek-dogal-enerji-a-s"},

    # Sağlık, İlaç & Hizmet
    "MPARK": {"name": "MLP Sağlık Hizmetleri A.Ş. (Medical Park)", "sector": "Özel Hastane İşletmeciliği", "slug": "2519-mlp-saglik-hizmetleri-a-s"},
    "GENIL": {"name": "Gen İlaç ve Sağlık Ürünleri Sanayi A.Ş.", "sector": "İlaç & Biyoteknoloji", "slug": "2520-gen-ilac-a-s"},
    "SELEC": {"name": "Selçuk Ecza Deposu Ticaret ve Sanayi A.Ş.", "sector": "İlaç Dağıtım", "slug": "1166-selcuk-ecza-deposu-a-s"},
    "ECZYT": {"name": "Eczacıbaşı Yatırım Holding Ortaklığı A.Ş.", "sector": "Yatırım Holding", "slug": "1167-eczacibasi-yatirim-a-s"},

    # Gayrimenkul Yatırım Ortaklığı (GYO) & Sigorta
    "EKGYO": {"name": "Emlak Konut Gayrimenkul Yatırım Ortaklığı", "sector": "GYO", "slug": "1124-emlak-konut-gyo-a-s"},
    "ISGYO": {"name": "İş Gayrimenkul Yatırım Ortaklığı A.Ş.", "sector": "GYO", "slug": "1168-is-gyo-a-s"},
    "TRGYO": {"name": "Torunlar Gayrimenkul Yatırım Ortaklığı", "sector": "GYO", "slug": "1169-torunlar-gyo-a-s"},
    "SNGYO": {"name": "Sinpaş Gayrimenkul Yatırım Ortaklığı A.Ş.", "sector": "GYO", "slug": "1170-sinpas-gyo-a-s"},
    "KLGYO": {"name": "Kiler Gayrimenkul Yatırım Ortaklığı A.Ş.", "sector": "GYO", "slug": "1171-kiler-gyo-a-s"},
    "AGESA": {"name": "Agesa Hayat ve Emeklilik A.Ş.", "sector": "Bireysel Emeklilik", "slug": "2521-agesa-hayat-emeklilik-a-s"},
    "ANSGR": {"name": "Anadolu Anonim Türk Sigorta Şirketi", "sector": "Elementer Sigorta", "slug": "1172-anadolu-sigorta-a-s"},
    "TURSG": {"name": "Türkiye Sigorta A.Ş.", "sector": "Elementer Sigorta", "slug": "2522-turkiye-sigorta-a-s"},

    # İlaç, Otomotiv Yan Sanayi, Gıda & Diğer Sanayi
    "ECILC": {"name": "Eczacıbaşı İlaç Sanayi ve Finansal Yatırımlar A.Ş.", "sector": "İlaç & Sağlık", "slug": "1173-eczacibasi-ilac-a-s"},
    "EGEEN": {"name": "Ege Endüstri ve Ticaret A.Ş.", "sector": "Otomotiv Yan Sanayi", "slug": "1174-ege-endustri-a-s"},
    "KONYA": {"name": "Konya Çimento Sanayii A.Ş.", "sector": "Çimento Sanayi", "slug": "1175-konya-cimento-a-s"},
    "BFREN": {"name": "Bosch Fren Sistemleri Sanayi ve Ticaret A.Ş.", "sector": "Oto Parça & Fren", "slug": "1176-bosch-fren-a-s"},
    "BIZIM": {"name": "Bizim Toptan Satış Mağazaları A.Ş.", "sector": "Toptan Perakende", "slug": "1177-bizim-toptan-a-s"},
    "AGROT": {"name": "Agrotech Yüksek Teknoloji ve Yatırım A.Ş.", "sector": "Tarım & Bilişim", "slug": "2523-agrotech-a-s"},
    "GOLTS": {"name": "Göltaş Göller Bölgesi Çimento Sanayi A.Ş.", "sector": "Çimento Sanayi", "slug": "1178-goltas-cimento-a-s"},
    "PAPIL": {"name": "Papilon Savunma Güvenlik Sistemleri A.Ş.", "sector": "Savunma Bilişim", "slug": "2524-papilon-savunma-a-s"},
    "TUKAS": {"name": "Tukaş Gıda Sanayi ve Ticaret A.Ş.", "sector": "Gıda & Konserve", "slug": "1179-tukas-gida-a-s"},
}

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

KAP_API_HEADERS = {
    "User-Agent": DEFAULT_HEADERS["User-Agent"],
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Origin": "https://www.kap.org.tr",
    "Referer": "https://www.kap.org.tr/tr/",
}

_NON_PDF_EXTS = (".xlsx", ".xls", ".docx", ".doc", ".zip", ".rar", ".csv", ".xml", ".htm", ".html")
_ENGLISH_HINTS = ("english", "_en.", "-en.", "_en_", "annual_report", "financial_statement", "independent_auditor", "consolidated_financial")


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_pdf_openable_and_eof(pdf_path: Path, min_size_kb: int = 10) -> Tuple[bool, str]:
    """PDF dosyasının boyut, %PDF, %%EOF ve pypdfium2 ile açılabilirlik bütünlüğünü doğrular."""
    if not pdf_path.exists():
        return False, "missing"
    size_bytes = pdf_path.stat().st_size
    if size_bytes < min_size_kb * 1024:
        return False, f"too_small({size_bytes / 1024:.1f}KB)"

    with open(pdf_path, "rb") as f:
        head = f.read(1024)
        f.seek(max(0, size_bytes - 4096))
        tail = f.read(4096)

    if b"%PDF" not in head:
        return False, "missing_pdf_magic"
    if b"%%EOF" not in tail:
        return False, "truncated_missing_eof"

    try:
        import pypdfium2 as pdfium
        from src.ai.rag.parser import _PDFIUM_PARSE_LOCK
        with _PDFIUM_PARSE_LOCK:
            doc = pdfium.PdfDocument(str(pdf_path))
            page_count = len(doc)
            doc.close()
        if page_count < 1:
            return False, "zero_pages"
    except Exception as exc:
        return False, f"pypdfium2_error:{exc}"

    return True, "ok"


def download_pdf_atomically(
    url: str,
    save_path: Path,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 45,
    min_size_kb: int = 10,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
) -> bool:
    """
    PDF dosyasını önce `.part` geçici dosyasına indirir, KAP Java header'ını (0xACED) temizler,
    %PDF + %%EOF + pypdfium2 açılabilirlik doğrulamasını geçtikten sonra atomik rename ile kaydeder.
    Yarım/bozuk PDF dosyalarının diskte kalmasını kesin olarak önler.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = save_path.with_suffix(save_path.suffix + ".part")
    req_headers = headers or DEFAULT_HEADERS
    http = session or requests

    for attempt in range(max_retries):
        try:
            if "kap.org.tr" in url:
                _kap_polite_wait()
            response = http.get(url, headers=req_headers, stream=True, timeout=timeout)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                cool_s = float(retry_after) if (retry_after and retry_after.isdigit()) else 65.0
                if "api/file/download/" in url and attempt >= 1:
                    return False
                print(f"[KAP Downloader] HTTP 429 algılandı — WAF penceresi sıfırlanıyor ({cool_s:.0f}s bekleniyor)...")
                _kap_trigger_429_cooldown(cool_s)
                time.sleep(min(cool_s, 70.0))
                continue
            if response.status_code in (500, 502, 503, 504):
                wait_s = (2 ** attempt) + random.uniform(0.5, 1.5)
                time.sleep(min(wait_s, 15.0))
                continue
            if response.status_code != 200:
                logger.debug(f"[KAP Downloader] İndirme başarısız ({response.status_code}): {url}")
                return False

            ctype = (response.headers.get("Content-Type") or "").lower()
            cdisp = (response.headers.get("Content-Disposition") or "").lower()
            if any(ext in cdisp for ext in _NON_PDF_EXTS) or any(m in ctype for m in ("spreadsheet", "excel", "wordprocessing", "zip", "text/html")):
                logger.debug(f"[KAP Downloader] PDF olmayan ek atlandı ({ctype} / {cdisp}): {url}")
                return False

            with open(part_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        f.write(chunk)

            # İlk 512 byte içinde KAP Java Serialization başlığı varsa temizle
            with open(part_path, "rb") as f:
                header_sample = f.read(512)
            pdf_offset = header_sample.find(b"%PDF")
            if pdf_offset == -1:
                part_path.unlink(missing_ok=True)
                return False
            if pdf_offset > 0:
                full_bytes = part_path.read_bytes()
                part_path.write_bytes(full_bytes[pdf_offset:])

            ok, reason = _verify_pdf_openable_and_eof(part_path, min_size_kb=min_size_kb)
            if not ok:
                logger.debug(f"[KAP Downloader] PDF doğrulama başarısız ({reason}): {save_path.name}")
                part_path.unlink(missing_ok=True)
                return False

            os.replace(part_path, save_path)
            size_mb = save_path.stat().st_size / (1024 * 1024)
            logger.info(f"[KAP Downloader] Atomik indirildi: {save_path.name} ({size_mb:.2f} MB)")
            return True

        except Exception as exc:
            part_path.unlink(missing_ok=True)
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) + random.uniform(0.3, 1.0))
            else:
                logger.debug(f"[KAP Downloader] Hata ({url}): {exc}")
                return False

    part_path.unlink(missing_ok=True)
    return False


def download_pdf_from_url(
    url: str,
    save_path: Path,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 30,
    min_size_kb: int = 10,
) -> bool:
    """Geriye dönük uyumlu PDF indirme sarmalayıcısı (atomik doğrulamalı)."""
    return download_pdf_atomically(
        url=url,
        save_path=save_path,
        headers=headers,
        timeout=timeout,
        min_size_kb=min_size_kb,
    )


def resolve_kap_turkish_pdf_candidates(
    disclosure_id: str,
    session: Optional[requests.Session] = None,
    timeout: int = 15,
    prefer_bildirim_pdf: bool = False,
    skip_head: bool = False,
) -> List[str]:
    """
    KAP bildirimindeki tüm indirilebilir PDF adaylarını öncelik sırasıyla döner:
    - `prefer_bildirim_pdf=True` (Finansal Rapor): Doğrudan KAP XBRL sunucu PDF'ini (`api/BildirimPdf/{id}`)
      ilk sıraya alır (0 ek istek, 0 WAF 429, %100 temiz UTF-8 Bilanço/Gelir/Nakit Akış tabloları).
    - `prefer_bildirim_pdf=False` (Faaliyet Raporu): Türkçe ek PDF'leri önce, `BildirimPdf` yedeğini sonra döner.
    """
    clean_id = re.sub(r"[^\d]", "", str(disclosure_id or ""))
    if not clean_id:
        return []

    http = session or requests
    tr_pdfs: List[str] = []
    en_pdfs: List[str] = []
    fallback_pdf = f"https://www.kap.org.tr/tr/api/BildirimPdf/{clean_id}"

    if prefer_bildirim_pdf:
        return [fallback_pdf]

    try:
        page_url = f"https://www.kap.org.tr/tr/Bildirim/{clean_id}"
        resp = http.get(page_url, headers=DEFAULT_HEADERS, timeout=timeout)
        if resp.status_code == 200:
            raw_links = re.findall(r'api/file/download/[a-zA-Z0-9]+', resp.text)
            unique_links = list(dict.fromkeys(raw_links))
            for rel_link in unique_links[:4]:
                full_url = f"https://www.kap.org.tr/tr/{rel_link}"
                if skip_head:
                    tr_pdfs.append(full_url)
                    continue
                try:
                    h_resp = http.head(full_url, headers=DEFAULT_HEADERS, timeout=10, allow_redirects=True)
                    ctype = (h_resp.headers.get("Content-Type") or "").lower()
                    cdisp = (h_resp.headers.get("Content-Disposition") or "").lower()
                    if any(ext in cdisp for ext in _NON_PDF_EXTS) or any(m in ctype for m in ("spreadsheet", "excel", "wordprocessing", "zip", "text/html")):
                        continue
                    if any(eh in cdisp for eh in _ENGLISH_HINTS):
                        en_pdfs.append(full_url)
                    else:
                        tr_pdfs.append(full_url)
                except Exception:
                    tr_pdfs.append(full_url)
    except Exception as exc:
        logger.debug(f"[KAP Downloader] Bildirim ekleri çözülemedi ({clean_id}): {exc}")

    # Öncelik: TR ekler -> Sunucu UTF-8 BildirimPdf -> EN ekler
    ordered = tr_pdfs + [fallback_pdf] + en_pdfs
    return list(dict.fromkeys(ordered))


def _build_default_discovery_windows(fiscal_years: Sequence[int]) -> List[Tuple[str, str]]:
    """
    2024-2026 bilanço sezonlarını ve en güncel ara dönemleri 28'er günlük KAP API
    pencereleriyle kapsar (her pencere tek API çağrısıyla tüm BIST şirketlerini döner).
    """
    windows: List[Tuple[str, str]] = []
    min_y = min(fiscal_years) if fiscal_years else 2024
    max_y = max(fiscal_years) if fiscal_years else 2026

    # Yıllık bilanço yayın dönemleri (FY Y raporları genelde Y+1 Şubat-Mayıs arasında yayınlanır)
    for fy in range(min_y, max_y + 1):
        pub_y = fy + 1
        if pub_y <= datetime.now().year + 1:
            windows.extend([
                (f"01.02.{pub_y}", f"28.02.{pub_y}"),
                (f"01.03.{pub_y}", f"28.03.{pub_y}"),
                (f"29.03.{pub_y}", f"25.04.{pub_y}"),
                (f"26.04.{pub_y}", f"20.05.{pub_y}"),
            ])

    # Ara dönem (3A/6A/9A) yayın pencereleri: en güncel yıl için Mayıs, Ağustos, Ekim-Kasım
    latest_y = min(max_y, datetime.now().year)
    windows.extend([
        (f"21.04.{latest_y}", f"18.05.{latest_y}"),
        (f"01.08.{latest_y}", f"28.08.{latest_y}"),
        (f"20.10.{latest_y}", f"16.11.{latest_y}"),
    ])

    # Bugünden geriye son 28 gün (her zaman en taze çeyrek/düzeltmeleri yakala)
    today = datetime.now()
    # Eğer sistem saati geleceğe kaymışsa veya güncel ise yine de son 28 günü ekle
    w_start = (today - timedelta(days=27)).strftime("%d.%m.%Y")
    w_end = today.strftime("%d.%m.%Y")
    windows.append((w_start, w_end))

    # Gelecek tarihli boş pencereleri filtrele ve tekilleştir
    seen = set()
    valid_windows: List[Tuple[str, str]] = []
    for s_str, e_str in windows:
        try:
            s_dt = datetime.strptime(s_str, "%d.%m.%Y")
            if s_dt > today + timedelta(days=1):
                continue
            key = (s_str, e_str)
            if key not in seen:
                seen.add(key)
                valid_windows.append(key)
        except ValueError:
            continue
    return valid_windows


def _classify_fr_disclosure(basic: Dict[str, Any]) -> Optional[str]:
    """KAP FR bildirimini 'finansal' veya 'faaliyet' olarak sınıflandırır; Sorumluluk Beyanını eler."""
    if basic.get("isBlocked"):
        return None
    cls = (basic.get("disclosureClass") or "").upper().strip()
    if cls != "FR":
        return None
    title_l = (basic.get("title") or "").replace("İ", "i").lower()
    if "sorumluluk beyan" in title_l:
        return None
    if "faaliyet raporu" in title_l:
        return "faaliyet"
    if "finansal rapor" in title_l:
        return "finansal"
    return None


def _is_consolidated_disclosure(basic: Dict[str, Any], detail: Dict[str, Any]) -> bool:
    """Bildirimin Konsolide olup olmadığını tespit eder (Solo/Bireysel yerine Konsolide önceliği için)."""
    blob = " ".join([
        str(basic.get("title") or ""),
        str(basic.get("summary") or ""),
        str(detail.get("ftNiteligi") or ""),
    ]).replace("İ", "i").lower()
    if "solo" in blob or "konsolide olmayan" in blob or "bireysel" in blob:
        return False
    if "konsolide" in blob:
        return True
    # Belirtilmemişse nötr/varsayılan True (BIST Finansal Rapor başlıkları çoğu zaman konsolidedir)
    return True


def discover_bist_financial_disclosures(
    tickers: Optional[Sequence[str]] = None,
    fiscal_years: Sequence[int] = (2024, 2025, 2026),
    include_latest_interim: bool = True,
    windows: Optional[List[Tuple[str, str]]] = None,
    session: Optional[requests.Session] = None,
    timeout: int = 20,
) -> List[Dict[str, Any]]:
    """
    Resmi KAP API (POST /tr/api/disclosure/list/main) üzerinden BIST şirketlerinin
    en güncel yıllık (12A) ve ara dönem Finansal & Faaliyet Raporlarını otomatik keşfeder.
    - Gerçek mali yılı (`disclosureBasic.year`) ve dönemi (`donem`) okur (publishDate tuzağı yok).
    - Aynı dönem için `Konsolide > Solo`, `Düzeltme > İlk` ve en yüksek `disclosureIndex` önceliği uygular.
    - Bankalara `BDDK`, diğerlerine `TMS29` muhasebe standardı etiketi basar.
    """
    from src.core.network import KAP_API_BREAKER

    target_tickers = {t.upper().strip() for t in (tickers or BIST_100_COMPANIES.keys())}
    target_years = {int(y) for y in fiscal_years}
    scan_windows = windows or _build_default_discovery_windows(fiscal_years)

    http = session or requests.Session()
    # (ticker, fiscal_year, donem, doc_type) -> en iyi aday (score_tuple, record)
    best_by_slot: Dict[Tuple[str, int, int, str], Tuple[Tuple[int, int, int], Dict[str, Any]]] = {}

    for idx_w, (from_d, to_d) in enumerate(scan_windows):
        if KAP_API_BREAKER.state == "OPEN":
            logger.warning("[KAP Discovery] KAP devre kesicisi açık; pencere taraması durduruldu.")
            break
        try:
            def _fetch_window(_fd=from_d, _td=to_d):
                r = http.post(
                    KAP_MAIN_DISCLOSURE_API,
                    headers=KAP_API_HEADERS,
                    json={"fromDate": _fd, "toDate": _td, "memberTypes": ["IGS"]},
                    timeout=timeout,
                )
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return r.json()

            items, _src_tag = KAP_API_BREAKER.call_with_fallback(
                cache_key=f"kap_fr_window:{from_d}:{to_d}",
                fetcher=_fetch_window,
                fallback_fn=lambda: [],
                ttl_seconds=600.0 if session is None else 0.0,
            )
            if not isinstance(items, list):
                continue

            for item in items:
                basic = item.get("disclosureBasic") or {}
                detail = item.get("disclosureDetail") or {}
                doc_type = _classify_fr_disclosure(basic)
                if not doc_type:
                    continue

                raw_year = basic.get("year")
                raw_donem = basic.get("donem")
                if raw_year is None or raw_donem is None:
                    continue
                try:
                    fy = int(raw_year)
                    donem = int(raw_donem)
                except (TypeError, ValueError):
                    continue
                if fy not in target_years or donem not in DONEM_TO_PERIOD:
                    continue

                stock_codes = [c.strip().upper() for c in str(basic.get("stockCode") or "").split(",") if c.strip()]
                matched_tickers = [c for c in stock_codes if c in target_tickers]
                if not matched_tickers:
                    continue

                disc_idx = int(basic.get("disclosureIndex") or 0)
                if disc_idx <= 0:
                    continue
                is_cons = _is_consolidated_disclosure(basic, detail)
                is_restated = bool(basic.get("isChanged")) or ("düzeltme" in str(basic.get("title") or "").lower())
                score_tuple = (1 if is_cons else 0, 1 if is_restated else 0, disc_idx)

                for sym in matched_tickers:
                    slot = (sym, fy, donem, doc_type)
                    rec = {
                        "ticker": sym,
                        "company": BIST_100_COMPANIES.get(sym, {}).get("name", sym),
                        "disclosure_index": disc_idx,
                        "publish_date": str(basic.get("publishDate") or ""),
                        "fiscal_year": fy,
                        "donem": donem,
                        "period": DONEM_TO_PERIOD[donem],
                        "doc_type": doc_type,
                        "is_consolidated": is_cons,
                        "is_restated": is_restated,
                        "accounting_standard": get_accounting_standard(sym, fy),
                        "title": str(basic.get("title") or ""),
                        "summary": str(basic.get("summary") or ""),
                        "attachment_count": int(basic.get("attachmentCount") or 0),
                        "kap_url": f"https://www.kap.org.tr/tr/Bildirim/{disc_idx}",
                    }
                    prev = best_by_slot.get(slot)
                    if prev is None or score_tuple > prev[0]:
                        best_by_slot[slot] = (score_tuple, rec)

            if idx_w < len(scan_windows) - 1:
                time.sleep(0.25)
        except Exception as exc:
            logger.debug(f"[KAP Discovery] Pencere hatası ({from_d}–{to_d}): {exc}")

    # Seçim politikası: Her (ticker, doc_type) için TÜM yıllık (donem==4) raporlar + opsiyonel EN GÜNCEL ara dönem (donem 1..3)
    selected: List[Dict[str, Any]] = []
    latest_interim_by_key: Dict[Tuple[str, str], Tuple[Tuple[int, int, int], Dict[str, Any]]] = {}

    for (_sym, fy, donem, doc_type), (_sc, rec) in best_by_slot.items():
        if donem == 4:
            selected.append(rec)
        elif include_latest_interim:
            ik = (rec["ticker"], doc_type)
            i_rank = (fy, donem, rec["disclosure_index"])
            prev_i = latest_interim_by_key.get(ik)
            if prev_i is None or i_rank > prev_i[0]:
                latest_interim_by_key[ik] = (i_rank, rec)

    for _ik, (_rank, rec) in latest_interim_by_key.items():
        selected.append(rec)

    selected.sort(key=lambda r: (r["ticker"], -r["fiscal_year"], -r["donem"], r["doc_type"]))
    return selected


def resolve_kap_pdf_url(url_or_id: str) -> Optional[str]:
    """
    KAP bildirim ID'si veya URL'sinden doğrudan indirilebilir PDF bağlantısını çözer.
    Desteklenen formatlar:
    - 1410649 (Doğrudan Bildirim ID)
    - https://www.kap.org.tr/tr/Bildirim/1410649
    - https://www.kap.org.tr/tr/api/BildirimPdf/1410649
    - https://www.kap.org.tr/tr/api/file/download/...
    - Herhangi bir doğrudan .pdf bağlantısı
    """
    clean_target = url_or_id.strip()
    
    # Doğrudan PDF dosyası
    if clean_target.lower().endswith(".pdf"):
        return clean_target

    # file/download URL'si
    if "api/file/download/" in clean_target:
        return clean_target

    # Bildirim ID'sini yakala
    disclosure_id_match = re.search(r"(?:Bildirim(?:Pdf)?/|/tr/Bildirim/)(\d+)", clean_target)
    if not disclosure_id_match and clean_target.isdigit():
        disclosure_id = clean_target
    elif disclosure_id_match:
        disclosure_id = disclosure_id_match.group(1)
    else:
        disclosure_id = None

    if not disclosure_id:
        return clean_target

    # KAP bildirim sayfasını sorgulayarak ekli asıl faaliyet raporu PDF dosyasını ara
    disclosure_page_url = f"https://www.kap.org.tr/tr/Bildirim/{disclosure_id}"
    try:
        resp = requests.get(disclosure_page_url, headers=DEFAULT_HEADERS, timeout=15)
        if resp.status_code == 200:
            # Ekli dosya bağlantısı (api/file/download/...)
            file_match = re.search(r'href=[\'"]([^\'"]*api/file/download/[a-zA-Z0-9]+)[\'"]', resp.text)
            if file_match:
                found_url = file_match.group(1)
                if not found_url.startswith("http"):
                    found_url = "https://www.kap.org.tr" + found_url
                return found_url
    except Exception as e:
        print(f"[KAP Downloader] Bildirim sayfası ayrıştırılamadı ({disclosure_page_url}): {e}")

    # Ek dosya bulunamazsa standart KAP resmi bildirim PDF'ine yönlendir
    return f"https://www.kap.org.tr/tr/api/BildirimPdf/{disclosure_id}"


def download_kap_disclosure_pdf(disclosure_id: str, save_path: Path) -> bool:
    """
    KAP bildirim ID'si (disclosureIndex) üzerinden resmi PDF'i indirir.
    URL Formatı: https://www.kap.org.tr/tr/api/BildirimPdf/{disclosure_id}
    """
    url = resolve_kap_pdf_url(disclosure_id)
    if not url:
        return False
    return download_pdf_from_url(url, save_path)


def download_company_annual_report(
    ticker: str,
    year: int,
    doc_type: str = "faaliyet",
    output_dir: Optional[Path] = None,
    custom_url: Optional[str] = None
) -> Optional[Path]:
    """
    Belirli bir BIST şirketi ve yıl için faaliyet raporu veya finansal tablo indirir.
    Eğer custom_url verilmişse doğrudan oradan indirir, verilmemişse şirketin KAP bildirim
    bağlantılarını hedefler.
    """
    ticker = ticker.upper()
    comp_info = BIST_100_COMPANIES.get(ticker, {"name": ticker, "sector": "Genel"})
    
    if output_dir is None:
        from src.core.config import DATA_DIR
        output_dir = DATA_DIR / str(year)
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    type_suffix = "Faaliyet_Raporu" if doc_type == "faaliyet" else "Konsolide_Finansal_Tablolar"
    file_name = f"{ticker}_{year}_{type_suffix}.pdf"
    target_path = output_dir / file_name

    if target_path.exists():
        print(f"[KAP Downloader] Dosya zaten mevcut: {target_path}")
        return target_path

    if custom_url:
        resolved_url = resolve_kap_pdf_url(custom_url) or custom_url
        success = download_pdf_from_url(resolved_url, target_path)
        return target_path if success else None

    # Otomatik KAP API keşfi ile en güncel raporu bul ve atomik indir
    discovered = discover_bist_financial_disclosures(
        tickers=[ticker],
        fiscal_years=(year, year - 1) if year >= 2024 else (year,),
        include_latest_interim=True,
    )
    matching = [d for d in discovered if d["doc_type"] == doc_type] or discovered
    if not matching:
        logger.warning(f"[KAP Downloader] {ticker} ({comp_info['name']}) için {year} yılında KAP bildirimi bulunamadı.")
        return None

    best = matching[0]
    disc_id = str(best["disclosure_index"])
    named_path = output_dir / f"{ticker}_{best['fiscal_year']}_{best['period']}_{type_suffix}_{disc_id}.pdf"
    if named_path.exists():
        return named_path

    candidates = resolve_kap_turkish_pdf_candidates(disc_id)
    for cand_url in candidates:
        if download_pdf_atomically(cand_url, named_path):
            return named_path
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KAP ve BIST 100 Rapor İndirici")
    parser.add_argument("--ticker", type=str, help="Hisse Kodu (Örn: AKBNK, THYAO, TUPRS, EREGL)", default="AKBNK")
    parser.add_argument("--year", type=int, help="Yıl (2020-2026)", default=2026)
    parser.add_argument("--type", type=str, choices=["faaliyet", "finansal"], default="faaliyet")
    parser.add_argument("--url", type=str, help="Doğrudan PDF veya KAP BildirimPdf linki", default=None)
    args = parser.parse_args()

    res = download_company_annual_report(args.ticker, args.year, args.type, custom_url=args.url)
    if res:
        print(f"Rapor hazır: {res}")
    else:
        print("İndirme tamamlanamadı veya özel URL belirtilmedi.")
