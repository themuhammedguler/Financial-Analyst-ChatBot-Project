<div align="center">

<img src="assets/chatbot_avatar.png" alt="BIST Finansal Analist Asistanı Logo" width="120" />

# BIST Finansal Analist Asistanı

### [Uygulamaya Git — Canlı Web Terminali (Google Cloud Run)](https://financial-analyst-chatbot-5201579901.europe-west1.run.app/)

[![Cloud Run](https://img.shields.io/badge/Canl%C4%B1%20Uygulama-Google%20Cloud%20Run-C88746?style=for-the-badge&logo=googlecloud&logoColor=white)](https://financial-analyst-chatbot-5201579901.europe-west1.run.app/)
[![Streamlit Backup](https://img.shields.io/badge/Yedek%20Aray%C3%BCz-Streamlit%20Cloud-1A2130?style=for-the-badge&logo=streamlit&logoColor=white)](https://financial-analyst-chatbot-project.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-38BDF8?logo=python&logoColor=white)](https://python.org)
[![Models](https://img.shields.io/badge/LLM-MG%20LLM%20v3.1%20(Qwen3--8B)%20%7C%20Gemini-C88746)](deploy/modal_vllm_server.py)
[![KAP XBRL](https://img.shields.io/badge/KAP%20XBRL-100%2F100%20BIST%20100-5FA885)](data/kap_financials_master.json)
[![Eval Gate](https://img.shields.io/badge/CFA%20Gate-37%2F40%20(92.5%25)-5FA885)](scripts/eval/eval_mg_llm_blue_green.py)
[![CI](https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-230%2B%20Passing-success?logo=pytest&logoColor=white)](tests/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

**Borsa İstanbul (BIST 100) şirketleri ve TEFAS yatırım fonları için geliştirilmiş, resmi KAP XBRL bilançolarını canlı piyasa verileriyle birleştiren kurumsal finansal analiz platformu.**

Kendi eğittiğimiz **MG LLM v3.1** (`Qwen/Qwen3-8B` · Modal Serverless L4) ve **Gemini** hibrit yapay zekâ motoruyla; enflasyon muhasebesi (TMS 29) ile banka (BDDK) kârlarını ayıran, 4'lü bilanço tuzaklarını tarayan ve mobil/PWA uyumlu hızlı karar deneyimi sunar.

[Öne Çıkan Yetenekler](#öne-çıkan-yetenekler-neyi-neden-yaptık) • [MG LLM v3.1 Karnesi](#mg-llm-v31--fine-tuning--bluegreen-terfi-karnesi) • [Sistem Mimarisi](#sistem-mimarisi-dual-target-cloud-run--streamlit-cloud) • [Kurulum](#hızlı-başlangıç--kurulum) • [API Dokümantasyonu](#fastapi-rest-entegrasyon-servisi) • [Diğer Proje olan BIST Trend Forecaster'a Git](https://bist-trend-forecaster.streamlit.app/)

</div>

---

## Öne Çıkan Yetenekler (Neyi, Neden Yaptık?)

- **Hızlı Karar & 4'lü Bilanço Tuzak Radarı:** Yatırımcıların yüzlerce sayfa rapor okumadan saniyeler içinde doğru karar verebilmesi için 100/100 BIST hissesini ve TEFAS fonunu 0–100 analitik güç puanıyla değerlendirir. Değer tuzağını, borç şişirmesini, likidite sıkışmasını ve kâğıt üstü TMS 29 parasal kârını otomatik yakalar; filo/fabrika yatırımı (CAPEX) nedeniyle özkaynağı büyüyen şirketleri haksız yere cezalandırmaz.
- **MG LLM v3.1 & Hibrit KAP RAG Sohbeti:** Genel amaçlı yapay zekâ modellerinin BIST finansal verilerinde rakam uydurma (halüsinasyon) ve TMS 29 / BDDK kavramlarını karıştırma sorununu çözmek için kendi eğittiğimiz **MG LLM v3.1** modelini 100/100 resmi KAP XBRL tabloları, canlı KAP Özel Durum Bildirimleri ve FTS5 + FAISS + BM25 hibrit aramasıyla birleştirir; HTTP SSE üzerinden kesintisiz canlı akış sunar.
- **TradingView Mum Grafiği & Sektörel Altman `Z / Z''`:** Klasik grafiklerde 1 yıllık görünümde yarım kalan `SMA 200` çizgisini arka planda 2 yıllık veriyle kesintisiz çizer ve KAP bildirimlerini fiyat grafiğinin üzerine olay pinleri olarak işler. Sanayi şirketleri ile havacılık/hizmet şirketlerini aynı kalıba sokmamak için sektöre özel `Altman Z''` skorunu, Görsel DuPont Çarpım Ağacını, 3 dönem KAP röntgenini ve tek tıkla 1-Sayfa A4 PDF araştırma raporunu bir arada sunar.
- **TEFAS Stopaj Neti & Birleşik Portföy Risk Masası:** Brüt getirinin yatırımcıyı yanıltmasını önlemek için her TEFAS fonunun stopaj kesintisi sonrası gerçek net getirisini risksiz PPF ve yıllık TÜFE eşikleriyle kıyaslar. BIST hisseleri ile TEFAS fonlarını TL bazlı tek sepette birleştirerek Markowitz Max-Sharpe optimizasyonu, efektif döviz/TL maruziyeti, VaR/CVaR, 4 kriz stres testi ve 7/24 Telegram KAP/Fiyat alarm botu sağlar.
- **Sıfır Gecikmeli Cloud Run Mimarisi, Mobil Uyumluluk & Sanzo Wada Tema Motoru:** Streamlit'in sayfa geçişlerindeki gecikme ve WebSocket kopma sınırlarını aşmak için Google Cloud Run üzerinde **React 19 + TypeScript + Vite** ve **FastAPI** mimarisi kuruldu. Masaüstünde 0 ms anlık geçiş, mobilde alt navigasyon çubuğu ve PWA (*Ana Ekrana Ekle*) desteği sunarken; Japon renk ustası Sanzo Wada'nın *A Dictionary of Color Combinations* eserinden uyarlanan 7 canlı renk paletiyle (`#294`, `#172`, `#145`, `#063`, `#318`, `#089`, `#219`) göz yormayan kurumsal bir arayüz sağlar.

---

## MG LLM v3.1 — Fine-Tuning & Blue/Green Terfi Karnesi

Kendi açık kaynak Türk finansal analist modelimiz **MG LLM v3.1** (`Qwen/Qwen3-8B` + Saf HuggingFace `peft` `bfloat16` + `602` örneklik **%100 Gemma 4** `0-ungrounded` damıtması + `enable_thinking=False`) 40 vakalık sert CFA zorluk sınavını geçerek Modal Serverless L4 üzerinde canlıya alınmıştır:

| Sürüm | Taban Model & Veri | Sınav Seti | Genel Skor | Terim | Sızıntısız | Sayısal Sadakat | Reddetme | Val PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.0` | Qwen2.5-7B (Unsloth, şablon) | 8 Vaka | %37.5 | %100 | %100 | %37.5 | %0 | 1.12 |
| `v2.5` | Qwen2.5-7B (`bfloat16`, `0-ungrounded`) | 8 Vaka | %50.0 | %100 | %100 | %75.0 | %0 | 2.42 |
| `v3.0` | Qwen3-8B (Pure PEFT, 215 örnek) | 8 Vaka | %100.0 | %100 | %100 | %100.0 | %100 | 2.05 |
| **`v3.1 (Canlı)`** | **Qwen3-8B (602 %100 Gemma 4 · 100 BIST)** | **40 Vaka** | **%92.5** | **%100** | **%100** | **%95.0** | **%100** | **2.01** |

<p align="center">
  <img src="assets/mg_llm_v3_architecture.png" alt="MG LLM v3.1 Fine-Tuning ve Modal Serverless L4 Mimarisi" width="100%" />
</p>

---

## Sistem Mimarisi (Dual-Target: Cloud Run + Streamlit Cloud)

```mermaid
flowchart TD
    subgraph DataLayer ["1. 100/100 Canlı Veri & KAP Arşivi"]
        A["100/100 BIST KAP XBRL (2024-2026-9A)"] --> D["Hybrid Context Builder"]
        B["Canlı Yahoo Finance + TCMB EVDS3"] --> D
        C["Canlı KAP Bildirimleri + TEFAS Fonları"] --> D
        E["KAP FTS5 + FAISS + BM25"] --> D
    end

    subgraph RoutingAI ["2. Akıllı Yönlendirme & MG LLM v3.1"]
        U["Yatırımcı Sorusu"] --> R{"RAG Router"}
        R -->|Hibrit Analiz & Rapor| M["MG LLM v3.1 (Modal L4) / Gemini"]
        D --> M
        M --> G["Hallucination & Terminoloji Bekçisi"]
    end

    subgraph ProductOps ["3. Çift Hedefli Arayüz & Operasyon"]
        G --> CR["Google Cloud Run (FastAPI + React/Vite SPA · HTTP SSE)"]
        G --> ST["Streamlit Cloud (src/app.py)"]
        CR --> VA["Ziyaretçi Analitiği & DPO Flywheel"]
        CR --> TG["7/24 Telegram KAP/Fiyat Alarm Botu"]
    end
```

---

## Proje Dizin Yapısı

```text
Financial-Analyst-ChatBot-Project/
├── web/                                  # Cloud Run React 19 + TypeScript + Vite SPA (TradingView Charts, PWA)
├── src/
│   ├── app.py                            # Streamlit Cloud ana giriş noktası
│   ├── core/                             # Çekirdek altyapı (config, network, llm_provider, guardrails, auth, storage)
│   ├── data_providers/                   # Piyasa, KAP, TEFAS ve makro veri sağlayıcıları
│   ├── domain/                           # Saf finansal motorlar (financials/, equity/, market/, macro/, portfolio/)
│   ├── ai/                               # Hibrit RAG, ajanlar, araçlar ve değerlendirme
│   ├── reporting/                        # 1-Sayfa PDF, 4-Sayfa Yatırım Komitesi Bülteni & sohbet dışa aktarım
│   ├── services/                         # FastAPI (server.py, cloudrun_routes.py), Telegram alarmları & analitik
│   └── ui/                               # Streamlit tema motoru, grafikler ve görünümler
├── data/                                 # 100/100 KAP XBRL Master & 602 örneklik MG LLM v3.1 SFT/DPO veri seti
├── deploy/                               # Modal Serverless L4 vLLM sunucu
├── tests/                                # 230+ birim, entegrasyon, Cloud Run API ve AppTest UI testi
├── Dockerfile.cloudrun                   # Streamlit'siz multi-stage Cloud Run imajı (Node 22 + Python 3.11)
├── cloudbuild.yaml                       # Google Cloud Build otomatik derleme ve Cloud Run dağıtım tanımı
└── Dockerfile                            # Streamlit + FastAPI üretim imajı
```

---

## Hızlı Başlangıç & Kurulum

### 1. Ortam Kurulumu
```bash
git clone https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project.git
cd Financial-Analyst-ChatBot-Project

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

Proje kök dizininde `.env` dosyası oluşturup API anahtarınızı ekleyin:
```env
GOOGLE_API_KEY="AIzaSy..."
```

### 2. Çalıştırma Seçenekleri

- **Cloud Run Modern Web Terminali (React + FastAPI · Port 8501):**
  ```bash
  cd web && npm install && npm run build && cd ..
  python -m uvicorn src.services.api.server:app --host 127.0.0.1 --port 8501
  ```
- **Streamlit Arayüzü:**
  ```bash
  python -m streamlit run src/app.py
  ```
- **Docker Compose:**
  ```bash
  docker compose up -d --build
  ```

---

## FastAPI REST Entegrasyon Servisi

| Metot | Uç Nokta | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/health` | Servis sağlık durumu ve ControlCenter sözleşmesi |
| `GET` | `/api/v1/quick-decision` | 0 sn BIST 100 & TEFAS hızlı karar ve tuzak tarama evreni |
| `POST` | `/api/v1/ask/stream` | HTTP SSE canlı MG LLM v3.1 / Gemini sohbet akışı |
| `GET` | `/api/v1/market/{ticker}` | Mum grafiği, tam boy SMA 200, KAP pinleri, DuPont, Z/Z'' ve 3 dönem röntgen |
| `GET` | `/api/v1/reports/{ticker}/one-page-pdf` | Tek sayfalık A4 aracı kurum PDF raporu |
| `GET` | `/api/v1/compare` | 2'li veya 3'lü sektör düellosu ve 10 kriterlik skorbord |
| `POST` | `/api/v1/macro/simulate` | USD/TRY, TCMB faizi ve Brent şok simülasyonu |
| `POST` | `/api/v1/portfolio/analyze` | Birleşik BIST + TEFAS Markowitz optimizasyonu ve VaR/CVaR |
| `GET` | `/api/v1/signal/{ticker}` | Hibrit yatırım karar sinyali (%60 Temel + %40 Teknik + Kelly) |
| `GET` | `/api/v1/analytics/summary` | Yönetici ziyaretçi analitiği özeti (`ADMIN_ANALYTICS_KEY` korumalı) |

---

## Testleri Çalıştırma

```bash
pytest tests/ -q
```

---

## Lisans

Bu proje **MIT Lisansı** altında lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına göz atabilirsiniz.

<div align="center">
<sub>Geliştirici: <strong>Muhammed Güler</strong> • Borsa İstanbul Kurumsal Finansal RAG & Karar Destek Platformu</sub>
</div>
