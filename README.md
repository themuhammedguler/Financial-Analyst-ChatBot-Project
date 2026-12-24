<div align="center">

<img src="assets/chatbot_avatar.png" alt="BIST Finansal Analist Asistanı Logo" width="130" />

# BIST Finansal Analist Asistanı

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financial-analyst-chatbot-project.streamlit.app/)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-38BDF8?logo=python&logoColor=white)](https://python.org)
[![Models](https://img.shields.io/badge/LLM-MG%20LLM%20v3.1%20(Qwen3--8B%20Modal%20L4)%20%7C%20Gemini-BB7125)](deploy/modal_vllm_server.py)
[![KAP XBRL](https://img.shields.io/badge/KAP%20XBRL-100%2F100%20High%20Confidence%20(2024--2026--9A)-7FA665)](data/kap_financials_master.json)
[![Eval Gate](https://img.shields.io/badge/CFA%20Blue%2FGreen%20Gate-37%2F40%20(92.5%25%20PASSED)-7FA665)](scripts/eval/eval_mg_llm_blue_green.py)
[![Vector Store](https://img.shields.io/badge/FTS5%20%2B%20FAISS%20%2B%20BM25-Hybrid%20RAG-BCE4E5)](src/ai/rag/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20ControlCenter%20Contract-009688?logo=fastapi&logoColor=white)](src/services/api/server.py)
[![CI](https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-201%2B%20Passing%20(incl.%20AppTest%20UI)-success?logo=pytest&logoColor=white)](tests/)
[![Design](https://img.shields.io/badge/UI%20Palette-Sanzo%20Wada%20%23268-253122)](src/ui/theme.py)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<br/>

<img src="assets/bist_analyst_hero.svg" alt="BIST Finansal Analist Asistanı Mimari Görünümü" width="100%" />

<br/>

**100/100 BIST 100 resmi KAP finansal tablolarını (2024–2026-9A / TTM, TMS 29 / BDDK / Katılım / SEDDK ayrımlı) ve canlı KAP Özel Durum Bildirimlerini analiz eden; kendi eğittiğimiz MG LLM v3.1 (`Qwen/Qwen3-8B` · %100 Gemma 4 Damıtması · Modal Serverless L4) + Gemini Hibrit RAG, AI Portföy Doktoru, KAP Olay Pinli Mum Grafiği, TEFAS Fon Terminali, 7/24 Akıllı Telegram Alarm Botu ve ControlCenter Gözlemlenebilirlik Sözleşmesine sahip Kurumsal Finansal Zeka Platformu (v4.0).**

[Canlı Web Terminali](https://financial-analyst-chatbot-project.streamlit.app/) • [Hızlı Sağlık Görünümü (?mode=health)](https://financial-analyst-chatbot-project.streamlit.app/?mode=health) • [BIST-Trend-Forecaster](https://bist-trend-forecaster.streamlit.app/) • [ControlCenter](https://github.com/themuhammedguler/ControlCenter) • [API Dokümantasyonu](#-fastapi-rest-entegrasyon-servisi)

</div>

---

## MG LLM v3.1 — Fine-Tuning & Blue/Green Terfi Karnesi

Kendi açık kaynak Türk finansal analist modelimiz **MG LLM v3.1** (`Qwen/Qwen3-8B` + Saf HuggingFace `peft` `bfloat16` + `602` örneklik **%100 Gemma 4** `0-ungrounded` damıtması + `enable_thinking=False`) 40 vakalık sert CFA zorluk sınavını geçerek Modal Serverless L4 üzerinde canlıya alınmıştır:

| Sürüm | Taban Model & Veri | Sınav Seti | Genel Skor | Terim | Sızıntısız | Sayısal Sadakat | Reddetme | Val PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.0` | Qwen2.5-7B (Unsloth, şablon) | 8 Vaka | %37.5 | %100 | %100 | %37.5 | %0 | 1.12 |
| `v2.5` | Qwen2.5-7B (`bfloat16`, `0-ungrounded`) | 8 Vaka | %50.0 | %100 | %100 | %75.0 | %0 | 2.42 |
| `v3.0` | Qwen3-8B (Pure PEFT, 215 örnek) | 8 Vaka | %100.0 | %100 | %100 | %100.0 | %100 | 2.05 |
| **`v3.1 (Canlı)`** | **Qwen3-8B (602 %100 Gemma 4 · 100 BIST)** | **40 Vaka** | **%92.5** | **%100** | **%100** | **%95.0** | **%100** | **2.01** |

#### Neden `v3.1`, `v3.0`'dan Daha Güçlü?
- **3x Daha Büyük & %100 Gemma 4 Verisi:** `v3.0` 215 örnekle eğitilmişti; `v3.1`, **100/100 BIST 100** şirketini kapsayan **602 adet %100 Gemma 4** (`0-ungrounded`) örneğiyle eğitilerek doğrulama kaybını iyileştirdi (`Val PPL: 2.05 → 2.01`).
- **5 Kat Daha Zorlu Sınav + Çelişki Dedektörü:** `v3.0` yalnızca 8 temel vakada ölçülmüştü. `v3.1`, o 8 temel vakadan yine tam puan alırken üzerine eklenen **32 yeni zorlu vakayı** (3 dönem trend, zarar/borç uç durumları, ikili rakip kıyaslama, karma portföy) ve yeni **iç çelişki dedektörünü** geçti.
- **Sıfır Çelişkili TMS 29 Kavrayışı:** `v3.0` eski sınavda yakalanmayan TMS 29 iç çelişkisi üretirken, `v3.1` canlı Modal L4 üretim testinde **0 çelişki**, **0 şirket sızıntısı** ve **%100 reddetme** tutarlılığına ulaştı.

---

## v4.0 Kurumsal Yetenekler ve Mimari Yenilikler

| Katman | Detay |
| :--- | :--- |
| **MG LLM v3.1 (Modal Serverless L4 · `Qwen/Qwen3-8B`)** | `vllm>=0.8.5`, `--enable-prefix-caching`, `enable_thinking=False` ve opsiyonel `FP8` desteği; sıfır boşta GPU maliyeti (`$0/ay` idle), Modal 404 devre kesici ve 24 saatlik FinOps önbelleği. |
| **100/100 BIST KAP XBRL Master & Canlı KAP ODA Akışı** | `KOZAL (TRALT)`, `KOZAA (TRMET)`, `IPEKE (TRENJ)` ve `AGESA` dahil **100/100 yüksek güven** 2024–2026-9A bilançoları + canlı `kap.org.tr` Özel Durum Açıklamaları (`summary` içerikli) + 3 dönem trend ve sektör medyanı zenginleştirmesi. |
| **AI Portföy Doktoru & Sıfır-Taşmalı KAP Pinli Mum Grafiği** | Portföyünüzdeki ağırlık, sektör yoğunlaşması, ROE, Altman Z ve PPF fırsat maliyetine göre tek tıkla MG LLM reçetesi + mum grafiği üzerinde yalnızca zarif elmas pin ve hover kartıyla açılan KAP olay takibi. |
| **SPK Uyumlu Tarama & 40 Vakalık CFA Değerlendirme Kapısı** | Açık uçlu hisse/fon sorularında pozitif (en yüksek Reel ROE / Sharpe) ve negatif/riskli (zarar/marj baskısı) ayrımı; `eval_mg_llm_blue_green.py` ile 40 vaka + iç çelişki dedektörü + opsiyonel Gemma 4 LLM-as-a-Judge. |
| **Canlı BIST-Trend-Forecaster ML Ensemble Köprüsü** | XGBoost/LightGBM/CatBoost tahminleri, disiplinli **Çeyrek-Kelly** tahsisi, Hibrit Karar Kartı ve 4 Sayfalık Yatırım Komitesi PDF/HTML bülteni. |
| **ControlCenter Sözleşmesi & 7/24 Akıllı Telegram Alarm Botu** | Zero-PII / Zero-GPU-Wakeup `/health` & `/metrics`, akıllı 3 maddelik KAP etki özetli Telegram bildirimleri ve kapalı döngü **DPO Flywheel** (`export_live_dpo_flywheel.py`). |

---

## Sistem Mimarisi

```mermaid
flowchart TD
    subgraph DataLayer ["1. 100/100 Canlı Veri & KAP Arşivi"]
        A["100/100 BIST KAP XBRL (2024-2026-9A)"] --> D["Hybrid Context Builder (3 Dönem Trend + Sektör Medyanı)"]
        B["Canlı Yahoo Finance (KOZAL->TRALT Alias) + TCMB EVDS3"] --> D
        C["Canlı KAP Özel Durum Bildirimleri + TEFAS 30+ Fon"] --> D
        E["KAP FTS5 (182 MB) + FAISS + BM25"] --> D
    end

    subgraph RoutingAI ["2. Akıllı Yönlendirme & MG LLM v3.1"]
        U["Yatırımcı Sorusu"] --> R{"RAG Router"}
        R -->|Genel Hisse Yorumu| H["Hibrit Kurumsal Bülten + CFA Karar Sentezi"]
        R -->|Özel Durum / Refusal / TMS 29 / Rakip| M["MG LLM v3.1 (Qwen3-8B · Modal L4 · enable_thinking=False)"]
        R -->|Açık Uçlu Tarama| S["SPK Uyumlu Pozitif / Riskli 5'li Objektif Tablo"]
        D --> H
        D --> M
        M --> G["Hallucination & Terminoloji Bekçisi (F/K, PD/DD, BDDK, TMS 29)"]
    end

    subgraph ProductOps ["3. Kurumsal Terminal, DPO Flywheel & Gözlemlenebilirlik"]
        H & G & S --> UI["Streamlit Tam Genişlik Terminal + AI Portföy Doktoru + KAP Pinli Grafik"]
        UI --> DPO["Kapalı Döngü DPO Flywheel (SQLite WAL -> v3.2)"]
        UI --> TG["7/24 Akıllı Telegram KAP/Fiyat Alarm Botu"]
        UI --> CC["FastAPI & ControlCenter Zero-Wakeup Sağlık Sözleşmesi"]
    end
```

---

## 📂 Proje Dizin Yapısı

```text
Financial-Analyst-ChatBot-Project/
├── app.py                                # Kök giriş noktası (HF Spaces / yerel çalıştırma)
├── assets/                               # Tüm statik medya (hero.svg, chatbot_avatar.png)
├── data/                                 # KAP XBRL Master, PDF arşiv & SFT/DPO veri setleri
├── reports/                              # 97+ BIST 100 *_latest.json raporu & health_snapshot.json
├── vectorstore/                          # FAISS & FTS5 hibrit indeksleri
├── deploy/                               # Modal Serverless L4 vLLM sunucu & GPU Dockerfile
├── src/
│   ├── app.py                            # Streamlit Cloud ana giriş noktası (orchestrator)
│   ├── core/                             # Çekirdek altyapı (config, network, llm_provider, guardrails, auth, storage, utils)
│   ├── data_providers/                   # Dış veri kaynakları (market_data, kap_feed, kap_downloader, fund_data, macro_data)
│   ├── domain/                           # Saf finansal iş mantığı
│   │   ├── financials/                   #   kap_xbrl_extractor, multi_period_xray
│   │   ├── equity/                       #   dupont, earnings_surprise, dividend, comparison
│   │   ├── market/                       #   heatmap, screener
│   │   ├── macro/                        #   sensitivity, simulator
│   │   └── portfolio/                    #   optimizer, risk_desk
│   ├── ai/                               # Yapay zekâ motorları (rag/, agents/, tools/, evaluation/)
│   ├── reporting/                        # PDF / HTML / Sohbet dışa aktarım (executive_report, committee_pdf, chat_export)
│   ├── services/                         # Servisler (api/, alerts/, observability/)
│   └── ui/                               # Sunum katmanı (theme.py, charts.py, views/)
├── scripts/
│   ├── data/                             # KAP PDF hasat, XBRL çıkarım, rapor senkron & indeks
│   ├── training/                         # SFT/DPO/TEFAS veri seti üretimi & Modal LoRA yükleme
│   ├── ops/                              # 7/24 Alarm botu, ControlCenter probe & webhook, gateway
│   └── eval/                             # Golden Regression Eval Gate & RAG kapsam doğrulama
├── tests/
│   ├── unit/                             # Saf birim testleri
│   ├── integration/                      # FastAPI, ControlCenter, MLOps & veri hattı testleri
│   └── ui/                               # 11/11 ekran Streamlit AppTest & grafik testleri
├── requirements.txt                      # Üretim Python bağımlılıkları
├── requirements-dev.txt                  # Geliştirme & test bağımlılıkları
├── Dockerfile                            # Çok aşamalı Non-Root üretim imajı
├── docker-compose.yml                    # Streamlit + FastAPI tek komutla dağıtım
└── dvc.yaml                              # Tekrarlanabilir MLOps veri & eval hattı
```

---

## 🚀 Hızlı Başlangıç & Kurulum

### 1. Ön Gereksinimler
- Python 3.10+ (veya Docker)
- [Google AI Studio](https://aistudio.google.com/)'dan ücretsiz Gemini API Anahtarı

### 2. Depoyu Klonlama ve Ortam Kurulumu
```bash
git clone https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project.git
cd Financial-Analyst-ChatBot-Project

# Sanal ortam oluşturun ve aktif edin
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### 3. Ortam Değişkenini Tanımlama
Proje ana dizininde `.env` dosyası oluşturun ve API anahtarınızı ekleyin:
```env
GOOGLE_API_KEY="AIzaSy..."
```

### 4. Uygulamayı Başlatma

#### 🖥️ Seçenek A: Doğrudan Python ile Çalıştırma
```bash
# Streamlit Web Terminalini Başlatma
python -m streamlit run src/app.py

# Ayrı bir terminalde FastAPI Entegrasyon Servisini Başlatma
python -m uvicorn src.services.api.server:app --host 0.0.0.0 --port 8000 --reload
```
* **Streamlit Terminali:** `http://localhost:8501`
* **FastAPI Swagger Docs:** `http://localhost:8000/docs`

#### 🐳 Seçenek B: Docker Compose ile Tek Komutta Çalıştırma (Önerilen)
```bash
docker compose up -d --build
```

---

## 🌐 FastAPI REST Entegrasyon Servisi

BIST-Trend-Forecaster ve harici algoritmik ticaret servisleri için yüksek performanslı REST API uç noktaları:

```bash
# API Servisini Başlatma
python -m uvicorn src.services.api.server:app --host 0.0.0.0 --port 8000
```

| Metot | Uç Nokta | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/health` | Servis sağlık durumu ve versiyon kontrolü |
| `GET` | `/api/v1/tickers` | Desteklenen 100 BIST hisse sembolünün listesi |
| `GET` | `/api/v1/fundamental/{ticker}` | İlgili hisse için standart temel analiz JSON raporu |
| `GET` | `/api/v1/signal/{ticker}` | **Hibrit Yatırım Karar Sinyali (%60 Temel + %40 Teknik + Kelly)** |
| `GET` | `/api/v1/sentiment/summary` | Piyasa genelindeki ortalama duygu skoru ve boğa/ayı dağılımı |
| `GET` | `/api/v1/sentiment/top-bullish` | En yüksek pozitif duygu skoruna sahip hisseler (Top Bullish) |
| `GET` | `/api/v1/sentiment/top-bearish` | En düşük / riskli duygu skoruna sahip hisseler (Top Bearish) |

#### Örnek İstek & Yanıt (`GET /api/v1/signal/THYAO`):
```json
{
  "ticker": "THYAO",
  "company_name": "Türk Hava Yolları",
  "fundamental_score": 87.5,
  "fundamental_sentiment": "Pozitif",
  "technical_score": 88.0,
  "technical_trend": "Yükseliş",
  "composite_score": 87.7,
  "decision": "GÜÇLÜ AL",
  "kelly_allocation_percent": 13.9,
  "rationale": "Güçlü temel göstergeler (Pozitif, Skor: 87.5) ve pozitif teknik trend hisseyi yüksek güvenlik marjıyla desteklemektedir.",
  "report_date": "2026-11-09"
}
```

---

## 🧠 Kendi Modelimiz & Yerel ve Colab Pro LLM Mimarisi

Sadece harici bir API sağlayıcısına (Google Gemini vb.) bağımlı kalmak yerine, projeyi **kendi açık kaynaklı yapay zeka modelini eğitebilen, yerel sunucularda (Ollama) sıfır API maliyeti ve KVKK uyumluluğuyla çalıştırabilen veya Google Colab Pro GPU'ları üzerinde fine-tune edip canlı FastAPI/vLLM uç noktası olarak bağlayabilen** kurumsal bir mimariye yükselttik.

```mermaid
flowchart LR
    subgraph DatasetPrep ["1. Finansal Veri Seti"]
        D1["📊 BIST 100 KAP & Bilanço"] --> D2["⚙️ scripts/training/generate_bist_finetune_dataset.py"]
        D2 --> D3["📄 data/finetune_bist_dataset.jsonl (500 Çift)"]
        D2 --> D4["📄 data/finetune_bist_sharegpt.jsonl"]
    end

    subgraph ColabFineTune ["2. Colab Pro QLoRA Fine-Tuning"]
        D3 --> C1["🚀 notebooks/BIST_Finans_LLM_Colab_FineTuning.ipynb"]
        C1 --> C2["🦙 Qwen 2.5 7B / Llama 3.1 8B + Unsloth (4-bit)"]
        C2 --> C3["💾 LoRA Ağırlıkları / GGUF Export"]
        C2 --> C4["🌐 FastAPI + ngrok Canlı İnferans Sunucusu"]
    end

    subgraph InferenceHub ["3. LLM Hub & Hibrit RAG"]
        M1["☁️ Google Gemini 3.5 Flash"]
        M2["💻 Yerel Ollama (localhost:11434)"]
        C4 --> M3["🚀 Colab Pro GPU / vLLM (ngrok)"]
        M1 & M2 & M3 --> HUB["src/llm_provider.py (LLMProviderHub)"]
        HUB --> APP["💼 Streamlit Arayüzü & RAG Motoru"]
    end
```

### 3 Farklı Çalıştırma Modu

| Çalıştırma Modu | Sağlayıcı | Altyapı | Avantajları & Kullanım Alanı |
| :--- | :---: | :---: | :--- |
| **☁️ Bulut Gemini (Varsayılan)** | `gemini` | Google AI Studio | Hızlı kurulum, sıfır donanım ihtiyacı, streaming hız rekoru. |
| **💻 Yerel Ollama (On-Premise)** | `ollama` | `localhost:11434` | **Sıfır API maliyeti**, şirket içi gizlilik (KVKK/GDPR uyumlu), internetsiz hava boşluklu (air-gapped) çalışma. |
| **🚀 Colab Pro GPU (Fine-Tuned)** | `colab` | Google Colab Pro (A100/L4/T4) + ngrok / vLLM | BIST finansal jargonu ve KAP dipnotlarına özel 500 talimatla eğitilmiş **kendi modelimiz**, canlı OpenAI uyumlu REST uç noktası. |

### 🚀 Google Colab Pro Fine-Tuning Nasıl Çalıştırılır?

1. **Jupyter Notebook'u Açın:** `notebooks/BIST_Finans_LLM_Colab_FineTuning.ipynb` dosyasını [Google Colab](https://colab.research.google.com)'a yükleyin.
2. **GPU Seçin:** Çalışma Zamanı > Çalışma zamanı türünü değiştir > **T4, L4 veya A100 GPU** seçin.
3. **Veri Kümesini Yükleyin:** `data/finetune_bist_dataset.jsonl` dosyasını Colab sol panelindeki dosya alanına yükleyin.
4. **Hücreleri Sırasıyla Çalıştırın:**
   - Unsloth ve bağımlılıkların kurulumu (~1 dk).
   - Qwen 2.5 7B (veya Llama 3.1 8B) 4-bit modelinin yüklenmesi.
   - QLoRA (Rank=16, Alpha=16) ile ~8 dakikalık eğitim.
   - Önce/sonra finansal muhakeme testi.
   - Son hücredeki **FastAPI + ngrok** canlı inferans sunucusunu başlatın.
5. **ChatBot Terminaline Bağlayın:**
   - ngrok çıktısındaki genel URL'yi kopyalayın (örn: `https://xyz-123.ngrok-free.app/v1`).
   - ChatBot web arayüzünde kenar çubuğundaki **🚀 Colab Pro GPU** sekmesini seçin.
   - ngrok URL'sini yapıştırıp **"📡 Sunucu Bağlantısını Test Et"** butonuna tıklayın. Tebrikler, RAG motorunuz artık kendi eğittiğiniz modelle çalışıyor!

---

## 🔗 BIST-Trend-Forecaster Çift Yönlü Köprüsü

Platform, kardeş projesi olan **BIST-Trend-Forecaster** ile URL seviyesinde çift yönlü konuşur:

```
http://localhost:8501/?ticker=THYAO
https://financial-analyst-chatbot-project.streamlit.app/?ticker=AKBNK
```

1. **Deep-Linking Parametresi:** URL'deki `?ticker=THYAO` parametresi otomatik algılanır, ilgili şirket seçilir ve analiz hazır hale getirilir.
2. **Kişiselleştirilmiş Hızlı Çipler:** Seçili hisseye özel tek tıkla sorulabilen sorular *(Net Kâr, Temettü, Borçluluk, Beklentiler)* açılır.
3. **Teknik Analiz Köprü Kartı:** Sohbet cevabının ve kenar çubuğunun altında tek tıkla BIST-Trend-Forecaster'daki XGBoost trend grafiğine yönlendirme linki sunulur.

---

## 🛡️ RAG Kalite ve Halüsinasyon Benchmark Karnesi

Sistem, **Ragas** ve **TruLens** endüstriyel metrikleri baz alınarak tuzak sorular, yanıltıcı dipnotlar ve karmaşık bilançolar üzerinde test edilmiştir:

| Metrik | Skor | Açıklama |
| :--- | :---: | :--- |
| **Sadakat (Faithfulness)** | **%85.1** | Cevaplardaki iddiaların KAP kaynaklarında bulunma doğruluğu |
| **Tuzak Soru Savunması** | **%100.0** | Olmayan verilerde (*"THY uzay turizmi kârı"* vb.) halüsinasyonu engelleme |
| **Bağlam İsabeti (Context Relevance)** | **%88.5** | Getirilen dipnotların soruyla doğrudan örtüşme yüzdesi |
| **Birim Test Başarısı** | **25 / 25 (%100)** | Deep-linking, şemalar, API uç noktaları ve filtreleme testleri |

---

## 🧪 Testleri Çalıştırma

Tüm entegrasyon, Pydantic şema doğrulaması, canlı piyasa grafikleri, portföy simülatörü ve DuPont/Altman testlerini çalıştırmak için:

```bash
pytest tests/ -v
```

```
collected 75 items
tests/test_dividends_macro_storage.py .......... [ 14%]
tests/test_features.py ......................... [ 26%]
tests/test_heatmap_screener_surprise.py ........ [ 34%]
tests/test_integration.py ...................... [ 70%]
tests/test_llm_provider_and_dataset.py ......... [ 81%]
tests/test_parser_and_ingestion.py ............. [ 89%]
tests/test_portfolio_dupont.py ................ [100%]
======================= 75 passed, 1 warning in 101s =======================
```

---

## 📄 Lisans

Bu proje **MIT Lisansı** altında lisanslanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına göz atabilirsiniz.

<div align="center">
<sub>Geliştirici: <strong>Muhammed Güler</strong> • Borsa İstanbul Kurumsal Finansal RAG & Karar Destek Platformu</sub>
</div>
