# Mühendislik Dersleri & Hata Önleme Hafıza Defteri (`docs/LESSONS_LEARNED.md`)

Bu belge, **BIST Finansal Analist Asistanı & MG LLM** geliştirme sürecinde karşılaştığımız gerçek üretim, eğitim, arayüz ve CI/CD hatalarını; kök nedenlerini, çözümlerini ve **bir daha tekrarlanmaması için koyduğumuz otomatik korumaları** kaydeder.

---

## 1. LLM & Fine-Tuning (SFT / DPO / vLLM) Dersleri

### 1.1 SFT Aşırı Ezberleme (`val_loss = 0.1148`, `Perplexity = 1.12`)
- **Sorun / Belirti:** `Qwen2.5-7B-Instruct` üzerinde `r=32, alpha=64, lr=1.5e-4, 3 epoch, dropout=0.0` ile yapılan SFT'de `eval_loss` `0.1148`'e düştü; model bağlamı okumayı bırakıp eğitim şablonlarını ezberledi (`numeric_f1: %20.7`, `refusal_accuracy: %0.0`).
- **Kök Neden:** Sistem ve bağlam tokenlarına da loss hesaplanması (`train_on_responses_only` kapalıydı) + yüksek LoRA ölçeği (`alpha/r = 2.0`) + yüksek öğrenme oranı.
- **Çözüm:** Unsloth `train_on_responses_only` ile yalnızca `<|im_start|>assistant\n` yanıt tokenlarına loss uygula; yumuşak düzenli hiperparametreler kullan (`r=16, alpha=16, dropout=0.05, lr=5e-5, epochs=2, weight_decay=0.05`, hedef `eval_loss: 0.45–0.75`).
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` defterde `train_on_responses_only` kullanımını doğrular; Colab defteri Base vs SFT vs SFT+DPO'yu kıyaslayıp yalnızca Blue/Green kapısını geçen şampiyonu kaydeder.

### 1.2 DPO Dil Çökmesi / Logit Collapse (`bèrtaniye`, `novokabiliyet`, `uuhaseeli`, `TMS2N`)
- **Sorun / Belirti:** Aşırı ezberlemiş SFT üzerine `1.899` çiftlik DPO (`beta=0.1, lr=5e-6`) uygulanınca Türkçe kelime parçacıkları bozuldu ve anlamsız kelimeler üretildi.
- **Kök Neden:** `chosen` olasılığı zaten `~1.0`'a doyduğunda zayıf KL çapası (`beta=0.1`) ve çok fazla DPO adımı `rejected` logitlerini `-inf`'e iterken genel dil dağılımını çökertir.
- **Çözüm:** Güçlü KL çapası (`beta=0.3`), düşük öğrenme oranı (`lr=2e-6`), `max_grad_norm=0.5`, yalnızca **~320 yüksek kontrastlı cerrahi DPO çifti** (`finetune_mg_llm_v2_dpo_surgical.jsonl`) ve SFT-only vs SFT+DPO otomatik kıyaslama.
- **Otomatik Koruma:** `scripts/eval/eval_mg_llm_blue_green.py` Blue/Green Terfi Kapısı bozuk modeli canlıya çıkmadan reddeder (`promotion_passed=False`).

### 1.3 Veri Dengesizliği — `peer_comparison_cot` `%41.5` Zehirlenmesi
- **Sorun / Belirti:** MG LLM v1 tekil hisse sorulduğunda bile `"DOHOL vs ASELS Peer Matrix"` diye başka şirket sızdırıyordu.
- **Kök Neden:** v1 eğitim setindeki `18.145` satırın `7.540` adedi (`%41.5`) ikili kıyaslama örneğiydi; ayrıca `1.271` tekrarlı v1 replay satırı temiz v2 bağlam verisini bastırdı.
- **Çözüm:** v1 replay tavanını **`~240` çeşitli örnekle** sınırla (`peer_comparison < %5`), veri setinin **`>= %65`** ağırlığını gerçek 2026 KAP + Derin CFA + TMS 29 + Reddetme + TEFAS verisine ver.
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` içinde `peer_ratio < 0.05` ve `v2_ratio >= 0.65` otomatik CI denetimi.

### 1.4 `transformers v5+/v6` `warmup_ratio`, `gradient_checkpointing_enable` & `trl` `DPOConfig(max_prompt_length)` Değişiklikleri
- **Sorun / Belirti:** Yeni `transformers` sürümlerinde `warmup_ratio` kaldırıldı ve `gradient_checkpointing_enable()` v6'da kaldırılmak üzere `activation_checkpointing_enable()` lehine deprecated edildi; yeni `trl` sürümlerinde (`trl>=0.20+`) `DPOConfig.__init__()` içinde `max_prompt_length` kaldırıldığı için `TypeError` veriyor; ayrıca `do_sample=False` iken `temperature` verilmesi uyarı üretiyor.
- **Kök Neden:** Kütüphane API değişiklikleri (`trl` artık yalnızca `max_length` kullanıyor, `transformers v6` checkpointing adını `activation_checkpointing_enable` olarak değiştiriyor).
- **Çözüm:** Her zaman dinamik tam sayı **`warmup_steps = max(1, round(total_steps * oran))`** hesapla; `DPOConfig` için `inspect.signature(DPOConfig.__init__).parameters` kontrolü yap; checkpointing için **`hasattr(model, "activation_checkpointing_enable")`** fallback kalıbını kullan; deterministik üretimde (`do_sample=False`) `temperature` geçme.
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` defterlerde `"warmup_ratio"` geçerse CI'da FAIL eder ve her hücreyi `ast.parse()` ile doğrular.

### 1.5 `repetition_penalty > 1.0` Rakam Bozulması (`2026 → 2206`, `2029 → 2209`) & `<think>` Kesilmesi
- **Sorun / Belirti:** v2.1 değerlendirmesinde `repetition_penalty=1.05` yıllardaki tekrar eden `0`/`2` rakamlarına ceza vererek `2026 → 2206` bozulmasına yol açtı; `max_new_tokens=420` sınırı ise uzun `<think>` bloğunu kapatamadan kestiği için reddetme cevapları boş kaldı (`refusal_accuracy: %0`).
- **Kök Neden:** Sayısal finans metinlerinde `repetition_penalty > 1.0` rakam tokenlarını bozar; kısa `max_new_tokens` ise `<think>` sonrası cevaba yer bırakmaz.
- **Çözüm:** Çıkarımda her zaman **`repetition_penalty=1.0`** ve **`max_new_tokens=768`** kullan; sistem promptunda `<think>` bloğunu en fazla 3 kısa madde (~70 kelime) ile sınırla. DPO'yu ödül marjı `9+` doygunluğuna çıkmadan `max_steps=20, beta=0.35, lr=1.5e-6` sweet-spot bandında durdur.
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` defterde `repetition_penalty=1.05` yasağı ve `max_new_tokens=768` zorunluluğu + `eval_mg_llm_blue_green.py` kısaltma/yıl bozulma bekçisi.

### 1.6 %63.8 Ungrounded SFT Verisi & 4-bit MLP LoRA Türkçe Bozulması (v2.2 Kök Neden)
- **Sorun / Belirti:** Base `Qwen2.5-7B` `%50.0` (sayısal sadakat `%75.0`) alırken SFT sonrası skor `%25.0`'a (`numeric_faithfulness: %37.5`) düştü ve `2226`, `Profitağacı`, `ROE'ssiz` gibi bozulmalar görüldü.
- **Kök Neden:** 1) SFT eğitim setindeki 802 satırın `512` tanesinde (`%63.8`: TEFAS, v1 replay ve zımni nominal hesaplar) `output` içinde `input` bağlamında OLMAYAN sayılar vardı — yani modele kendi elimizle sayı uydurması öğretilmişti! 2) 4-bit NF4 taban ağırlık + MLP (`gate/up/down`) LoRA Türkçe kelime/rakam ağırlıklarını zedeledi.
- **Çözüm:** 1) **%100 Grounded SFT Kapısı (`0 / N` ungrounded ondalık):** Her SFT örneğinin çıktısındaki tüm sayılar `input` bağlamında eksiksiz yer alır; ungrounded v1 replay varsayılan olarak kapalıdır. 2) L4/A100 (`>=20 GB VRAM`) üzerinde tam **`bfloat16`** (`load_in_4bit=False`) ve **Attention-Only LoRA (`q_proj, k_proj, v_proj, o_proj`)** kullanılır.
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` her SFT satırını `_find_ungrounded_decimals` ile denetler (tek bir ungrounded sayı bile CI'da FAIL verir!).

### 1.7 Attention-Only `bfloat16` LoRA & Python f-string Şablon Sınırı (v2.3–v2.5 → v3 Geçişi)
- **Sorun / Belirti:** `Qwen2.5-7B-Instruct` + Unsloth üzerinde 5 farklı hiperparametre koşusunun (`4-bit`, `bfloat16`, 7-modül, 4-modül, `lr=4e-5 / 7e-5 / 1e-4`, `0-ungrounded`) tamamında Python f-string ile üretilmiş şablon veriler Türkçe ekleri bozdu (`raportridir`, `hissesii`, `ROE'siinde`, `226-9A TMS22`) ve dokunulmamış Base model (`%62.5`) geçilemedi.
- **Kök Neden:** Aynı 4–5 Python f-string şablonunu 96 şirkete kopyalamak gerçek dil çeşitliliği üretmez; küçük `Qwen2.5-7B` BPE Türkçe ek parçacıkları bu tekdüze şablona aşırı uyumlanınca bozulur.
- **Çözüm (MG LLM v3):** 1) **Öğretmen Model Damıtması (Knowledge Distillation):** Büyük Öğretmen Modeller (`gemini-2.5-flash` / `gemma-4`) ile her biri farklı doğal Türkçe üslupta, `%100` bağlama sadık (`0-ungrounded` filtresinden geçmiş) CFA + TMS 29 + TEFAS + Reddetme verisi (`scripts/training/distill_mg_llm_teacher_dataset.py`). 2) **Yeni Nesil Taban Model & Saf HF `peft`:** `Qwen/Qwen3-8B` (`bfloat16`) üzerinde Unsloth fused-kernel yerine saf HuggingFace `transformers + peft` (`notebooks/MG_LLM_v3_Qwen3_8B_Colab_Training.ipynb`).

### 1.8 `Qwen/Qwen3-8B` `enable_thinking=True` Token Taşması & Non-Thinking Üretim Modu
- **Sorun / Belirti:** `Qwen3-8B` v3 eğitiminde sayısal sadakat (`%100.0`), terim doğruluğu (`%100.0`) ve sızıntısızlık (`%100.0`) kusursuzlaşmasına rağmen `enable_thinking=True` açıkken model bazı vakalarda (`tms29_concept_check`, `refusal_thyao_2028`) `768` tokenın tamamını `<think>` içinde harcayıp `</think>` kapatamadığı için yanıt gövdesi boş kaldı.
- **Kök Neden:** `Qwen3-8B` taban ağırlıkları `enable_thinking=True` modunda 500–1500 tokenlık uzun iç monologlar üretmeye programlıdır; canlı arayüz ise `<think>` bloğunu zaten gizlediği için bu yalnızca gereksiz gecikme ve kesilme riski üretir.
- **Çözüm:** `Qwen3-8B` SFT/DPO ve çıkarımda resmi **`enable_thinking=False`** (non-thinking hızlı kurumsal yanıt) modunu kullan ve eğitim çıktılarından `<think>...</think>` bloklarını temizleyerek doğrudan ilk tokendan itibaren kurumsal Türkçe yanıt üretmesini sağla (hem 0 taşma hem ~3x daha hızlı Modal L4 yanıt süresi).

---

## 2. Python & Colab Notebook Sentaks Dersleri

### 2.1 Tek Tırnak İçinde Türkçe Kesme İşareti (`print('... Google Drive'a ...')`)
- **Sorun / Belirti:** Colab hücresinde `print('... Google Drive'a kaydedildi:')` satırı `SyntaxError` verdi.
- **Kök Neden:** Türkçe eklerdeki kesme işareti (`Drive'a`, `GitHub'dan`, `KAP'ta`, `v1'de`), tek tırnakla açılan Python stringini erken kapattı.
- **Çözüm:** Tüm Türkçe `print(...)` ve metin sabitlerinde **her zaman çift tırnak (`"..."`)** kullan.
- **Otomatik Koruma:** `tests/unit/test_mg_llm_v2_dataset.py` içindeki **Notebook `ast.parse()` Sentaks Bekçisi**, Colab defterindeki her Python kod hücresini CI'da derler; tek bir `SyntaxError` bile repoya giremez.

---

## 3. UI, RAG, Test & Altyapı Dersleri

### 3.1 CommonMark 4-Boşluk Girinti HTML Kod Bloğu Tuzağı
- **Sorun / Belirti:** `st.markdown("""...""", unsafe_allow_html=True)` içindeki boş satırdan sonra 4+ boşlukla girintilenen `<div>` blokları tarayıcıda ham `<pre><code>` olarak göründü.
- **Çözüm:** Çok parçalı Streamlit HTML kartlarını sıfır girintili tek parça string olarak üret.
- **Otomatik Koruma:** `tests/ui/test_ui_smoke.py` Hero kartlarında `\n    <div` sızıntısı olmadığını doğrular.

### 3.2 Plotly `textposition="outside"` Etiket Kesilmesi
- **Sorun / Belirti:** Yatay ve dikey bar grafiklerinin uçlarındaki sayı etiketleri grafik kenarından kesildi.
- **Çözüm:** Tüm `textposition="outside"` grafiklerde `cliponaxis=False` ve dinamik eksen boşluğu (`x_range` / `y_range` padding) uygula.

### 3.3 Screener `None`/`NaN` Değerlerinin `%nan` Basması
- **Sorun / Belirti:** Eksik temettü/çarpan değerleri `None` döndüğünde `f"%{val:.1f}"` ifadesi `%nan` bastı.
- **Çözüm:** Her zaman `pd.notna(val)` kontrolü ile güvenli formatlayıcı (`—`) kullan.
- **Otomatik Koruma:** `tests/ui/test_ui_smoke.py` Screener tablosunda `"%nan"` bulunmadığını doğrular.

### 3.4 `AppTest.from_file("src/app.py")` Linux CI Göreli Yol Hatası
- **Sorun / Belirti:** Yeni Streamlit sürümleri göreli yolu `tests/` dizinine göre çözdüğü için Linux CI'da `FileNotFoundError` verdi.
- **Çözüm:** Her zaman `APP_PATH = str(Path(__file__).resolve().parents[2] / "src" / "app.py")` mutlak yolunu kullan.

### 3.5 `src.core.network` Hot-Reload Singleton Bozulması & Modal Sıfır-Uyandırma Kuralı
- **Sorun / Belirti:** `importlib.reload(network)` devre kesici (Circuit Breaker) singleton nesnelerini böldü; ayrıca sağlık kontrolleri Modal L4 GPU'ya HTTP atarsa gereksiz soğuk başlatma ve kredi tüketimi oluşur.
- **Çözüm:** `src.core.network` asla hot-reload listesine eklenmez; `pytest` altında hot-reload devre dışıdır; tüm sağlık/ControlCenter yoklamaları Modal GPU'ya **0 HTTP isteği** atar (`STANDBY` bildirir).
- **Otomatik Koruma:** `tests/integration/test_streaming_and_modal_contract.py` ve `tests/integration/test_controlcenter_contract.py`.
