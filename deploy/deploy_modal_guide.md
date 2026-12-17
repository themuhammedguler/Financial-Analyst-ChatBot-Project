# MG LLM — 7/24 Serverless L4 GPU (Modal.com + vLLM) & Gerçek SSE Streaming Rehberi

Bu rehber, mevcut **Colab + Tailscale** hattını koruyarak dilediğin gün **tek komutla 7/24 açık, istek yokken \$0 harcayan** Modal.com Serverless L4 + vLLM sunucusuna geçiş adımlarını özetler.

## 1. Tek Seferlik Modal Kurulumu (Ücretsiz \$30/ay Starter Kredi)

```powershell
pip install modal
modal setup
```

## 2. Google Drive'dan LoRA Ağırlıklarını Modal Volume'a Yükle

Google Drive'daki `/MyDrive/AI/bist_finans_lora_weights` klasörünü bilgisayarına indir ve tek komutla yükle:

```powershell
.\venv\Scripts\python.exe scripts/training/upload_lora_to_modal.py --lora-dir "C:\Downloads\bist_finans_lora_weights"
```

## 3. API Anahtarını Gizli Kasa (Modal Secret) Olarak Tanımla

```powershell
modal secret create mg-llm-secrets MG_LLM_API_KEY="<mevcut-gizli-MG_LLM_API_KEY-değerin>"
```

## 4. 7/24 Serverless Sunucuyu Canlıya Al

```powershell
modal deploy deploy/modal_vllm_server.py
```

Çıktıda verilen `https://<workspace>--mg-llm-bist-vllm-serve.modal.run` adresini kopyala ve:
- **Streamlit Cloud → App Settings → Secrets** içine tek satır ekle:
  ```toml
  MG_LLM_MODAL_URL = "https://<workspace>--mg-llm-bist-vllm-serve.modal.run/v1"
  ```
- `LLMProviderHub.resolve_mg_llm_endpoint()` artık `MG_LLM_MODAL_URL`'yi 1. öncelik olarak görür, tüm sohbetler **7/24 laptop kapalıyken bile** gerçek Token-by-Token SSE Streaming ile çalışır!

## 5. Mevcut WSL2 Nginx + Colab Hattında Gerçek SSE Akışı (Opsiyonel)

Colab üzerinden kullanmaya devam ederken Nginx'in SSE tokenlarını tamponlamaması için `/etc/nginx/sites-enabled/` içindeki `location /` bloğuna şu iki satırı eklemek yeterlidir:

```nginx
proxy_buffering off;
proxy_cache off;
```
