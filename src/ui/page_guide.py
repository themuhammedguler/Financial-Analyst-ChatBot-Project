"""Her Sayfa İçin Sağ Üst '1/N Adım Adım İpucu (Ampul) Sayfa Rehberi' Bileşeni (`src/ui/page_guide.py`)."""

from __future__ import annotations

import html as html_lib
from typing import Dict, List, Tuple

import streamlit as st

# Her sayfa için (Bölüm Başlığı, Yatırımcı İçin Net Açıklama) adım listesi
PAGE_GUIDES: Dict[str, List[Tuple[str, str]]] = {
    "quick_decision": [
        ("1. Neden Bu Terminal? (Fark Şeridi)", "TradingView ve Google Finance yalnızca ham fiyat/nominal rasyo gösterir; bu ekran ise TMS 29 enflasyon muhasebesi, 4'lü bilanço tuzak radarı ve stopaj sonrası gerçek net getiriyi 0 saniyede birleştirir."),
        ("2. Tek Varlık 3 Satırlık Hızlı Karar Kartı", "Herhangi bir BIST 100 hissesini veya TEFAS fonunu seçtiğiniz anda uzun rapor okumadan 0-100 Analitik Güç Puanını, varsa bilanço tuzağını ve PPF/enflasyon karşısındaki konumunu tek kartta görürsünüz."),
        ("3. BIST 100 Öne Çıkanlar & Uzak Durulacaklar", "Sol tabloda hiçbir bilanço tuzağı taşımayan en güçlü 5 reel ROE liderini; sağ tabloda ise zarar, borç şişirmesi veya değer tuzağı nedeniyle yüksek risk taşıyan 5 hisseyi görürsünüz."),
        ("4. TEFAS Stopaj Neti & Fırsat Tablosu", "%0 stopaj avantajına sahip hisse yoğun fonlar ile %15 stopajlı fonları net getiri ve Sharpe verimliliğine göre yan yana kıyaslar."),
    ],
    "ai_terminal": [
        ("1. Doğrulanmış Hibrit RAG Sohbeti", "Sorularınız 100/100 BIST KAP XBRL bilançoları, canlı Yahoo Finance fiyatları, KAP Özel Durum Bildirimleri ve TEFAS verileriyle birleştirilerek MG LLM v3.1 (Qwen3-8B) veya Gemini tarafından yanıtlanır."),
        ("2. Hazır Hızlı Analiz Çipleri", "Karşılama ekranındaki hazır çiplere tıklayarak tek tuşla ikili rakip düellosu, bankacılık NIM/BDDK analizi veya sektörel kıyaslama başlatabilirsiniz."),
        ("3. Kaynak Doğrulama & KAP Linkleri", "Her yanıtın altındaki 'Doğrulanmış Finansal Kaynaklar' panelinden kullanılan resmi KAP PDF sayfasına ve kantitatif motor verilerine doğrudan gidebilirsiniz."),
        ("4. Geri Bildirim & Rapor İndirme", "Sağ alttaki yeşil Faydalı / kırmızı Eksik butonlarıyla modeli eğitebilir; sohbet sonunda seansı PDF, HTML veya Markdown olarak indirebilirsiniz."),
    ],
    "market_chart": [
        ("1. 1-Sayfa Aracı Kurum PDF Şeridi", "Sağ üstteki tek tuşla seçili hissenin fiyat, çarpan, 3 dönem KAP trendi, DuPont, Altman Z ve son KAP bildirimlerini tek sayfalık A4 PDF olarak indirebilirsiniz."),
        ("2. Canlı Metrikler & TL / USD Dönüşümü", "Para birimini USD ($) yaptığınızda hem mum grafiği hem de Son Kapanış Fiyatı ve Piyasa Değeri kartları canlı TCMB kuruyla dolara çevrilir."),
        ("3. KAP Olay Pinli Mum Grafiği & Tam Boy SMA 200", "Grafik üzerindeki elmas işaretçilerin üzerine gelerek o günkü KAP Özel Durum Açıklamasını okuyabilirsiniz; SMA 200 arka planda 2 yıllık seriden hesaplandığı için kesintisiz çizilir."),
        ("4. DuPont Çarpım Ağacı, Sektörel Z/Z'' & Tuzak Radarı", "İkinci alt sekmede şirketin ROE'sinin sağlıklı operasyonel kârdan mı yoksa borç şişirmesinden mi geldiğini, sektöre özel Altman Z / Z'' skorunu ve 4'lü tuzak taramasını görürsünüz."),
        ("5. 3 Dönem KAP Röntgeni, Yatırım/CAPEX & Temettü", "Üçüncü alt sekmede 2024-2026 resmi KAP tablolarını, TTM veri durumunu, kapasite/varlık yatırımı (CAPEX) etkisini ve temettü güvenliğini incelersiniz."),
    ],
    "fundamental_center": [
        ("1. Kurumsal Temel Analiz Özeti", "Seçili BIST şirketinin resmi KAP faaliyet raporlarından çıkarılan yönetici özeti, büyüme katalizörleri ve temel risk faktörlerini tek bakışta sunar."),
        ("2. BIST-Trend-Forecaster Hibrit Karar Kartı", "%60 temel analiz skoru ile %40 ML teknik trend sinyalini birleştirerek objektif analitik derece üretir."),
        ("3. 4 Sayfalık Yatırım Komitesi Bülteni", "Sayfanın altından kapsamlı 4 sayfalık Yatırım Komitesi PDF veya yazdırılabilir HTML bültenini indirebilirsiniz."),
    ],
    "peer_comparison": [
        ("1. 2'li veya 3'lü Sektör Düellosu", "Üstteki hızlı sektör butonlarıyla veya 3. Şirket seçicisiyle aynı sektörden 2 ya da 3 şirketi yan yana yarıştırabilirsiniz."),
        ("2. 10 Kriterlik Düello Skorbordu", "F/K, PD/DD, TMS 29 Reel ROE, Net Marj, FAVÖK Marjı, Borçluluk, Altman Z ve 6 aylık borsa getirisinde hangi şirketin kaç kriterde üstün olduğunu puanlar."),
        ("3. MG LLM Objektif Düello Özeti", "'MG LLM ile Düello Özeti Üret' butonuna bastığınızda tüm doğrulanmış çarpan ve marjlar tek tıkla 4 başlıklı kurumsal karşılaştırma notuna dönüştürülür."),
        ("4. Radar, Normalize Getiri & KAP Kartları", "Alt sekmelerde 5 boyutlu sağlık radarını, 100 bazlı getiri yarışını ve indirilebilir CSV karar matrisini inceleyebilirsiniz."),
    ],
    "screener": [
        ("1. Canlı BIST Sektör Isı Haritası (Treemap)", "Şirketlerin piyasa değeri büyüklüğüne ve günlük fiyat değişimine göre hangi sektörlere para girdiğini renk yoğunluğuyla gösterir."),
        ("2. Çok Kriterli BIST 100 Tarayıcı (Screener)", "F/K, PD/DD, TMS 29 Reel ROE, Net Kâr Marjı ve Altman Z filtreleriyle 100 hisse arasından kriterlerinize uyanları saniyeler içinde süzersiniz."),
    ],
    "kap_feed": [
        ("1. Canlı KAP Özel Durum Bildirim Akışı", "Kamuyu Aydınlatma Platformu'ndan gelen son özel durum açıklamalarını, yeni iş ilişkilerini, temettü ve bilanço bildirimlerini anlık listeler."),
        ("2. Etki Sınıflandırması & Resmi PDF Bağlantısı", "Her bildirimin pozitif/nötr/dikkat tonunu ve tek tıkla resmi kap.org.tr bildirim sayfasına giden doğrulama bağlantısını sunar."),
    ],
    "macro_whatif": [
        ("1. Hazır Makro Rejim Senaryoları", "TCMB Şahin Sıkılaşma, Kur Şoku veya Küresel Resesyon gibi hazır senaryoları seçerek veya 3 kaydırıcıyı değiştirerek bilançoya şok uygulayabilirsiniz."),
        ("2. Simüle Kâr, FAVÖK ve ROE Kartları", "Şok sonrasında şirketin baz net kârının, FAVÖK'ünün ve ROE'sinin kaç Milyar TL ve yüzde kaç değişeceğini doğru yön oklarıyla gösterir."),
        ("3. 3 Kanal Geçişkenlik Kartları & Şelale Grafik", "Toplam kâr etkisinin ne kadarının Döviz Kuru, ne kadarının Faiz ve ne kadarının Emtia/Petrol kanalından geldiğini tek tek ayrıştırır."),
        ("4. BIST Dayanıklılık Ligi", "Aynı makro şok altında hangi BIST şirketlerinin pozitif ayrıştığını, hangilerinin en çok baskılandığını sıralar."),
    ],
    "tefas_terminal": [
        ("1. Çoklu Fon Seçimi & Örtüşme Uyarısı", "42+ popüler fon veya herhangi bir 3 harfli TEFAS kodu ekleyerek fonların aynı varlıklara yatırım yapıp yapmadığını (gizli örtüşme) görürsünüz."),
        ("2. Stopaj Sonrası Net Getiri vs PPF & TÜFE Grafiği", "Brüt getiri yanıltıcıdır; ilk grafik fonların stopaj kesintisi sonrası gerçek net getirisini doğrudan PPF (%46.1) ve Yıllık TÜFE (%30.6) eşikleriyle kıyaslar."),
        ("3. Baz-100 Getiri Yarışı & Fon Tarayıcı", "100 TL yatırılsaydı hangi fonun nereye ulaşacağını çizer; ikinci sekmeden %0 stopajlı ve yüksek Sharpe oranlı fonları tarayabilirsiniz."),
    ],
    "portfolio_risk": [
        ("1. 1-Tık Hazır Portföy Şablonları & Varlık Ekleme", "Sıfırdan uğraşmadan tek tıkla Dengeli, İhracat Liderleri veya %0 Stopaj sepetini yükleyebilir ya da kendi BIST + TEFAS portföyünüzü kurabilirsiniz."),
        ("2. Mevcut vs Markowitz Optimal Ağırlık Grafiği", "Mevcut dağılımınız ile risk-ayarlı getiriyi (Sharpe) maksimize eden matematiksel optimal ağırlıkları yan yana çubuk grafikte gösterir."),
        ("3. Efektif Döviz/TL Maruziyeti, VaR & Stres Testi", "Hisse ve fonların içindeki gerçek döviz/altın/TL oranını, 1 günlük %95 VaR kayıp sınırını ve 4 kriz senaryosundaki TL etkisini hesaplar."),
        ("4. AI Portföy Doktoru", "Klasik sekmedeki AI Portföy Doktoru butonuyla portföyünüzün en zayıf halkasını ve PPF fırsat maliyetini MG LLM'e reçete ettirebilirsiniz."),
    ],
    "watchlist": [
        ("1. Kişisel İzleme Listesi & Analiz Notları", "Takip ettiğiniz BIST hisselerini tek listede toplayabilir ve şirket bazlı kendi araştırma notlarınızı kaydedebilirsiniz."),
        ("2. 7/24 Akıllı Telegram KAP & Fiyat Alarmları", "Hedef fiyat, RSI aşırı satım veya yüksek etkili KAP bildirimi geldiğinde Telegram'a 3 maddelik etki özeti düşecek kurallar tanımlayabilirsiniz."),
    ],
    "llmops": [
        ("1. Canlı Çıkarım Telemetrisi & SLA", "MG LLM v3.1 (Modal L4) ve Gemini yanıt sürelerini (TTFT, P50, P95), önbellek isabet oranını ve kullanıcı memnuniyetini izler."),
        ("2. Yetkili Admin Güvenlik Kapısı", "Kullanıcı gizliliği gereği Canlı Trace CSV dışa aktarımı, devre kesici sıfırlama ve DPO Flywheel kürasyon stüdyosu yalnızca Admin oturumunda açılır."),
    ],
}

_BULB_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='15' height='15' viewBox='0 0 24 24' "
    "fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round' "
    "style='vertical-align:-2px; margin-right:5px;'>"
    "<path d='M9 18h6'/><path d='M10 22h4'/>"
    "<path d='M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V18h6v-1.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z'/>"
    "</svg>"
)


def advance_guide_step(current_idx: int, total_steps: int, delta: int) -> int:
    """Rehber adım indeksini [0, total_steps - 1] aralığında güvenli ileri/geri taşır (birim test dostu)."""
    if total_steps <= 0:
        return 0
    return max(0, min(total_steps - 1, int(current_idx) + int(delta)))


def render_page_header_with_guide(
    page_key: str,
    title: str,
    subtitle: str = "",
) -> None:
    """Sayfa başlığını ve sağ üstte 1/N Önceki/Sonraki adımlı İpucu (Ampul) açılır rehberini çizer."""
    steps = PAGE_GUIDES.get(page_key) or [("1. Sayfa Özeti", subtitle or title)]
    total = len(steps)
    state_key = f"page_guide_idx_{page_key}"
    if state_key not in st.session_state or not isinstance(st.session_state[state_key], int):
        st.session_state[state_key] = 0
    idx = max(0, min(total - 1, st.session_state[state_key]))
    st.session_state[state_key] = idx

    def _go(delta: int) -> None:
        st.session_state[state_key] = advance_guide_step(st.session_state.get(state_key, 0), total, delta)

    col_title, col_guide = st.columns([4.4, 1.1])
    with col_title:
        st.markdown(f"### {title}")
        if subtitle:
            st.caption(subtitle)
    with col_guide:
        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        with st.popover(f"İpucu ({idx + 1}/{total})", use_container_width=True):
            step_title, step_body = steps[idx]
            pct = int(round(((idx + 1) / float(total)) * 100))
            st.markdown(
                f"<div style='min-width:290px;'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>"
                f"<span style='font-size:0.76rem; font-weight:700; color:var(--wada-accent-hi); text-transform:uppercase; letter-spacing:0.05em;'>"
                f"{_BULB_SVG}Sayfa Rehberi</span>"
                f"<span style='font-size:0.75rem; font-weight:700; color:var(--wada-sec); background:var(--wada-elevated); border:1px solid var(--wada-border); "
                f"padding:2px 8px; border-radius:999px;'>{idx + 1} / {total}</span>"
                f"</div>"
                f"<div style='height:4px; background:var(--wada-elevated); border-radius:999px; overflow:hidden; margin-bottom:10px;'>"
                f"<div style='width:{pct}%; height:100%; background:linear-gradient(90deg,var(--wada-accent),var(--wada-pos));'></div>"
                f"</div>"
                f"<div style='font-size:0.92rem; font-weight:700; color:var(--wada-text); margin-bottom:6px;'>{html_lib.escape(step_title)}</div>"
                f"<div style='font-size:0.83rem; color:var(--wada-text-sec); line-height:1.52; margin-bottom:10px;'>{html_lib.escape(step_body)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            b_prev, b_next = st.columns(2)
            with b_prev:
                st.button(
                    "← Önceki",
                    key=f"guide_prev_{page_key}",
                    disabled=(idx <= 0),
                    use_container_width=True,
                    on_click=_go,
                    args=(-1,),
                )
            with b_next:
                st.button(
                    "Sonraki →",
                    key=f"guide_next_{page_key}",
                    disabled=(idx >= total - 1),
                    use_container_width=True,
                    type="primary" if idx < total - 1 else "secondary",
                    on_click=_go,
                    args=(1,),
                )
