"""BIST Kurumsal Çoklu Ajan (Multi-Agent) Finansal Analiz Paketi.

Harici hiçbir bulut LLM servisine bağımlı olmadan;
1. QuantAgent: Deterministik DuPont 3-Aşamalı ROE, Altman Z-Skoru, Eşitsizlik ve Rasyo Doğrulama Motoru
2. Canlı <think> Muhakeme Zinciri (Chain-of-Thought) Üreticisi
3. Finansal Token & Sayı Temizleyici (Sanitizer)
bileşenlerini barındırır.
"""

from src.agents.quant_agent import QuantAgent

__all__ = ["QuantAgent"]
