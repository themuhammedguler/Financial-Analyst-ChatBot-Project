"""Birleşik BIST Hisse + TEFAS Fon Portföy Optimizasyon & Risk Masası (Plan 04).

Özellikler:
1. **Çapraz Varlık Örtüşme Röntgeni (Hidden Overlap X-Ray):**
   Hem doğrudan tutulan BIST hisseleri hem de TEFAS fonlarının içindeki ilk varlıklar
   (`top_holdings`) ve makro faktör dağılımları (`exposures`: BIST, Yabancı Hisse,
   Altın, TL Sabit Getiri/PPF, Döviz) birleştirilerek gerçek **efektif maruziyet** ve
   gizli hisse çakışma uyarıları hesaplanır.
2. **Markowitz Max-Sharpe, Minimum Volatilite & Risk Parity Optimizasyonu:**
   Kovaryans matrisine diagonal shrinkage düzenlileştirmesi ve maksimum tek varlık
   tavanı (`max_single_weight`) uygulanarak aşırı köşe ağırlık (corner solution)
   problemi önlenir; ayrıca Etkin Sınır (Efficient Frontier) noktaları üretilir.
3. **%95 / %99 VaR & CVaR (Expected Shortfall) + 4 Kurumsal Stres Testi:**
   1 günlük ve 21 günlük (1 aylık) olası maksimum kayıp (`%` ve `TL`), Max Drawdown,
   Sharpe/Sortino, Plan 05 canlı makro verisiyle **Enflasyon Üstü Reel Getiri & PPF Alpha**
   ve 4 şok senaryosu hesaplanır.
"""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.data_providers.fund_data import TEFAS_FUND_CATALOG, get_fund_data
from src.data_providers.macro_data import compute_real_return_metrics, get_live_macro_snapshot
from src.core.network import ensure_ascii_ca_bundle

logger = logging.getLogger(__name__)


def normalize_unified_holdings(holdings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    `[{"symbol": "THYAO", "asset_type": "BIST", "weight": 30}, ...]` listesini
    toplam ağırlığı `%100.0` olacak şekilde temizler ve birleştirir.
    """
    merged: Dict[Tuple[str, str], float] = {}
    for item in holdings or []:
        sym = str(item.get("symbol") or item.get("ticker") or "").upper().replace(".IS", "").strip()
        if not sym:
            continue
        atype = str(item.get("asset_type") or "").upper().strip()
        if atype not in {"BIST", "TEFAS"}:
            atype = "TEFAS" if (sym in TEFAS_FUND_CATALOG and sym not in BIST_100_COMPANIES) else "BIST"
        w = max(0.0, float(item.get("weight", 0.0) or 0.0))
        key = (sym, atype)
        merged[key] = merged.get(key, 0.0) + w

    if not merged:
        return []

    total = sum(merged.values())
    out: List[Dict[str, Any]] = []
    for (sym, atype), w in merged.items():
        norm_w = (w / total) * 100.0 if total > 0 else (100.0 / len(merged))
        name = (
            TEFAS_FUND_CATALOG.get(sym, {}).get("name", f"{sym} TEFAS Fonu")
            if atype == "TEFAS"
            else BIST_100_COMPANIES.get(sym, {}).get("name", sym)
        )
        sector_or_cat = (
            TEFAS_FUND_CATALOG.get(sym, {}).get("category", "TEFAS Fonu")
            if atype == "TEFAS"
            else BIST_100_COMPANIES.get(sym, {}).get("sector", "BIST Hisse")
        )
        out.append(
            {
                "symbol": sym,
                "asset_type": atype,
                "name": name,
                "category": sector_or_cat,
                "weight_pct": round(norm_w, 2),
                "weight": norm_w / 100.0,
            }
        )
    # Yuvarlama toplamını %100'e hizala
    diff = round(100.0 - sum(h["weight_pct"] for h in out), 2)
    if out and abs(diff) > 0:
        out[0]["weight_pct"] = round(out[0]["weight_pct"] + diff, 2)
    return out


def compute_effective_exposure(holdings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Doğrudan BIST hisseleri + TEFAS fonlarının alt varlık dağılımını birleştirerek
    efektif makro maruziyet (BIST, Yabancı Hisse, Altın/Emtia, TL Sabit/PPF, Döviz)
    ve gizli hisse örtüşme (overlap) uyarılarını hesaplar.
    """
    norm = normalize_unified_holdings(holdings)
    if not norm:
        return {"exposures_pct": {}, "overlap_warnings": [], "fx_exposure_pct": 0.0, "tl_exposure_pct": 0.0}

    buckets = {
        "Yerli BIST Hisse": 0.0,
        "Yabancı Hisse (ABD/Avrupa)": 0.0,
        "Altın / Kıymetli Maden": 0.0,
        "TL Sabit Getiri / PPF": 0.0,
        "Eurobond / Diğer": 0.0,
    }
    fx_total = 0.0
    direct_bist = {h["symbol"]: h["weight_pct"] for h in norm if h["asset_type"] == "BIST"}
    tefas_items = [h for h in norm if h["asset_type"] == "TEFAS"]

    for h in norm:
        wp = h["weight_pct"]
        if h["asset_type"] == "BIST":
            buckets["Yerli BIST Hisse"] += wp
            # İhracat/döviz gelirli hisseler için kısmi doğal FX koruması değil, varlık sınıfı TL hisse sayılır
        else:
            meta = TEFAS_FUND_CATALOG.get(h["symbol"], {})
            exp = meta.get("exposures", {})
            bist_r = float(exp.get("bist", 0.0))
            for_r = float(exp.get("us_equity", 0.0)) + float(exp.get("eu_equity", 0.0))
            gold_r = float(exp.get("gold", 0.0))
            rate_r = float(exp.get("rate", 0.0))
            usd_r = float(exp.get("usd", 0.0))

            known_sum = bist_r + for_r + gold_r + rate_r
            if known_sum > 0:
                scale = 1.0 / max(1.0, known_sum)
                buckets["Yerli BIST Hisse"] += wp * bist_r * scale
                buckets["Yabancı Hisse (ABD/Avrupa)"] += wp * for_r * scale
                buckets["Altın / Kıymetli Maden"] += wp * gold_r * scale
                buckets["TL Sabit Getiri / PPF"] += wp * rate_r * scale
                rem = max(0.0, 1.0 - known_sum * scale)
                buckets["Eurobond / Diğer"] += wp * rem
            else:
                buckets["Eurobond / Diğer"] += wp

            fx_total += wp * min(1.0, max(usd_r, for_r + gold_r))

    # Gizli örtüşme (Overlap X-Ray):
    # 1. Doğrudan tutulan BIST hissesi aynı zamanda TEFAS fonunun top_holdings listesinde mi?
    # 2. İki farklı TEFAS fonu aynı overlap_group veya aynı top_holdings hisselerini mi taşıyor?
    overlap_warnings: List[str] = []
    stock_fund_hits: Dict[str, List[str]] = {}
    group_funds: Dict[str, List[str]] = {}

    for f in tefas_items:
        code = f["symbol"]
        meta = TEFAS_FUND_CATALOG.get(code, {})
        grp = meta.get("overlap_group")
        if grp:
            group_funds.setdefault(grp, []).append(code)
        top_h = [str(x).upper() for x in meta.get("top_holdings", [])]
        for sym, d_w in direct_bist.items():
            if any(sym in th for th in top_h):
                stock_fund_hits.setdefault(sym, []).append(f"{code} (%{f['weight_pct']:.0f})")

    for sym, fund_list in stock_fund_hits.items():
        overlap_warnings.append(
            f"**Hisse–Fon Çakışması ({sym}):**Doğrudan **%{direct_bist[sym]:.1f}**{sym} taşırken "
            f"portföyündeki **{', '.join(fund_list)}** fon(lar)ı da ana varlıkları arasında {sym} barındırıyor. "
            "Tek hisse konsantrasyonun nominal görünenden daha yüksektir."
        )

    for grp, codes in group_funds.items():
        if len(codes) >= 2:
            combined_w = sum(f["weight_pct"] for f in tefas_items if f["symbol"] in codes)
            overlap_warnings.append(
                f"**Fon–Fon Benzerliği ({' & '.join(codes)}):**Aynı tema grubunda (`{grp}`) toplam "
                f"**%{combined_w:.1f}** ağırlık birikmiş — çeşitlendirme etkisi düşebilir."
            )

    if fx_total >= 75.0:
        overlap_warnings.append(f"**Yüksek Döviz/Emtia Yoğunlaşması (%{fx_total:.1f}):**Reel TL değerlenmesi dönemlerinde portföy performansı baskılanabilir.")
    elif buckets["Yerli BIST Hisse"] >= 80.0:
        overlap_warnings.append(f"**Yüksek BIST Hisse Yoğunlaşması (%{buckets['Yerli BIST Hisse']:.1f}):**Portföyün büyük bölümü BIST piyasa betasına açık; PPF/Altın/Yabancı fon tamponu sınırlı.")

    # Sıfır dışı temiz yuvarlama (toplam = 100.0)
    clean_buckets = {k: round(v, 1) for k, v in buckets.items() if v > 0.05}
    b_sum = sum(clean_buckets.values())
    if clean_buckets and abs(b_sum - 100.0) > 0.05:
        top_k = max(clean_buckets, key=lambda k: clean_buckets[k])
        clean_buckets[top_k] = round(clean_buckets[top_k] + (100.0 - b_sum), 1)

    return {
        "exposures_pct": clean_buckets,
        "fx_exposure_pct": round(min(100.0, fx_total), 1),
        "tl_exposure_pct": round(max(0.0, 100.0 - min(100.0, fx_total)), 1),
        "overlap_warnings": overlap_warnings,
    }


def _deterministic_fallback_series(symbol: str, days: int = 252) -> pd.Series:
    """Ağ erişimi kapalıyken veya test ortamında tutarlı günlük fiyat serisi üretir."""
    seed = int(hashlib.sha256(symbol.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    mu = 0.0012 + (seed % 7) * 0.00015
    sigma = 0.017 + (seed % 5) * 0.003
    rets = rng.normal(mu, sigma, size=days)
    prices = 100.0 * np.cumprod(1.0 + rets)
    return pd.Series(prices, index=dates, name=symbol)


def build_aligned_return_matrix(
    holdings: List[Dict[str, Any]],
    lookback_days: int = 252,
    use_live_network: bool = True,
) -> pd.DataFrame:
    """
    BIST hisseleri (tek batch `yfinance.download`) ve TEFAS fonlarının (`get_fund_data`)
    günlük getiri serilerini ortak iş günlerinde hizalar.
    """
    norm = normalize_unified_holdings(holdings)
    if not norm:
        return pd.DataFrame()

    price_cols: Dict[str, pd.Series] = {}
    bist_syms = [h["symbol"] for h in norm if h["asset_type"] == "BIST"]
    tefas_syms = [h["symbol"] for h in norm if h["asset_type"] == "TEFAS"]

    # 1. BIST hisselerini tek batch istekte çek
    if bist_syms and use_live_network:
        try:
            ensure_ascii_ca_bundle()
            import yfinance as yf
            yf_tickers = [f"{s}.IS" for s in bist_syms]
            raw = yf.download(yf_tickers, period="1y", interval="1d", progress=False, auto_adjust=True)
            if raw is not None and not raw.empty:
                close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
                if len(yf_tickers) == 1 and "Close" in close.columns:
                    s = pd.to_numeric(close["Close"], errors="coerce").dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    if len(s) >= 20:
                        price_cols[bist_syms[0]] = s
                else:
                    for sym, yf_t in zip(bist_syms, yf_tickers):
                        if yf_t in close.columns:
                            s = pd.to_numeric(close[yf_t], errors="coerce").dropna()
                            s.index = pd.to_datetime(s.index).tz_localize(None)
                            if len(s) >= 20:
                                price_cols[sym] = s
        except Exception as exc:
            logger.debug("Batch BIST fiyat çekimi başarısız, fallback kullanılacak: %s", exc)

    # 2. TEFAS fon serilerini çek (24s SQLite snapshot + katalog)
    for code in tefas_syms:
        try:
            fdata = get_fund_data(code, allow_live_tefas=use_live_network)
            ser_rows = fdata.get("series") or []
            if len(ser_rows) >= 20:
                idx = pd.to_datetime([r["date"] for r in ser_rows]).tz_localize(None)
                vals = [float(r["price"]) for r in ser_rows]
                price_cols[code] = pd.Series(vals, index=idx, name=code)
        except Exception as exc:
            logger.debug("TEFAS %s serisi alınamadı, fallback kullanılacak: %s", code, exc)

    # 3. Eksik kalan semboller için deterministik fallback
    for h in norm:
        sym = h["symbol"]
        if sym not in price_cols or len(price_cols[sym]) < 20:
            price_cols[sym] = _deterministic_fallback_series(sym, days=lookback_days)

    prices_df = pd.DataFrame(price_cols).sort_index().ffill().bfill()
    returns_df = prices_df.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(returns_df) < 15:
        # Çok az kesişim varsa her seriyi son N güne hizala
        min_len = min(len(s) for s in price_cols.values())
        aligned = pd.DataFrame({k: v.values[-min_len:] for k, v in price_cols.items()})
        returns_df = aligned.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")

    return returns_df


def _portfolio_stats(
    weights: np.ndarray,
    mean_annual: np.ndarray,
    cov_annual: np.ndarray,
    rf_annual: float,
) -> Tuple[float, float, float]:
    """(yıllık_getiri, yıllık_volatilite, sharpe) döner."""
    ret = float(np.dot(weights, mean_annual))
    vol = float(np.sqrt(max(1e-12, float(weights @ cov_annual @ weights))))
    sharpe = (ret - rf_annual) / vol if vol > 1e-9 else 0.0
    return ret, vol, sharpe


def optimize_portfolio_weights(
    returns_df: pd.DataFrame,
    risk_free_rate_annual: float = 0.42,
    max_single_weight: float = 0.40,
    frontier_points: int = 450,
) -> Dict[str, Any]:
    """
    Ledoit-Wolf benzeri diagonal shrinkage kovaryans matrisiyle:
    - **Max-Sharpe Optimal Ağırlıklar**
    - **Minimum Volatilite Ağırlıklar**
    - **Risk Parity (Ters Volatilite) Ağırlıklar**
    - **Etkin Sınır (Efficient Frontier) Bulutu** hesaplar.
    """
    cols = list(returns_df.columns)
    n = len(cols)
    if n == 0:
        return {"max_sharpe": {}, "min_vol": {}, "risk_parity": {}, "frontier": []}
    if n == 1:
        w1 = {cols[0]: 100.0}
        mu_a = float(returns_df.iloc[:, 0].mean() * 252.0)
        vol_a = float(returns_df.iloc[:, 0].std() * math.sqrt(252.0))
        sh = (mu_a - risk_free_rate_annual) / max(vol_a, 1e-6)
        return {
            "max_sharpe": {"weights_pct": w1, "return_pct": round(mu_a * 100, 2), "vol_pct": round(vol_a * 100, 2), "sharpe": round(sh, 2)},
            "min_vol": {"weights_pct": w1, "return_pct": round(mu_a * 100, 2), "vol_pct": round(vol_a * 100, 2), "sharpe": round(sh, 2)},
            "risk_parity": {"weights_pct": w1, "return_pct": round(mu_a * 100, 2), "vol_pct": round(vol_a * 100, 2), "sharpe": round(sh, 2)},
            "frontier": [],
        }

    mean_annual = returns_df.mean().values * 252.0
    sample_cov = returns_df.cov().values * 252.0
    # Diagonal Shrinkage (%15) -> köşe çözüm ve numerik kararsızlık engeli
    diag_cov = np.diag(np.diag(sample_cov))
    cov_annual = 0.85 * sample_cov + 0.15 * diag_cov

    # Maksimum tek varlık tavanı fiziksel alt sınırdan (1/n) küçük olamaz
    cap = max(float(max_single_weight), (1.0 / n) + 0.02)
    cap = min(1.0, cap)
    bounds = tuple((0.0, cap) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    w0 = np.array([1.0 / n] * n)

    # Risk Parity (Ters Volatilite) — her zaman analitik olarak hesaplanır
    vols = np.sqrt(np.maximum(1e-9, np.diag(cov_annual)))
    inv_vol = 1.0 / vols
    w_rp = inv_vol / np.sum(inv_vol)

    try:
        from scipy.optimize import minimize

        res_sharpe = minimize(
            lambda w: -_portfolio_stats(w, mean_annual, cov_annual, risk_free_rate_annual)[2],
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200},
        )
        w_ms = res_sharpe.x if res_sharpe.success else w_rp

        res_minvol = minimize(
            lambda w: _portfolio_stats(w, mean_annual, cov_annual, risk_free_rate_annual)[1],
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200},
        )
        w_mv = res_minvol.x if res_minvol.success else w_rp
    except Exception:
        # SciPy yoksa Monte Carlo ile en iyi ağırlıkları bul
        rng = np.random.default_rng(42)
        cands = rng.dirichlet(np.ones(n), size=1500)
        cands = np.clip(cands, 0.0, cap)
        cands = cands / cands.sum(axis=1, keepdims=True)
        sh_list = [_portfolio_stats(w, mean_annual, cov_annual, risk_free_rate_annual)[2] for w in cands]
        vl_list = [_portfolio_stats(w, mean_annual, cov_annual, risk_free_rate_annual)[1] for w in cands]
        w_ms = cands[int(np.argmax(sh_list))]
        w_mv = cands[int(np.argmin(vl_list))]

    def _project_capped_simplex(w_vec: np.ndarray, upper: float) -> np.ndarray:
        """Ağırlıkları matematiksel olarak 0 <= w_i <= upper ve sum(w) == 1.0 uzayına izdüşürür."""
        w = np.maximum(0.0, np.asarray(w_vec, dtype=float).copy())
        if float(np.sum(w)) <= 0:
            w = np.full(len(w), 1.0 / len(w))
        else:
            w = w / float(np.sum(w))
        for _ in range(15):
            over = w > upper
            if not np.any(over):
                break
            excess = float(np.sum(w[over] - upper))
            w[over] = upper
            under = ~over
            if not np.any(under):
                break
            u_sum = float(np.sum(w[under]))
            if u_sum > 0:
                w[under] += excess * (w[under] / u_sum)
            else:
                w[under] += excess / float(np.sum(under))
        return w / float(np.sum(w))

    def _pack(w_vec: np.ndarray) -> Dict[str, Any]:
        w_clean = _project_capped_simplex(w_vec, cap)
        r_a, v_a, sh = _portfolio_stats(w_clean, mean_annual, cov_annual, risk_free_rate_annual)
        return {
            "weights_pct": {cols[i]: round(float(w_clean[i] * 100.0), 1) for i in range(n)},
            "return_pct": round(r_a * 100.0, 2),
            "vol_pct": round(v_a * 100.0, 2),
            "sharpe": round(sh, 2),
        }

    # Etkin Sınır (Monte Carlo bulutu — deterministik seed)
    rng_f = np.random.default_rng(2026)
    samples = rng_f.dirichlet(np.ones(n), size=max(100, frontier_points))
    frontier = []
    for w_s in samples:
        r_a, v_a, sh = _portfolio_stats(w_s, mean_annual, cov_annual, risk_free_rate_annual)
        frontier.append({"return_pct": round(r_a * 100.0, 2), "vol_pct": round(v_a * 100.0, 2), "sharpe": round(sh, 2)})

    return {
        "max_sharpe": _pack(w_ms),
        "min_vol": _pack(w_mv),
        "risk_parity": _pack(w_rp),
        "frontier": frontier,
        "max_single_weight_cap_pct": round(cap * 100.0, 1),
    }


def compute_var_cvar_and_stress(
    returns_df: pd.DataFrame,
    holdings: List[Dict[str, Any]],
    portfolio_value_tl: float = 100_000.0,
    exposure_info: Optional[Dict[str, Any]] = None,
    macro_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Portföyün tarihsel **%95 / %99 VaR**, **CVaR (Expected Shortfall)**,
    **Max Drawdown**, **Sharpe / Sortino**, **Enflasyon Üstü Reel Getiri** ve
    **4 Kurumsal Stres Senaryosu** etkisini hesaplar.
    """
    norm = normalize_unified_holdings(holdings)
    snap = macro_snapshot or get_live_macro_snapshot()
    rf_annual = float(snap.get("ppf_annual_yield_pct", 46.5)) / 100.0

    w_map = {h["symbol"]: h["weight"] for h in norm}
    cols = [c for c in returns_df.columns if c in w_map]
    w_vec = np.array([w_map[c] for c in cols], dtype=float)
    w_vec = w_vec / np.sum(w_vec)

    port_daily = returns_df[cols].values @ w_vec
    port_series = pd.Series(port_daily, index=returns_df.index)

    ann_return = float(port_series.mean() * 252.0)
    ann_vol = float(port_series.std() * math.sqrt(252.0))
    sharpe = (ann_return - rf_annual) / max(ann_vol, 1e-6)

    downside = port_series[port_series < 0]
    down_vol = float(downside.std() * math.sqrt(252.0)) if len(downside) > 2 else ann_vol
    sortino = (ann_return - rf_annual) / max(down_vol, 1e-6)

    cum = (1.0 + port_series).cumprod()
    running_max = cum.cummax()
    drawdown = (cum / running_max) - 1.0
    max_dd_pct = round(float(drawdown.min() * 100.0), 2)

    # Tarihsel VaR & CVaR (pozitif kayıp yüzdesi olarak ifade edilir: CVaR >= VaR >= 0)
    q05 = float(np.percentile(port_daily, 5))
    q01 = float(np.percentile(port_daily, 1))
    tail05 = port_daily[port_daily <= q05]
    tail01 = port_daily[port_daily <= q01]

    var_95_1d_pct = round(max(0.0, -q05 * 100.0), 2)
    cvar_95_1d_pct = round(max(var_95_1d_pct, -float(tail05.mean()) * 100.0 if len(tail05) else var_95_1d_pct), 2)
    var_99_1d_pct = round(max(var_95_1d_pct, -q01 * 100.0), 2)
    cvar_99_1d_pct = round(max(var_99_1d_pct, -float(tail01.mean()) * 100.0 if len(tail01) else var_99_1d_pct), 2)

    # 21 İş Günü (1 Aylık) Kök-T ölçeklemesi
    sqrt_21 = math.sqrt(21.0)
    var_95_1m_pct = round(min(95.0, var_95_1d_pct * sqrt_21), 2)
    cvar_95_1m_pct = round(min(99.0, cvar_95_1d_pct * sqrt_21), 2)

    # Enflasyon & PPF Üstü Reel Getiri (Plan 05 bağlantısı — yıllıklandırılmış getiri ile 365 gün bazlı tutarlı kıyas)
    cum_1y_pct = round(float((cum.iloc[-1] - 1.0) * 100.0), 2) if len(cum) > 0 else round(ann_return * 100.0, 2)
    ann_ret_pct_for_macro = round(ann_return * 100.0, 2)
    real_metrics = compute_real_return_metrics(ann_ret_pct_for_macro, horizon_days=365, macro_snapshot=snap)

    # 4 Kurumsal Stres Senaryosu (efektif maruziyet üzerinden)
    exp_pct = (exposure_info or compute_effective_exposure(norm)).get("exposures_pct", {})
    w_bist = exp_pct.get("Yerli BIST Hisse", 0.0) / 100.0
    w_for = exp_pct.get("Yabancı Hisse (ABD/Avrupa)", 0.0) / 100.0
    w_gold = exp_pct.get("Altın / Kıymetli Maden", 0.0) / 100.0
    w_ppf = exp_pct.get("TL Sabit Getiri / PPF", 0.0) / 100.0
    w_oth = exp_pct.get("Eurobond / Diğer", 0.0) / 100.0

    scenarios = [
        {
            "name": "BIST Sert Düzeltme (%-12)",
            "impact_pct": round((w_bist * -12.0 + w_for * 1.5 + w_gold * 3.0 + w_ppf * 1.0 + w_oth * 0.5), 2),
        },
        {
            "name": "USD/TRY Kur Şoku (%+20)",
            "impact_pct": round((w_bist * 4.5 + w_for * 19.0 + w_gold * 20.0 + w_ppf * 0.5 + w_oth * 14.0), 2),
        },
        {
            "name": "Küresel Teknoloji Satışı (%-15)",
            "impact_pct": round((w_bist * -4.0 + w_for * -15.0 + w_gold * 5.0 + w_ppf * 1.0 + w_oth * -1.5), 2),
        },
        {
            "name": "TCMB Şahin Faiz Şoku (+500 bps)",
            "impact_pct": round((w_bist * -7.5 + w_for * -3.5 + w_gold * -2.0 + w_ppf * 3.5 + w_oth * -3.0), 2),
        },
    ]
    for sc in scenarios:
        sc["impact_tl"] = round(portfolio_value_tl * (sc["impact_pct"] / 100.0), 0)

    return {
        "portfolio_value_tl": float(portfolio_value_tl),
        "annual_return_pct": round(ann_return * 100.0, 2),
        "cum_return_pct": cum_1y_pct,
        "annual_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": max_dd_pct,
        "var_95_1d_pct": var_95_1d_pct,
        "cvar_95_1d_pct": cvar_95_1d_pct,
        "var_99_1d_pct": var_99_1d_pct,
        "cvar_99_1d_pct": cvar_99_1d_pct,
        "var_95_1m_pct": var_95_1m_pct,
        "cvar_95_1m_pct": cvar_95_1m_pct,
        "var_95_1d_tl": round(portfolio_value_tl * (var_95_1d_pct / 100.0), 0),
        "cvar_95_1d_tl": round(portfolio_value_tl * (cvar_95_1d_pct / 100.0), 0),
        "var_95_1m_tl": round(portfolio_value_tl * (var_95_1m_pct / 100.0), 0),
        "cvar_95_1m_tl": round(portfolio_value_tl * (cvar_95_1m_pct / 100.0), 0),
        "real_return_metrics": real_metrics,
        "stress_scenarios": scenarios,
        "drawdown_series": drawdown,
        "risk_free_rate_pct": round(rf_annual * 100.0, 1),
    }


def analyze_unified_portfolio(
    holdings: List[Dict[str, Any]],
    portfolio_value_tl: float = 100_000.0,
    max_single_weight: float = 0.40,
    use_live_network: bool = True,
) -> Dict[str, Any]:
    """Birleşik BIST + TEFAS portföyünü uçtan uca analiz eder."""
    norm = normalize_unified_holdings(holdings)
    if not norm:
        return {"error": "Portföyde analiz edilecek BIST hissesi veya TEFAS fonu bulunamadı."}

    snap = get_live_macro_snapshot()
    exposure = compute_effective_exposure(norm)
    returns_df = build_aligned_return_matrix(norm, use_live_network=use_live_network)
    rf_annual = float(snap.get("ppf_annual_yield_pct", 46.5)) / 100.0
    opt = optimize_portfolio_weights(
        returns_df,
        risk_free_rate_annual=rf_annual,
        max_single_weight=max_single_weight,
    )
    risk = compute_var_cvar_and_stress(
        returns_df,
        norm,
        portfolio_value_tl=portfolio_value_tl,
        exposure_info=exposure,
        macro_snapshot=snap,
    )

    return {
        "holdings": norm,
        "exposure": exposure,
        "optimization": opt,
        "risk": risk,
        "macro_snapshot": snap,
    }


# ==============================================================================
# GÖRSELLEŞTİRME BİLEŞENLERİ (Tümü fixedrange=True zoom-kilitli & dark hover)
# ==============================================================================

PORTFOLIO_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "Dengeli BIST + Altın + PPF": [
        {"symbol": "ASELS", "asset_type": "BIST", "weight": 0.25},
        {"symbol": "THYAO", "asset_type": "BIST", "weight": 0.20},
        {"symbol": "BIMAS", "asset_type": "BIST", "weight": 0.15},
        {"symbol": "AFO", "asset_type": "TEFAS", "weight": 0.20},
        {"symbol": "PPN", "asset_type": "TEFAS", "weight": 0.20},
    ],
    "İhracat & Büyüme Liderleri": [
        {"symbol": "FROTO", "asset_type": "BIST", "weight": 0.25},
        {"symbol": "ASELS", "asset_type": "BIST", "weight": 0.25},
        {"symbol": "TUPRS", "asset_type": "BIST", "weight": 0.25},
        {"symbol": "IIH", "asset_type": "TEFAS", "weight": 0.25},
    ],
    "%0 Stopaj Fon & Defansif Sepet": [
        {"symbol": "IIH", "asset_type": "TEFAS", "weight": 0.35},
        {"symbol": "MAC", "asset_type": "TEFAS", "weight": 0.30},
        {"symbol": "PPN", "asset_type": "TEFAS", "weight": 0.20},
        {"symbol": "TCELL", "asset_type": "BIST", "weight": 0.15},
    ],
}


def create_current_vs_optimal_weights_chart(analysis: Dict[str, Any]) -> go.Figure:
    """Mevcut portföy ağırlıkları ile Markowitz Max-Sharpe optimal ağırlıklarını yan yana temiz çubuk grafikte kıyaslar."""
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    holdings = analysis.get("holdings") or []
    opt_ms = (analysis.get("optimization") or {}).get("max_sharpe") or {}
    opt_weights_pct = opt_ms.get("weights_pct") or {}
    opt_weights_raw = opt_ms.get("weights") or {}

    symbols = [h["symbol"] for h in holdings]
    curr_vals = [round(float(h.get("weight_pct", float(h.get("weight", 0.0)) * 100.0)), 1) for h in holdings]
    opt_vals = [
        round(float(opt_weights_pct.get(s, float(opt_weights_raw.get(s, 0.0)) * 100.0)), 1)
        for s in symbols
    ]
    max_y = max(curr_vals + opt_vals + [25.0]) * 1.24

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Mevcut Ağırlık (%)",
            x=symbols,
            y=curr_vals,
            marker_color=pal["accent_hover"],
            text=[f"%{v:.1f}" for v in curr_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=pal["text_primary"], size=11),
            hovertemplate="<b>%{x}</b> · Mevcut: <b>%%{y:.1f}</b><extra></extra>".replace("%%", "%"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Max-Sharpe Optimal (%)",
            x=symbols,
            y=opt_vals,
            marker_color=pal["semantic_pos"],
            text=[f"%{v:.1f}" for v in opt_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=pal["text_primary"], size=11),
            hovertemplate="<b>%{x}</b> · Optimal: <b>%%{y:.1f}</b><extra></extra>".replace("%%", "%"),
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="Mevcut Ağırlık vs Markowitz Optimal Dağılım (%)", font=dict(size=13.5, color=pal["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        height=350,
        margin=dict(l=42, r=20, t=58, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11.5, color=pal["text_primary"])),
        yaxis=dict(fixedrange=True, range=[0, max_y], ticksuffix="%", gridcolor=pal["grid_color"]),
        xaxis=dict(fixedrange=True),
        dragmode=False,
    )
    return apply_wada_plotly_theme(fig, pal)


def create_efficient_frontier_chart(analysis: Dict[str, Any]) -> go.Figure:
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    opt = analysis.get("optimization", {})
    risk = analysis.get("risk", {})
    frontier = opt.get("frontier", [])

    fig = go.Figure()
    if frontier:
        fig.add_trace(
            go.Scatter(
                x=[p["vol_pct"] for p in frontier],
                y=[p["return_pct"] for p in frontier],
                mode="markers",
                name="Olası Portföyler",
                marker=dict(
                    size=6,
                    color=[p["sharpe"] for p in frontier],
                    colorscale=[[0.0, pal["border_strong"]], [0.5, pal["accent_hover"]], [1.0, pal["semantic_pos"]]],
                    opacity=0.72,
                    showscale=True,
                    colorbar=dict(title="Sharpe", thickness=12, len=0.75),
                ),
                hovertemplate="Volatilite: %{x:.1f}%<br>Yıllık Getiri: %{y:.1f}%<extra></extra>",
            )
        )

    markers = [
        ("Mevcut Portföy", risk.get("annual_vol_pct", 0), risk.get("annual_return_pct", 0), pal["semantic_warn"], "star", 16),
        ("Max-Sharpe Optimal", opt.get("max_sharpe", {}).get("vol_pct", 0), opt.get("max_sharpe", {}).get("return_pct", 0), pal["semantic_pos"], "diamond", 14),
        ("Min-Volatilite", opt.get("min_vol", {}).get("vol_pct", 0), opt.get("min_vol", {}).get("return_pct", 0), pal["accent_secondary"], "circle", 13),
    ]
    for label, vx, ry, color, sym, sz in markers:
        fig.add_trace(
            go.Scatter(
                x=[vx],
                y=[ry],
                mode="markers+text",
                name=label,
                text=[label.split(" ")[0]],
                textposition="top center",
                marker=dict(size=sz, color=color, symbol=sym, line=dict(width=1.5, color=pal["bg_surface"])),
                hovertemplate=f"<b>{label}</b><br>Volatilite: %{{x:.1f}}%<br>Beklenen Getiri: %{{y:.1f}}%<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text="Markowitz Etkin Sınır (Efficient Frontier — BIST + TEFAS)", font=dict(size=13.5, color=pal["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        height=370,
        margin=dict(l=45, r=30, t=65, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=11)),
        dragmode=False,
    )
    fig.update_xaxes(title_text="Yıllık Volatilite / Risk (%)", fixedrange=True, gridcolor=pal["grid_color"])
    fig.update_yaxes(title_text="Beklenen Yıllık Getiri (%)", fixedrange=True, gridcolor=pal["grid_color"])
    return apply_wada_plotly_theme(fig, pal)


def create_effective_exposure_chart(exposure: Dict[str, Any]) -> go.Figure:
    """Pasta grafiğindeki etiket taşmasını önlemek için yatay, sıfır-taşmalı efektif maruziyet barı çizer."""
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    buckets = exposure.get("exposures_pct", {})
    items = [(k, round(float(v), 1)) for k, v in buckets.items() if float(v) > 0.05]
    if not items:
        items = [("Yerli BIST Hisse", 100.0)]
    items.sort(key=lambda x: x[1])
    labels = [x[0] for x in items]
    values = [x[1] for x in items]
    palette = list(reversed(pal["series"][:5]))
    colors = [palette[i % len(palette)] for i in range(len(labels))]
    max_x = max(values + [25.0]) * 1.28

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=values,
                orientation="h",
                marker=dict(color=colors, line=dict(color=pal["bg_surface"], width=1.2)),
                text=[f"%{v:.1f}" for v in values],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color=pal["text_primary"]),
                hovertemplate="<b>%{y}</b><br>Efektif Ağırlık: <b>%{x:.1f}%</b><extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text=f"Efektif Varlık Maruziyeti (Döviz: %{exposure.get('fx_exposure_pct', 0):.0f} · TL: %{exposure.get('tl_exposure_pct', 0):.0f})",
            font=dict(size=13.5, color=pal["text_primary"]),
            x=0.01,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        height=350,
        margin=dict(l=24, r=42, t=54, b=36),
        showlegend=False,
        dragmode=False,
        xaxis=dict(fixedrange=True, range=[0, max_x], ticksuffix="%", gridcolor=pal["grid_color"]),
        yaxis=dict(fixedrange=True),
    )
    return apply_wada_plotly_theme(fig, pal)


def create_stress_test_bar_chart(risk: Dict[str, Any]) -> go.Figure:
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    scenarios = risk.get("stress_scenarios", [])
    names = [s["name"] for s in scenarios]
    pcts = [float(s["impact_pct"]) for s in scenarios]
    tls = [float(s["impact_tl"]) for s in scenarios]
    colors = [pal["semantic_pos"] if v >= 0 else pal["semantic_neg"] for v in pcts]

    min_x = min(pcts + [0.0]) if pcts else -10.0
    max_x = max(pcts + [0.0]) if pcts else 10.0
    span = max(max_x - min_x, 6.0)
    x_range = [round(min_x - span * 0.48, 1), round(max_x + span * 0.48, 1)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=pcts,
                y=names,
                orientation="h",
                marker_color=colors,
                text=[f"%{p:+.1f} ({t:+,.0f} TL)" for p, t in zip(pcts, tls)],
                textposition="outside",
                textfont=dict(color=pal["text_primary"], size=11),
                cliponaxis=False,
                customdata=tls,
                hovertemplate="<b>%{y}</b><br>Tahmini Etki: %{x:+.1f}% (%{customdata:+,.0f} TL)<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Kurumsal Stres Testi — Beklenen Portföy Tepkisi", font=dict(size=14, color=pal["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        height=330,
        margin=dict(l=24, r=42, t=52, b=38),
        dragmode=False,
    )
    fig.update_xaxes(
        title_text="Portföy Etkisi (%)",
        fixedrange=True,
        range=x_range,
        ticksuffix="%",
        zeroline=True,
        zerolinecolor=pal["border_strong"],
        gridcolor=pal["grid_color"],
    )
    fig.update_yaxes(fixedrange=True, autorange="reversed")
    return apply_wada_plotly_theme(fig, pal)
