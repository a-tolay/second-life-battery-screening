"""
konformal.py — Kapsama garantili aralıklar (İP-3, S2)
El yazımı (MAPIE gerekmez); her yöntemin mantığı açıkça görülsün diye.

  - split_aralik       : |y - ŷ| skorları, simetrik aralık
  - normalize_aralik   : |y - ŷ| / σ̂(x), heteroskedastik veri için
  - cqr_aralik         : Konformal kuantil regresyon (Romano vd. 2019)
  - mondrian_aralik    : grup (kimya/protokol) bazlı ayrı kalibrasyon
  - tek_yonlu_*        : KARAR için; P(y >= L) >= 1-α  (yanlış kabulü sınırlar)
  - risk_olasiligi     : konformal tahmin dağılımı ile P(y < eşik | x)

Tüm yöntemler ÖNCEDEN HESAPLANMIŞ tahminleri (p_ca, p_te) alır; model bir kez eğitilir.
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict

from veri import SEED


def konformal_kantil(skorlar: np.ndarray, alpha: float) -> float:
    """Sonlu örnek düzeltmeli konformal kuantil: k = ceil((n+1)(1-α)). k. en küçük skor döner.
    k > n ise (kalibrasyon kümesi bu α için çok küçük) garanti verilebilen tek aralık sonsuzdur -> +inf.
    (Eski sürüm np.quantile(..., 'higher') ile bir sıra FAZLA skor seçiyor ve k>n durumunda
    maksimumla yetiniyordu; ilki fazla temkinli, ikincisi garantiyi bozuyordu.)"""
    s = np.sort(np.asarray(skorlar, dtype=float))
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(s[k - 1])


def _grup_q(skor, g_ca, g_te, alpha, min_n=15):
    """Her test grubu için ayrı kuantil. Grup kalibrasyonda min_n'den küçükse ya da o grup için
    kuantil sonsuzsa küresel kuantile düşülür."""
    qk = konformal_kantil(skor, alpha)
    sozluk = {}
    for g in np.unique(g_te):
        s = skor[g_ca == g]
        q = konformal_kantil(s, alpha) if len(s) >= min_n else np.inf
        sozluk[g] = q if np.isfinite(q) else qk
    return np.array([sozluk[g] for g in g_te])


# ---------- iki yönlü aralıklar ----------
def split_aralik(p_ca, y_ca, p_te, alpha=0.1):
    q = konformal_kantil(np.abs(y_ca - p_ca), alpha)
    return p_te - q, p_te + q


def sigma_modeli(model, Xtr, ytr):
    """σ̂(x) — çapraz doğrulamalı mutlak artıklardan öğrenilen ölçek modeli (normalize skorlar için)."""
    oof = cross_val_predict(clone(model), Xtr, ytr, cv=5)
    sig = GradientBoostingRegressor(max_depth=2, n_estimators=150, random_state=SEED)
    sig.fit(Xtr, np.log(np.abs(ytr - oof) + 1e-6))
    taban = 1e-3 * np.std(ytr)
    return lambda X: np.exp(sig.predict(X)) + taban


def normalize_aralik(p_ca, y_ca, s_ca, p_te, s_te, alpha=0.1):
    q = konformal_kantil(np.abs(y_ca - p_ca) / s_ca, alpha)
    return p_te - q * s_te, p_te + q * s_te


def cqr_aralik(Xtr, ytr, Xca, yca, Xte, alpha=0.1):
    """CQR: alt/üst kuantil modelleri ham çevrim ölçeğinde (log değil) öğrenilir."""
    alt = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, max_depth=2, random_state=SEED).fit(Xtr, ytr)
    ust = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, max_depth=2, random_state=SEED).fit(Xtr, ytr)
    skor = np.maximum(alt.predict(Xca) - yca, yca - ust.predict(Xca))
    q = konformal_kantil(skor, alpha)
    return alt.predict(Xte) - q, ust.predict(Xte) + q


def mondrian_aralik(p_ca, y_ca, g_ca, p_te, g_te, alpha=0.1, min_n=15):
    q = _grup_q(np.abs(y_ca - p_ca), g_ca, g_te, alpha, min_n)
    return p_te - q, p_te + q


# ---------- karar için tek yönlü sınır ve risk ----------
def tek_yonlu_alt_sinir(p_ca, y_ca, p_te, alpha=0.1, g_ca=None, g_te=None, min_n=15):
    """L = ŷ - q_{1-α}(ŷ - y).  Garanti: P(y >= L) >= 1-α (değiştirilebilirlik altında).
    g_* verilirse Mondrian (grup bazlı) kalibrasyon. Kuantil sonsuzsa L = -inf (hiçbir modül kabul edilmez).
    NOT: Garanti 'tüm modüller içinde P(kabul ve arıza) <= α' biçimindedir; 'kabul edilenlerin içinde
    arıza oranı <= α' DEĞİLDİR (o koşullu bir niceliktir ve ayrıca ölçülür)."""
    s = p_ca - y_ca
    if g_ca is None:
        return p_te - konformal_kantil(s, alpha)
    return p_te - _grup_q(s, g_ca, g_te, alpha, min_n)


def tek_yonlu_normalize(p_ca, y_ca, s_ca, p_te, s_te, alpha=0.1):
    """L = ŷ - q_{1-α}((ŷ - y)/σ̂) · σ̂(x)."""
    return p_te - konformal_kantil((p_ca - y_ca) / s_ca, alpha) * s_te


def risk_olasiligi(p_ca, y_ca, p_te, esik, g_ca=None, g_te=None, min_n=15):
    """Konformal tahmin dağılımı: P(y < eşik | x) ≈ (1 + #{j: ŷ + r_j < eşik}) / (n+1),
    r_j = y_j - ŷ_j (kalibrasyon artıkları). g_* verilirse artıklar grup içinden alınır
    (alt sınır ile aynı Mondrian mantığı -> karar modelinde iç tutarlılık)."""
    r = y_ca - p_ca
    p_te = np.atleast_1d(p_te)

    def hesap(pt, rr):
        return (1 + ((pt[:, None] + rr[None, :]) < esik).sum(1)) / (len(rr) + 1)

    out = hesap(p_te, r)
    if g_ca is not None:
        for g in np.unique(g_te):
            mc = g_ca == g
            if mc.sum() >= min_n:
                out[g_te == g] = hesap(p_te[g_te == g], r[mc])
    return out


def kapsama(y, alt, ust=None):
    return np.mean(y >= alt) if ust is None else np.mean((y >= alt) & (y <= ust))
