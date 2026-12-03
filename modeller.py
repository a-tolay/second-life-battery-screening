"""
modeller.py — Noktasal modeller ve hücre bazlı çapraz doğrulama (İP-2, S1)
Referans: elastik ağ | Ana: gradyan artırmalı ağaç, Gauss süreci (bileşik çekirdek RBF+White,
Wu vd. 2026'daki GPR-CK fikrine benzer). Hedef log10 ölçeğinde öğrenilir (Severson vd. 2019 gibi).
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from veri import HEDEF, OZNITELIKLER, SEED

# GPR'de ilgisiz bir özniteliğin uzunluk ölçeği üst sınıra dayanır; bu beklenen davranıştır (ARD).
warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn.gaussian_process")

MODEL_ADLARI = ["ElastikAg", "GradyanArtirma", "GaussSureci"]


def _log_hedef(model):
    return TransformedTargetRegressor(regressor=model, func=np.log10, inverse_func=lambda z: 10 ** z)


def yeni_model(ad: str, n_ozn: int = len(OZNITELIKLER)):
    """Adı verilen modeli SIFIRDAN kurar. Hiper-parametre ayarı model.fit() içinde, yalnızca
    o çağrıya verilen (eğitim) verisi üzerinde yapılır -> test verisine sızmaz."""
    if ad == "ElastikAg":
        m = make_pipeline(StandardScaler(),
                          ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=SEED))
    elif ad == "GradyanArtirma":
        m = GridSearchCV(
            HistGradientBoostingRegressor(random_state=SEED),
            {"max_leaf_nodes": [7, 15], "learning_rate": [0.03, 0.08], "max_iter": [200, 400]},
            cv=3, scoring="neg_mean_absolute_error")
    elif ad == "GaussSureci":
        cekirdek = (ConstantKernel(1.0) * RBF(length_scale=np.ones(n_ozn), length_scale_bounds=(1e-2, 1e3))
                    + WhiteKernel(0.01))
        m = make_pipeline(StandardScaler(),
                          GaussianProcessRegressor(kernel=cekirdek, normalize_y=True,
                                                   n_restarts_optimizer=2, random_state=SEED))
    else:
        raise ValueError(f"Bilinmeyen model: {ad}")
    return _log_hedef(m)


def model_sozlugu() -> dict:
    return {ad: yeni_model(ad) for ad in MODEL_ADLARI}


def metrikler(y, p) -> dict:
    return {"MAE": np.mean(np.abs(y - p)),
            "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "MAPE_%": 100 * np.mean(np.abs((y - p) / y))}


def model_sec(X, y, adaylar=MODEL_ADLARI, kivrim=3) -> str:
    """Model seçimi YALNIZCA verilen (eğitim) kümesi içindeki iç çapraz doğrulama ile yapılır;
    kalibrasyon ve test hücreleri seçime hiç girmez."""
    kf = KFold(kivrim, shuffle=True, random_state=SEED)
    mae = {}
    for ad in adaylar:
        oof = cross_val_predict(yeni_model(ad, X.shape[1]), X, y, cv=kf)
        mae[ad] = np.mean(np.abs(y - oof))
    return min(mae, key=mae.get)


def _hucre_kivrimlari(hucre_id, n_kivrim, tohum):
    """Hücre kimliğine göre rastgele (karıştırılmış) kıvrımlar. Bir hücrenin tüm satırları aynı kıvrımdadır."""
    ids = np.unique(hucre_id)
    ids = np.random.default_rng(tohum).permutation(ids)
    for parca in np.array_split(ids, n_kivrim):
        te = np.isin(hucre_id, parca)
        yield np.where(~te)[0], np.where(te)[0]


def hucre_bazli_cv(df: pd.DataFrame, n_kivrim: int = 5, tekrar: int = 1):
    """Hücre bazlı K-kat CV. Döner: (özet tablo, dışarıda-bırakılmış (OOF) tahminler).
    GA95: kıvrımlar arası t-dağılımı tabanlı %95 güven aralığı yarı genişliği. (Eski sürüm 1.96 kullanıyordu;
    5 kıvrımda doğru çarpan 2.78'dir. Ayrıca eski GroupKFold her 'tekrar'da aynı kıvrımları üretiyordu.)
    Not: kıvrımlar eğitim kümeleri bakımından birbirine bağımlıdır; GA yaklaşıktır."""
    X, y, g = df[OZNITELIKLER].values, df[HEDEF].values, df["hucre_id"].values
    satirlar, oof_satir = [], []
    for r in range(tekrar):
        for k, (tr, te) in enumerate(_hucre_kivrimlari(g, n_kivrim, SEED + r)):
            for ad in MODEL_ADLARI:
                m = yeni_model(ad, X.shape[1]).fit(X[tr], y[tr])
                p = m.predict(X[te])
                satirlar.append({"model": ad, "tekrar": r, "kivrim": k, **metrikler(y[te], p)})
                if r == 0:
                    oof_satir.append(pd.DataFrame({"hucre_id": g[te], "model": ad, "y": y[te], "tahmin": p,
                                                   "grup": df["grup"].values[te]}))
    sonuc = pd.DataFrame(satirlar)
    ozet = {}
    for ad, d in sonuc.groupby("model"):
        satir = {}
        for m in ["MAE", "RMSE", "MAPE_%"]:
            v = d[m].values
            n = len(v)
            satir[f"{m}_ort"] = v.mean()
            satir[f"{m}_GA95"] = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        ozet[ad] = satir
    return pd.DataFrame(ozet).T.round(2), pd.concat(oof_satir, ignore_index=True)


def negatif_kontrol(df: pd.DataFrame, model_adi="ElastikAg", n_kivrim=5):
    """Sızıntı için NEGATİF KONTROL: hedef rastgele karıştırılırsa model hiçbir şey öğrenememeli
    (dışarıda-bırakılmış R² ≈ 0 ya da negatif). R² belirgin pozitifse hat bir yerden hedef bilgisi sızdırıyordur."""
    X = df[OZNITELIKLER].values
    y = np.log10(df[HEDEF].values)
    yp = np.random.default_rng(SEED).permutation(y)
    kf = KFold(n_kivrim, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_pipeline(StandardScaler(),
                                          ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=SEED)),
                            X, yp, cv=kf)
    r2 = 1 - np.sum((yp - oof) ** 2) / np.sum((yp - yp.mean()) ** 2)
    return float(r2)


def oznitelik_onemi(df: pd.DataFrame, model_adi: str, tekrar: int = 20):
    """Permütasyon önemi: tek bir hücre-bazlı eğitim/test bölmesinde, test kümesinde MAE artışı."""
    X, y = df[OZNITELIKLER].values, df[HEDEF].values
    tr, te = next(_hucre_kivrimlari(df["hucre_id"].values, 4, SEED))
    m = yeni_model(model_adi, X.shape[1]).fit(X[tr], y[tr])
    pi = permutation_importance(m, X[te], y[te], scoring="neg_mean_absolute_error",
                                n_repeats=tekrar, random_state=SEED)
    return pd.DataFrame({"oznitelik": OZNITELIKLER, "mae_artisi": pi.importances_mean,
                         "std": pi.importances_std}).sort_values("mae_artisi", ascending=False)
