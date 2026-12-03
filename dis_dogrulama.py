"""
dis_dogrulama.py — Parti (grup) arası dış doğrulama (İP-5)

Soru: Model ve konformal kalibrasyon bazı partilerle kurulup HİÇ GÖRÜLMEMİŞ bir partide
kullanılırsa doğruluk, kapsama ve karar kalitesi ne olur?
Bu deneyde değiştirilebilirlik varsayımı bilerek bozulur (dağılım kayması); konformal
garantinin bu durumda korunup korunmadığı sınanır.

Kullanım:
  python dis_dogrulama.py --csv ozellikler.csv --test_grubu batch3      # gerçek veri
  python dis_dogrulama.py                                               # sentetik (yalnızca kod denemesi)

Düzen (her tekrar için):
  dış test  = test_grubu'ndaki tüm hücreler
  iç küme   = diğer gruplar -> rastgele %67 eğitim / %33 kalibrasyon
  Karşılaştırma için aynı iç kümeden ayrılan rastgele bir iç test kümesi de değerlendirilir.
Mondrian kullanılmaz: dış test grubu kalibrasyonda bulunmadığı için grup-koşullu kalibrasyon tanımsızdır.
Çıktılar: sonuclar_ip5/ip5_*.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

import gurobi_karar as gk
import konformal as kf
from calistir import olcekli_senaryo
from modeller import model_sec, yeni_model
from veri import HEDEF, OZNITELIKLER, SEED, csv_oku, sentetik_veri

ALPHA = 0.10


def ga_t(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def main(csv=None, test_grubu=None, tekrar=20, out="sonuclar_ip5"):
    os.makedirs(out, exist_ok=True)
    df = csv_oku(csv) if csv else sentetik_veri(n_hucre=400)
    if df.attrs.get("kaynak") == "sentetik":
        print("UYARI: SENTETİK veri — sayılar bilimsel bulgu DEĞİLDİR.")
    gruplar = sorted(df.grup.unique())
    test_grubu = test_grubu or gruplar[-1]
    if test_grubu not in gruplar:
        raise SystemExit(f"'{test_grubu}' grubu yok. Mevcut gruplar: {gruplar}")
    X, y, g = df[OZNITELIKLER].values, df[HEDEF].values, df["grup"].values
    dis = np.where(g == test_grubu)[0]
    ic = np.where(g != test_grubu)[0]
    print(f"Dış test grubu: {test_grubu} ({len(dis)} hücre); iç küme: {len(ic)} hücre")

    satir, karar = [], []
    for r in range(tekrar):
        rng = np.random.default_rng(SEED + r)
        p = rng.permutation(ic)
        n_ic_test = len(dis) if len(dis) < len(ic) // 3 else len(ic) // 4
        ic_te, kalan = p[:n_ic_test], p[n_ic_test:]
        a_ = int(len(kalan) * 2 / 3)
        tr, ca = kalan[:a_], kalan[a_:]
        ad = model_sec(X[tr], y[tr])
        m = yeni_model(ad, X.shape[1]).fit(X[tr], y[tr])
        p_ca = m.predict(X[ca])
        s_fn = kf.sigma_modeli(yeni_model(ad, X.shape[1]), X[tr], y[tr])
        for kume, te in [("ic_test (aynı dağılım)", ic_te), (f"dis_test ({test_grubu})", dis)]:
            p_te = m.predict(X[te])
            hata = np.abs(y[te] - p_te)
            ara = {"Split": kf.split_aralik(p_ca, y[ca], p_te, ALPHA),
                   "Normalize": kf.normalize_aralik(p_ca, y[ca], s_fn(X[ca]), p_te, s_fn(X[te]), ALPHA),
                   "CQR": kf.cqr_aralik(X[tr], y[tr], X[ca], y[ca], X[te], ALPHA)}
            L = kf.tek_yonlu_alt_sinir(p_ca, y[ca], p_te, ALPHA)
            kayit = {"tekrar": r, "kume": kume, "model": ad, "n_test": len(te),
                     "MAE": hata.mean(), "MAPE_%": 100 * np.mean(hata / y[te]),
                     "alt_sinir_kapsama": kf.kapsama(y[te], L)}
            for yad, (lo, hi) in ara.items():
                kayit[f"kapsama_{yad}"] = kf.kapsama(y[te], lo, hi)
            satir.append(kayit)

            sen = olcekli_senaryo(len(te))
            p_risk = np.column_stack([kf.risk_olasiligi(p_ca, y[ca], p_te, h.esik_omur) for h in sen.hedefler])
            Lk = np.column_stack([kf.tek_yonlu_alt_sinir(p_ca, y[ca], p_te, h.risk_butcesi) for h in sen.hedefler])
            for pad, (kural, butce) in {"b) MILP beklenen maliyet": (False, False),
                                        "c) b + alt-sinir + risk butcesi": (True, True)}.items():
                at = gk.coz(p_risk, Lk, sen, kural, butce)[0]
                karar.append({"tekrar": r, "kume": kume, "politika": pad,
                              **gk.gerceklesen_sonuc(at, y[te], sen)})
            for k, h in enumerate(sen.hedefler):
                karar.append({"tekrar": r, "kume": kume, "politika": f"risk_kalibrasyonu_{h.ad}",
                              "ort_tahmin_risk": p_risk[:, k].mean(), "gozlenen_risk": np.mean(y[te] < h.esik_omur)})

    d = pd.DataFrame(satir)
    sut = ["MAE", "MAPE_%", "kapsama_Split", "kapsama_Normalize", "kapsama_CQR", "alt_sinir_kapsama"]
    ozet = d.groupby("kume")[sut].agg(["mean", ga_t]).round(3)
    ozet.columns = [f"{a}_{'ort' if b == 'mean' else 'GA95'}" for a, b in ozet.columns]
    ozet.to_csv(f"{out}/ip5_dogruluk_kapsama.csv")
    print(f"\n[İP-5] Doğruluk ve kapsama (nominal {1 - ALPHA:.0%}), {tekrar} tekrar:\n", ozet.T.to_string())

    k = pd.DataFrame(karar)
    pol = k[~k.politika.str.startswith("risk_")].groupby(["kume", "politika"])[
        ["kabul", "yanlis_kabul", "yanlis_ret", "yanlis_kabul_orani", "gerceklesen_kar"]].mean().round(3)
    pol.to_csv(f"{out}/ip5_karar.csv")
    kal = k[k.politika.str.startswith("risk_")].groupby(["kume", "politika"])[
        ["ort_tahmin_risk", "gozlenen_risk"]].mean().round(3)
    kal.to_csv(f"{out}/ip5_risk_kalibrasyonu.csv")
    print("\n[İP-5] Karar politikaları:\n", pol.to_string())
    print("\n[İP-5] Risk olasılığı kalibrasyonu:\n", kal.to_string())
    secim = d[d.kume.str.startswith("dis")].model.value_counts()
    print(f"\nSeçilen modeller: { {k: int(v) for k, v in secim.items()} }\nÇıktılar '{out}/' klasöründe.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--test_grubu", default=None, help="dış test için ayrılacak grup (varsayılan: son grup)")
    ap.add_argument("--tekrar", type=int, default=20)
    ap.add_argument("--out", default="sonuclar_ip5")
    a = ap.parse_args()
    main(a.csv, a.test_grubu, a.tekrar, a.out)
