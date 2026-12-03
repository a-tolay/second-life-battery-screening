"""
calistir.py — Tüm deneyleri tek komutla üretir:   python calistir.py
Gerçek veriyle:                                     python calistir.py --csv ozellikler.csv
Çıktılar: sonuclar/ klasöründe CSV tablolar ve PNG grafikler.

!!! Varsayılan çalıştırma SENTETİK veri kullanır; üretilen sayılar bataryalar hakkında bulgu DEĞİLDİR.
    Raporun bulgular bölümü için --csv ile GERÇEK veri tablosu kullanılmalıdır. !!!
"""
import argparse
import os
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import stats

import gurobi_karar as gk
import konformal as kf
from modeller import (MODEL_ADLARI, hucre_bazli_cv, model_sec, negatif_kontrol,
                      oznitelik_onemi, yeni_model)
from veri import HEDEF, OZNITELIKLER, SEED, csv_oku, sentetik_veri, sizinti_denetimi

ALPHA = 0.10
ALPHALAR = [0.05, 0.10, 0.20, 0.30]          # kapsama–hedef grafiği için
ESIKLER_H1 = [600, 800, 1000]                # H1 üç eşikte sınanır (800 tek başına keyfi idi)
H1_ALPHA = np.linspace(0.02, 0.5, 13)
ORANLAR = np.array([0.5, 1, 2, 3, 5, 8, 12, 20])   # C_yanlis_kabul / C_yanlis_ret
H2_ALPHA = np.linspace(0.01, 0.60, 60)
T_H2 = 800
OUT = "sonuclar"


def ga_t(v):
    """Tekrarlar arası t-tabanlı %95 GA yarı genişliği."""
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def bol(n, rng, oran=(0.5, 0.25)):
    """Hücre bazlı rastgele bölme: eğitim / kalibrasyon / test (her satır bir hücre)."""
    p = rng.permutation(n)
    a, b = int(oran[0] * n), int((oran[0] + oran[1]) * n)
    return p[:a], p[a:b], p[b:]


def olcekli_senaryo(n_test, n_ref=100):
    """Senaryo talepleri (D_k) 100 test modülü için tanımlıdır. Test kümesi farklı büyüklükteyse
    (ör. gerçek veride 124 hücre -> 31 test hücresi) talepler aynı ORANDA ölçeklenir; aksi hâlde
    25 + 40 = 65 modüllük talep 31 modüllük kümede hiç bağlayıcı olmaz ve model anlamını değiştirir."""
    sen = gk.Senaryo()
    if n_test != n_ref:
        for h in sen.hedefler:
            h.talep = max(1, int(round(h.talep * n_test / n_ref)))
    return sen



def tahmin_gercek_ciz(d, baslik, yol):
    """Tahmin–gerçek grafiği (log–log). Eksenlerde yalnızca okunaklı sabit değerler gösterilir;
    varsayılan log biçimlendirici ara değerleri (ör. 3×10²) üst üste bindirdiği için kapatılır."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for gr in np.unique(d.grup):
        s = d[d.grup == gr]
        ax.scatter(s.y, s.tahmin, s=14, alpha=0.7, label=gr)
    lim = [min(d.y.min(), d.tahmin.min()) * 0.9, max(d.y.max(), d.tahmin.max()) * 1.1]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Gerçek çevrim ömrü", ylabel="Tahmin (CV dışı)",
           title=baslik)
    ticks = [t for t in (100, 200, 300, 500, 1000, 2000, 3000, 5000) if lim[0] <= t <= lim[1]]
    for eksen in (ax.xaxis, ax.yaxis):
        eksen.set_major_locator(FixedLocator(ticks))
        eksen.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        eksen.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both"); fig.tight_layout(); fig.savefig(yol, dpi=150)
    plt.close(fig)

def main(csv=None, tekrar=20, model="auto", n_sentetik=400, out=OUT):
    os.makedirs(out, exist_ok=True)
    df = csv_oku(csv) if csv else sentetik_veri(n_hucre=n_sentetik)
    sentetik = df.attrs.get("kaynak") == "sentetik"
    SUF = " (SENTETİK VERİ)" if sentetik else ""
    if sentetik:
        print("=" * 78 + "\n UYARI: SENTETİK veri kullanılıyor. Sayılar bilimsel bulgu DEĞİLDİR;\n"
              " yalnızca kod hattının çalıştığını gösterir. Gerçek veri için --csv kullanın.\n" + "=" * 78)
    uyar = sizinti_denetimi(df)
    for u in uyar:
        print("[UYARI]", u)
    r2_neg = negatif_kontrol(df)
    print(f"[Sızıntı negatif kontrolü] karıştırılmış hedefle OOF R² = {r2_neg:.3f} (≈0 veya negatif beklenir)")
    if r2_neg > 0.1:
        print("[UYARI] Negatif kontrol başarısız: hattın bir yerinden hedef bilgisi sızıyor olabilir!")
    X, y, g, ids = df[OZNITELIKLER].values, df[HEDEF].values, df["grup"].values, df["hucre_id"].values
    print(f"Veri: {len(df)} hücre, gruplar: { {k: int(v) for k, v in pd.Series(g).value_counts().items()} }")

    # ---------- S1: noktasal modeller ----------
    cv, oof = hucre_bazli_cv(df, n_kivrim=5, tekrar=1)
    cv.to_csv(f"{out}/s1_noktasal_modeller.csv")
    print("\n[S1] Hücre bazlı 5-kat CV (ortalama ve kıvrımlar-arası t-tabanlı GA95):\n", cv)
    en_iyi_s1 = cv["MAE_ort"].astype(float).idxmin()
    imp = oznitelik_onemi(df, en_iyi_s1)
    imp.to_csv(f"{out}/s1_oznitelik_onemi.csv", index=False)

    tahmin_gercek_ciz(oof[oof.model == en_iyi_s1], f"Tahmin–gerçek: {en_iyi_s1}{SUF}", f"{out}/tahmin_gercek.png")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    im_ = imp.iloc[::-1]
    ax.barh(im_.oznitelik, im_.mae_artisi, xerr=im_["std"], color="C0")
    ax.set(xlabel="Permütasyonla MAE artışı (çevrim)", title=f"Öznitelik önemi: {en_iyi_s1}{SUF}")
    fig.tight_layout(); fig.savefig(f"{out}/oznitelik_onemi.png", dpi=150)

    # ---------- tekrarlı bölmeler: S2, H1, Gurobi, H2 ----------
    n_te = len(df) - int(0.75 * len(df))
    sen = olcekli_senaryo(n_te)
    talep_bilgi = {h.ad: h.talep for h in sen.hedefler}
    if n_te != 100:
        print(f"[Bilgi] Test kümesi {n_te} hücre: talepler orantılı ölçeklendi -> {talep_bilgi}")
    kap_s, h1_s, gur_s, kal_s, secilen = [], [], [], [], []
    mondrian_uyari = None
    H_toplam = np.zeros((len(ORANLAR), len(H2_ALPHA)))
    for r in range(tekrar):
        rng = np.random.default_rng(SEED + r)
        tr, ca, te = bol(len(df), rng)
        if r == 0:
            n_kal = pd.Series(g[ca]).value_counts()
            kucuk = n_kal[n_kal < 15]
            if len(kucuk):
                mondrian_uyari = (f"Kalibrasyonda 15'ten az hücreli gruplar: {kucuk.to_dict()} -> bu gruplarda "
                                  "Mondrian küresel kuantile düşer (Mondrian ≈ Split). Raporda belirtin.")
                print("[UYARI]", mondrian_uyari)
        ad = model if model != "auto" else model_sec(X[tr], y[tr])
        secilen.append(ad)
        m = yeni_model(ad, X.shape[1]).fit(X[tr], y[tr])
        p_ca, p_te = m.predict(X[ca]), m.predict(X[te])
        s_fn = kf.sigma_modeli(yeni_model(ad, X.shape[1]), X[tr], y[tr])
        s_ca, s_te = s_fn(X[ca]), s_fn(X[te])

        # --- S2: kapsama (α listesi) ---
        for a in ALPHALAR:
            araliklar = {
                "Split": kf.split_aralik(p_ca, y[ca], p_te, a),
                "Normalize": kf.normalize_aralik(p_ca, y[ca], s_ca, p_te, s_te, a),
                "CQR": kf.cqr_aralik(X[tr], y[tr], X[ca], y[ca], X[te], a),
                "Mondrian": kf.mondrian_aralik(p_ca, y[ca], g[ca], p_te, g[te], a),
            }
            for yad, (lo, hi) in araliklar.items():
                for grp in ["TUMU", *np.unique(g)]:
                    s = slice(None) if grp == "TUMU" else (g[te] == grp)
                    kap_s.append({"yontem": yad, "grup": grp, "alpha": a, "tekrar": r,
                                  "kapsama": kf.kapsama(y[te][s], lo[s], hi[s]),
                                  "ort_genislik": np.mean((hi - lo)[s]) if np.isfinite(hi - lo).all() else np.inf})

        # --- H1: alt-sınır kuralı vs aynı kabul oranında noktasal kural, üç eşikte ---
        for T in ESIKLER_H1:
            for a in H1_ALPHA:
                adaylar = {"normalize": kf.tek_yonlu_normalize(p_ca, y[ca], s_ca, p_te, s_te, a),
                           "Mondrian": kf.tek_yonlu_alt_sinir(p_ca, y[ca], p_te, a, g[ca], g[te])}
                for tip, L in adaylar.items():
                    kabul = L >= T
                    k_ = int(kabul.sum())
                    nokt = np.zeros(len(te), bool); nokt[np.argsort(-p_te)[:k_]] = True
                    for tur, kb in [("alt_sinir", kabul), ("noktasal", nokt)]:
                        h1_s.append({"tekrar": r, "T": T, "alpha": a, "tip": tip, "tur": tur,
                                     "kabul_orani": k_ / len(te),
                                     "yanlis_kabul_orani": np.mean(y[te][kb] < T) if kb.any() else np.nan})

        # --- Karar: Gurobi politikaları (hepsi iç tutarlı Mondrian p ve hedef-bazlı L ile) ---
        p_risk = np.column_stack([kf.risk_olasiligi(p_ca, y[ca], p_te, h.esik_omur, g[ca], g[te])
                                  for h in sen.hedefler])
        L = np.column_stack([kf.tek_yonlu_alt_sinir(p_ca, y[ca], p_te, h.risk_butcesi, g[ca], g[te])
                             for h in sen.hedefler])
        for k, h in enumerate(sen.hedefler):
            kal_s.append({"tekrar": r, "hedef": h.ad, "ort_tahmin_risk": p_risk[:, k].mean(),
                          "gozlenen_risk": np.mean(y[te] < h.esik_omur)})
        atama_a = np.full(len(te), len(sen.hedefler)); kalan = [h.talep for h in sen.hedefler]
        for i in np.argsort(-p_te):                      # (a) noktasal açgözlü
            for k, h in enumerate(sen.hedefler):
                if p_te[i] >= h.esik_omur and kalan[k] > 0:
                    atama_a[i] = k; kalan[k] -= 1; break
        p_or = np.column_stack([(y[te] < h.esik_omur).astype(float) for h in sen.hedefler])
        politikalar = {
            "a) Noktasal kural": atama_a,
            "b) MILP beklenen maliyet": gk.coz(p_risk, L, sen, False, False)[0],
            "c1) b + alt-sinir kurali": gk.coz(p_risk, L, sen, True, False)[0],
            "c2) b + risk butcesi": gk.coz(p_risk, L, sen, False, True)[0],
            "c) b + alt-sinir + risk butcesi": gk.coz(p_risk, L, sen, True, True)[0],
            "o) Oracle (ust sinir)": gk.coz(p_or, L, sen, False, False)[0],
        }
        for pad, at in politikalar.items():
            gur_s.append({"politika": pad, "tekrar": r, **gk.gerceklesen_sonuc(at, y[te], sen)})
        if r == 0:
            gk.atama_tablosu(politikalar["c) b + alt-sinir + risk butcesi"], sen, ids[te]) \
                .to_csv(f"{out}/ornek_atama.csv", index=False)

        # --- H2: maliyet oranı × α haritası (küresel tek-yönlü alt sınır) ---
        for j, a in enumerate(H2_ALPHA):
            kabul = kf.tek_yonlu_alt_sinir(p_ca, y[ca], p_te, a) >= T_H2
            fa, fr = np.mean(kabul & (y[te] < T_H2)), np.mean(~kabul & (y[te] >= T_H2))
            H_toplam[:, j] += ORANLAR * fa + 1.0 * fr
    H = H_toplam / tekrar
    print("\nSeçilen noktasal model (bölme başına):", dict(pd.Series(secilen).value_counts()))

    # ---------- tablolar: S2 ----------
    kd = pd.DataFrame(kap_s)
    kd.to_csv(f"{out}/s2_ham_kapsama.csv", index=False)
    k10 = kd[np.isclose(kd.alpha, ALPHA)].groupby(["yontem", "grup"]).agg(
        kapsama=("kapsama", "mean"), kapsama_ga95=("kapsama", ga_t), ort_genislik=("ort_genislik", "mean")).round(3)
    k10["fark_yp"] = ((k10["kapsama"] - (1 - ALPHA)) * 100).round(1)
    k10.to_csv(f"{out}/s2_konformal_kapsama.csv")
    print(f"\n[S2] Ampirik kapsama (nominal {1 - ALPHA:.0%}), {tekrar} tekrar ortalaması:\n", k10)
    kt = kd[kd.grup == "TUMU"].groupby(["yontem", "alpha"])["kapsama"].mean().round(3).unstack()
    kt.to_csv(f"{out}/s2_kapsama_hedef.csv")

    # ---------- tablolar: H1 ----------
    h1 = pd.DataFrame(h1_s)
    h1.groupby(["T", "tip", "tur", "alpha"])[["kabul_orani", "yanlis_kabul_orani"]].mean().reset_index() \
        .to_csv(f"{out}/h1_risk_kapsama.csv", index=False)
    ozet_h1 = []
    for (T, tip), d in h1.groupby(["T", "tip"]):
        a_ = d[d.tur == "alt_sinir"].set_index(["tekrar", "alpha"])["yanlis_kabul_orani"]
        n_ = d[d.tur == "noktasal"].set_index(["tekrar", "alpha"])["yanlis_kabul_orani"]
        fark = (a_ - n_).groupby("tekrar").mean()          # tekrar başına, α'lar üzerinden ortalama fark
        ozet_h1.append({"T": T, "alt_sinir_tipi": tip, "ort_FA_alt_sinir": a_.mean(), "ort_FA_noktasal": n_.mean(),
                        "fark_(alt-nokt)": fark.mean(), "fark_GA95": ga_t(fark.values),
                        "alt_sinir_daha_iyi_mi": bool(fark.mean() + ga_t(fark.values) < 0)})
    ozet_h1 = pd.DataFrame(ozet_h1).round(4)
    ozet_h1.to_csv(f"{out}/h1_ozet.csv", index=False)
    print("\n[H1] Yanlış kabul oranı farkı (alt-sınır − noktasal; negatif = alt-sınır daha iyi):\n", ozet_h1)

    # ---------- tablolar: Gurobi ----------
    gd = pd.DataFrame(gur_s)
    gur = gd.groupby("politika")[["kabul", "yanlis_kabul", "yanlis_ret", "yanlis_kabul_orani", "gerceklesen_kar"]] \
        .mean().round(3)
    gur.to_csv(f"{out}/gurobi_politika_karsilastirma.csv")
    print(f"\n[Karar] Çözücü: {'Gurobi' if gk.GUROBI_VAR else 'SciPy/HiGHS (Gurobi bulunamadı)'}\n", gur.to_string())
    piv = gd.pivot(index="tekrar", columns="politika")
    fark_satir = []
    for ref in ["a) Noktasal kural", "b) MILP beklenen maliyet"]:
        for pol in gur.index:
            if pol == ref or pol.startswith("o)"):
                continue
            for met in ["gerceklesen_kar", "yanlis_kabul_orani", "yanlis_kabul"]:
                dv = (piv[met][pol] - piv[met][ref]).values
                fark_satir.append({"politika": pol, "referans": ref, "metrik": met,
                                   "ort_fark": dv.mean(), "GA95": ga_t(dv)})
    pd.DataFrame(fark_satir).round(3).to_csv(f"{out}/gurobi_fark_ga.csv", index=False)
    kal = pd.DataFrame(kal_s).groupby("hedef")[["ort_tahmin_risk", "gozlenen_risk"]].mean().round(3)
    kal.to_csv(f"{out}/risk_kalibrasyonu.csv")
    print("\n[Risk olasılığı kalibrasyonu: tahmin edilen ort. P(y<T) vs gözlenen]\n", kal)

    # ---------- tablolar: H2 ----------
    en_iyi = H_toplam.argmin(1)
    teorik = 1 / (1 + ORANLAR)
    jt = [int(np.abs(H2_ALPHA - a).argmin()) for a in teorik]
    h2 = pd.DataFrame({"maliyet_orani": ORANLAR, "en_iyi_alpha": H2_ALPHA[en_iyi].round(3),
                       "teorik_alpha_1/(1+rho)": teorik.round(3),
                       "maliyet_en_iyi": H[np.arange(len(ORANLAR)), en_iyi].round(4),
                       "maliyet_teorik_alpha": H[np.arange(len(ORANLAR)), jt].round(4)})
    h2.to_csv(f"{out}/h2_en_iyi_alpha.csv", index=False)
    print("\n[H2] Maliyet oranına göre en iyi α (ızgara) ve teorik 1/(1+ρ):\n", h2.to_string(index=False))

    # ---------- grafikler ----------
    kap_r = k10.reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    gruplar = list(kap_r.grup.unique()); w = 0.2
    for j, yon in enumerate(kap_r.yontem.unique()):
        dd = kap_r[kap_r.yontem == yon].set_index("grup").loc[gruplar]
        ax.bar(np.arange(len(gruplar)) + j * w, dd.kapsama, w, yerr=dd.kapsama_ga95, capsize=2, label=yon)
    ax.axhline(1 - ALPHA, color="k", ls="--", lw=1, label="Nominal")
    ax.set_xticks(np.arange(len(gruplar)) + 1.5 * w, gruplar)
    ax.set(ylim=(0.6, 1.0), ylabel="Ampirik kapsama", title=f"Gruba göre konformal kapsama{SUF}")
    ax.legend(fontsize=8, ncol=3); fig.tight_layout(); fig.savefig(f"{out}/kapsama_grup.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for yon in kt.index:
        ax.plot(1 - kt.columns.values, kt.loc[yon].values, "-o", ms=4, label=yon)
    ax.plot([0.65, 1], [0.65, 1], "k--", lw=1, label="İdeal")
    ax.set(xlabel="Hedef kapsama (1−α)", ylabel="Ampirik kapsama (tüm gruplar)", title=f"Kapsama–hedef{SUF}")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/kapsama_hedef.png", dpi=150)

    egri = h1.groupby(["T", "tip", "tur", "alpha"])[["kabul_orani", "yanlis_kabul_orani"]].mean().reset_index()
    fig, axs = plt.subplots(1, len(ESIKLER_H1), figsize=(4.6 * len(ESIKLER_H1), 4), sharey=False)
    stil = {("normalize", "alt_sinir"): ("-o", "C0", "Alt-sınır (normalize)"),
            ("normalize", "noktasal"): ("--o", "C0", "Noktasal (eş kabul)"),
            ("Mondrian", "alt_sinir"): ("-s", "C1", "Alt-sınır (Mondrian)"),
            ("Mondrian", "noktasal"): ("--s", "C1", "Noktasal (eş kabul)")}
    for ax, T in zip(np.atleast_1d(axs), ESIKLER_H1):
        for (tip, tur), (st, renk, ad) in stil.items():
            dd = egri[(egri["T"] == T) & (egri.tip == tip) & (egri.tur == tur)].sort_values("kabul_orani")
            ax.plot(dd.kabul_orani, dd.yanlis_kabul_orani, st, color=renk, ms=3.5, label=ad)
        ax.set(xlabel="Kabul oranı", ylabel="Yanlış kabul oranı", title=f"T = {T} çevrim{SUF}")
        ax.grid(alpha=0.3)
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{out}/risk_kapsama.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.pcolormesh(H2_ALPHA, np.arange(len(ORANLAR)), H, shading="nearest", cmap="viridis")
    ax.plot(H2_ALPHA[en_iyi], np.arange(len(ORANLAR)), "w*-", ms=9, label="Ampirik en iyi α")
    ax.plot(teorik, np.arange(len(ORANLAR)), "r--o", ms=4, label="Teorik α* = 1/(1+ρ)")
    ax.set_yticks(range(len(ORANLAR)), ORANLAR)
    ax.set(xlabel="α (alt sınır güven düzeyi = 1−α)", ylabel="Yanlış kabul / yanlış ret maliyet oranı ρ",
           title=f"Karar haritası: modül başına beklenen maliyet{SUF}", xlim=(0, 0.7))
    fig.colorbar(im, label="Beklenen maliyet (göreli)"); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/karar_haritasi.png", dpi=150)

    with open(f"{out}/calistirma_bilgisi.txt", "w", encoding="utf-8") as f:
        f.write(f"veri_kaynagi: {'SENTETIK (bilimsel bulgu degildir)' if sentetik else 'GERCEK: ' + str(csv)}\n"
                f"hucre_sayisi: {len(df)}\ntekrar: {tekrar}\nnoktasal_model: {model}\ntohum: {SEED}\n"
                f"secilen_modeller: {dict(pd.Series(secilen).value_counts())}\n"
                f"negatif_kontrol_R2: {r2_neg:.3f}\n"
                f"test_hucresi: {n_te}\ntalepler: {talep_bilgi}\n"
                f"mondrian_uyarisi: {mondrian_uyari or 'yok'}\n"
                f"python: {platform.python_version()}\nnumpy: {np.__version__}\npandas: {pd.__version__}\n"
                f"scikit-learn: {sklearn.__version__}\n"
                f"cozucu: {'Gurobi ' + gk.gp.gurobi.version().__str__() if gk.GUROBI_VAR else 'SciPy/HiGHS'}\n")
    print(f"\nTüm çıktılar '{out}/' klasöründe.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="gerçek veriden üretilmiş öznitelik tablosu")
    ap.add_argument("--tekrar", type=int, default=20)
    ap.add_argument("--model", default="auto", choices=["auto", *MODEL_ADLARI],
                    help="kalibrasyon/karar katmanında kullanılacak noktasal model (auto: eğitim içi CV ile seçer)")
    ap.add_argument("--n_sentetik", type=int, default=400)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    main(a.csv, a.tekrar, a.model, a.n_sentetik, a.out)
