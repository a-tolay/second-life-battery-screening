"""
gercek_veri_hazirla.py — Severson vd. (2019) .mat dosyalarından öznitelik tablosu üretir (İP-1)

Kullanım:
  pip install h5py
  python gercek_veri_hazirla.py --mat 2017-05-12_batchdata_updated_struct_errorcorrect.mat \
                                      2017-06-30_batchdata_updated_struct_errorcorrect.mat \
                                      2018-04-12_batchdata_updated_struct_errorcorrect.mat \
                                --cikti ozellikler.csv
  python calistir.py --csv ozellikler.csv

DURUM: Dosya yapısı (alan adları) yazarların yayımladığı yükleme betiklerine göre yazılmış ve
testler.py içindeki SAHTE (yapısı aynı, sayıları uydurma) .mat dosyalarıyla sınanmıştır.
Gerçek .mat dosyalarıyla bu ortamda çalıştırılamamıştır (veri sitesine erişim yoktu). Betik sonunda
otomatik doğrulama yapar; doğrulama geçmezse CSV yine yazılır ama sonuçları rapora KOYMAYIN.

Veri temizliği (yazarların "Load Data" not defterindeki adımlar):
  1) Parti 1'de %80 kapasiteye ulaşmayan 5 hücre çıkarılır: b1c8, b1c10, b1c12, b1c13, b1c22.
  2) Parti 1'in 5 hücresi (b1c0–b1c4) testine parti 2'de devam etmiştir (b2c7, b2c8, b2c9, b2c15, b2c16).
     Bu hücrelerin ömrüne parti 2'deki çevrim sayısı eklenir (+662, +981, +1060, +208, +482) ve
     parti 2'deki kopyaları çıkarılır. (Öznitelikler zaten parti 1'deki ilk 100 çevrimden gelir.)
  3) Parti 3'te gürültülü kanaldaki 6 hücre çıkarılır: b3c2, b3c23, b3c32, b3c37, b3c42, b3c43.
  Sonuç: 41 + 43 + 40 = 124 hücre (Severson vd., 2019).

Öznitelik penceresi: yalnızca ilk 100 çevrim kullanılır. ΔQ_100-10 için 10. ve 100. çevrimin
Qdlin (gerilime göre enterpole deşarj kapasitesi) eğrileri alınır.
'grup' sütunu = parti (batch1/2/3). 'protokol' sütunu = hızlı şarj protokolü (bilgi amaçlı).
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

C10, C100 = 9, 99          # 0-tabanlı indeks: 10. ve 100. çevrim

# Parti bilgisi dosya adındaki tarihten çıkarılır (sıra karışsa da doğru parti atanır)
PARTI_TARIHI = {"2017-05-12": 1, "2017-06-30": 2, "2018-04-12": 3}
CIKARILACAK = {1: [8, 10, 12, 13, 22], 3: [2, 23, 32, 37, 42, 43]}
DEVAM_EDEN = [  # (parti-1 hücresi, parti-2 hücresi, eklenecek çevrim)
    (0, 7, 662), (1, 8, 981), (2, 9, 1060), (3, 15, 208), (4, 16, 482)]


def _h5py():
    try:
        import h5py
        return h5py
    except ImportError:
        raise SystemExit("h5py gerekli:  pip install h5py")


def _satir(ds):
    """MATLAB v7.3 'summary' alanları (1, N) biçimindedir -> 1 boyutlu dizi."""
    return np.asarray(ds[()], dtype=float).ravel()


def parti_no(yol, varsayilan):
    m = re.search(r"\d{4}-\d{2}-\d{2}", str(yol))
    if m and m.group(0) in PARTI_TARIHI:
        return PARTI_TARIHI[m.group(0)]
    print(f"[UYARI] '{yol}' adında tarih bulunamadı; parti numarası sıradan alındı: {varsayilan}")
    return varsayilan


def hucre_ozellikleri(f, batch, i):
    cl = float(np.asarray(f[batch["cycle_life"][i, 0]][()]).ravel()[0])
    ozet = f[batch["summary"][i, 0]]
    IR, QD = _satir(ozet["IR"]), _satir(ozet["QDischarge"])
    Tmax, CT = _satir(ozet["Tmax"]), _satir(ozet["chargetime"])
    if len(QD) < 100:
        raise ValueError(f"yalnızca {len(QD)} çevrim özeti var (en az 100 gerekir)")
    cycles = f[batch["cycles"][i, 0]]
    Q10 = np.asarray(f[cycles["Qdlin"][C10, 0]][()], dtype=float).ravel()
    Q100 = np.asarray(f[cycles["Qdlin"][C100, 0]][()], dtype=float).ravel()
    dQ = Q100 - Q10
    c = np.arange(2, 101)                                    # 2.–100. çevrimler (indeks 1..99)
    egim = np.polyfit(c, QD[1:100], 1)[0]
    try:
        protokol = np.asarray(f[batch["policy_readable"][i, 0]][()]).astype("uint16").tobytes()[::2].decode()
    except Exception:
        protokol = ""
    return {
        "log_var_dQ": np.log10(np.var(dQ)),
        "log_min_dQ": np.log10(np.abs(dQ.min())),
        "kapasite_egim": egim,
        "kapasite_c2": QD[1],
        "ic_direnc_degisim": IR[99] - IR[1],
        "max_sicaklik": np.max(Tmax[1:100]),
        "sarj_suresi": np.mean(CT[1:6]),
        "cevrim_omru": cl,
        "protokol": protokol,
    }


def oku(mat_yollari):
    h5py = _h5py()
    satirlar = []
    for sira, yol in enumerate(mat_yollari, start=1):
        b = parti_no(yol, sira)
        with h5py.File(yol, "r") as f:
            batch = f["batch"]
            n = batch["summary"].shape[0]
            print(f"Parti {b}: {yol} -> {n} hücre")
            for i in range(n):
                try:
                    oz = hucre_ozellikleri(f, batch, i)
                except Exception as e:                       # eksik/bozuk hücreyi sessizce atma: bildir
                    print(f"  [OKUNAMADI] b{b}c{i}: {type(e).__name__}: {e}")
                    continue
                satirlar.append({"hucre_id": f"b{b}c{i}", "parti": b, "hucre_no": i,
                                 "grup": f"batch{b}", **oz})
    return pd.DataFrame(satirlar)


def temizle(df):
    """Yazarların veri temizliği adımları (dosya başındaki açıklama)."""
    df = df.copy()
    partiler = set(df.parti)
    for b, liste in CIKARILACAK.items():
        if b in partiler:
            m = (df.parti == b) & df.hucre_no.isin(liste)
            print(f"Parti {b}: {int(m.sum())} hücre yazarların listesine göre çıkarıldı {liste}")
            df = df[~m]
    if {1, 2} <= partiler:
        for h1, h2, ek in DEVAM_EDEN:
            m1 = (df.parti == 1) & (df.hucre_no == h1)
            m2 = (df.parti == 2) & (df.hucre_no == h2)
            if m1.any():
                df.loc[m1, "cevrim_omru"] = df.loc[m1, "cevrim_omru"] + ek
            df = df[~m2]
        print("Parti 1→2 devam eden 5 hücre birleştirildi (parti 2 kopyaları çıkarıldı).")
    elif 1 in partiler or 2 in partiler:
        print("[UYARI] Parti 1 ve 2 birlikte verilmedi: devam eden hücreler birleştirilemedi.")
    kotu = ~np.isfinite(df[["log_var_dQ", "log_min_dQ", "kapasite_egim", "kapasite_c2",
                            "ic_direnc_degisim", "max_sicaklik", "sarj_suresi", "cevrim_omru"]]).all(axis=1)
    if kotu.any():
        print(f"[ATLANDI] sonlu olmayan değerli {int(kotu.sum())} hücre: {list(df.hucre_id[kotu])}")
        df = df[~kotu]
    return df.reset_index(drop=True)


def dogrula(df, tam_veri=True):
    """Severson vd. (2019) ile tutarlılık kontrolleri. Dönüş: (geçti_mi, mesajlar)."""
    msj, ok = [], True
    n = len(df)
    if tam_veri and n != 124:
        ok = False; msj.append(f"HATA: {n} hücre çıktı; makalede 124 hücre var.")
    lo, hi = df.cevrim_omru.min(), df.cevrim_omru.max()
    if not (100 < lo < 300 and 1800 < hi < 2600):
        ok = False; msj.append(f"HATA: ömür aralığı {lo:.0f}–{hi:.0f}; makalede yaklaşık 150–2300.")
    r = np.corrcoef(df.log_var_dQ, np.log10(df.cevrim_omru))[0, 1]
    if not r < -0.7:
        ok = False; msj.append(f"HATA: corr(log_var_dQ, log ömür) = {r:.2f}; güçlü negatif (≈ −0,9) beklenir. "
                               "Çevrim indeksi (C10/C100) ya da Qdlin alanı yanlış olabilir.")
    if ok:
        msj.append(f"Doğrulama geçti: {n} hücre, ömür {lo:.0f}–{hi:.0f}, corr = {r:.2f}.")
    return ok, msj


def main(mat_yollari, cikti):
    df = temizle(oku(mat_yollari))
    df.drop(columns=["hucre_no"]).to_csv(cikti, index=False)
    print(f"\n{len(df)} hücre yazıldı -> {cikti}")
    print(df.groupby("grup")["cevrim_omru"].agg(["count", "min", "median", "max"]))
    ok, msj = dogrula(df, tam_veri=len(set(df.parti)) == 3)
    print("\n".join(msj))
    if not ok:
        print("\n!!! DOĞRULAMA GEÇMEDİ: bu CSV ile üretilen sonuçları rapora koymayın. !!!")
        sys.exit(2)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", nargs="+", required=True)
    ap.add_argument("--cikti", default="ozellikler.csv")
    a = ap.parse_args()
    main(a.mat, a.cikti)
