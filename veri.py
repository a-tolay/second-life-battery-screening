"""
veri.py — Veri hattı (İP-1)
---------------------------------
İki seçenek:
  1) sentetik_veri(): Severson vd. (2019) veri setinin YAPISINI taklit eden sentetik tablo.
     !!! BU VERİ GERÇEK DEĞİLDİR !!! Ömür formülü ve grup gürültüleri bu dosyada elle
     yazılmıştır; dolayısıyla sentetik veriyle elde edilen sayılar batarya hakkında bilimsel
     bulgu DEĞİLDİR, yalnızca kod hattının (boru hattının) doğru çalıştığını sınamaya yarar.
  2) csv_oku(): Gerçek veri setinden çıkardığınız öznitelik tablosunu okur
     (gercek_veri_hazirla.py bu tabloyu üretir).
     Beklenen sütunlar: hucre_id, grup, <öznitelikler...>, cevrim_omru

Her satır = bir hücre. Bölme her zaman hücre bazında yapılır.
Veri kaynağı df.attrs["kaynak"] içinde ("sentetik" | "gercek") taşınır ve tüm çıktılara yazılır.
"""
import numpy as np
import pandas as pd

SEED = 42

OZNITELIKLER = [
    "log_var_dQ",        # log10 Var(ΔQ_100-10(V))  — Severson'ın en güçlü özniteliği
    "log_min_dQ",        # log10 |min ΔQ_100-10(V)|
    "kapasite_egim",     # 2–100. çevrim kapasite eğimi (Ah/çevrim)
    "kapasite_c2",       # 2. çevrim deşarj kapasitesi (Ah)
    "ic_direnc_degisim", # IR(100) - IR(2)  (Ohm)
    "max_sicaklik",      # ilk 100 çevrimde maksimum sıcaklık (°C)
    "sarj_suresi",       # ilk 5 çevrim ortalama şarj süresi (dk)
]
HEDEF = "cevrim_omru"     # kapasitenin (SoH) %80'e düştüğü çevrim sayısı (birinci ömür)
OZN_PENCERESI = 100       # öznitelikler yalnızca ilk 100 çevrimden türetilir


def sentetik_veri(n_hucre: int = 180, seed: int = SEED) -> pd.DataFrame:
    """Severson-benzeri SENTETİK tablo. Gruplar = kimya/protokol (Mondrian denemesi için).
    Uyarı: 'NMC' grubu gerçek Severson verisinde yoktur (o veri tamamen LFP/grafit'tir);
    burada yalnızca 'gürültüsü farklı bir grup' simüle etmek için kullanılmıştır."""
    rng = np.random.default_rng(seed)
    gruplar = rng.choice(["LFP_hizli", "LFP_yavas", "NMC"], n_hucre, p=[0.45, 0.35, 0.20])

    log_var = rng.normal(-4.5, 0.55, n_hucre)
    log_min = 0.8 * log_var + rng.normal(-0.9, 0.25, n_hucre)
    egim = rng.normal(-2e-5, 1.2e-5, n_hucre)
    q2 = rng.normal(1.07, 0.012, n_hucre)
    ir = rng.normal(3e-4, 2e-4, n_hucre)
    sarj = np.where(gruplar == "LFP_yavas", rng.normal(14, 1.5, n_hucre), rng.normal(10, 1.5, n_hucre))
    tmax = 30 + 0.6 * (14 - sarj) + rng.normal(4, 1.5, n_hucre)

    grup_ofset = pd.Series(gruplar).map({"LFP_hizli": 0.0, "LFP_yavas": 0.10, "NMC": -0.08}).values
    grup_gurultu = pd.Series(gruplar).map({"LFP_hizli": 0.07, "LFP_yavas": 0.06, "NMC": 0.13}).values

    log10_omur = (2.85 - 0.42 * (log_var + 4.5) - 0.10 * (log_min - (0.8 * -4.5 - 0.9))
                  + 1500 * egim - 120 * ir - 0.006 * (tmax - 37) + grup_ofset
                  + rng.normal(0, grup_gurultu))
    omur = np.clip(10 ** log10_omur, 120, 2600).round()

    df = pd.DataFrame({
        "hucre_id": [f"H{i:03d}" for i in range(n_hucre)],
        "grup": gruplar,
        "log_var_dQ": log_var, "log_min_dQ": log_min, "kapasite_egim": egim,
        "kapasite_c2": q2, "ic_direnc_degisim": ir, "max_sicaklik": tmax,
        "sarj_suresi": sarj, HEDEF: omur,
    })
    df.attrs["kaynak"] = "sentetik"
    return df


def csv_oku(yol: str) -> pd.DataFrame:
    df = pd.read_csv(yol)
    eksik = {"hucre_id", "grup", HEDEF, *OZNITELIKLER} - set(df.columns)
    if eksik:
        raise ValueError(f"Eksik sütunlar: {eksik}")
    df.attrs["kaynak"] = "gercek"
    return df


def sizinti_denetimi(df: pd.DataFrame, pencere: int = OZN_PENCERESI) -> list:
    """Veri hattı denetimi. DİKKAT: Bu fonksiyon özniteliklerin 'gerçekten' yalnızca ilk
    `pencere` çevrimden türetildiğini KANITLAYAMAZ — o, öznitelik çıkarım kodunun (gercek_veri_hazirla.py)
    sorumluluğudur ve orada elle gözden geçirilmelidir. Burada yapılanlar:
      (1) her hücre tek satır mı, (2) eksik değer var mı, (3) hedef pencereden kısa mı,
      (4) bir öznitelik hedefi 'neredeyse birebir' mi açıklıyor (|korelasyon| > 0.98 -> şüpheli),
      (5) sabit (varyansı sıfır) öznitelik var mı.
    Kritik hatalarda AssertionError, şüphelerde uyarı listesi döner."""
    uyarilar = []
    assert df["hucre_id"].is_unique, "Her hücre tek satır olmalı (hücre bazlı bölme için)."
    assert not df[OZNITELIKLER + [HEDEF]].isna().any().any(), "Öznitelik/hedefte eksik değer var."
    kisa = int((df[HEDEF] <= pencere).sum())
    assert kisa == 0, f"{kisa} hücrenin ömrü öznitelik penceresinden ({pencere} çevrim) kısa -> sızıntı riski"
    ly = np.log10(df[HEDEF].values)
    for s in OZNITELIKLER:
        x = df[s].values
        if np.std(x) == 0:
            uyarilar.append(f"'{s}' sabit (varyans = 0).")
            continue
        r = abs(np.corrcoef(x, ly)[0, 1])
        if r > 0.98:
            uyarilar.append(f"'{s}' hedefle |r|={r:.3f}: hedeften türetilmiş olabilir (sızıntı şüphesi).")
    return uyarilar
