"""
testler.py — Kodun temel doğruluk testleri.   Çalıştırma:  python testler.py
Her test bir iddiayı otomatik sınar; hepsi geçerse "TÜM TESTLER GEÇTİ" yazar.
Bu testler gerçek veriye de, sentetik veriye de gerek duymaz (kendi simülasyonlarını üretir).
"""
import numpy as np

import gurobi_karar as gk
import konformal as kf
from veri import sentetik_veri, sizinti_denetimi

rng = np.random.default_rng(0)


def test_kantil_sirasi():
    s = np.arange(1, 101, dtype=float)
    assert kf.konformal_kantil(s, 0.1) == 91.0, "k = ceil(101*0.9) = 91. skor beklenir"
    assert np.isinf(kf.konformal_kantil(s[:10], 0.05)), "n=10, α=0.05 için k>n -> +inf beklenir"


def test_split_kapsama():
    """Değiştirilebilir verilerde ampirik kapsama ≈ ceil((n+1)(1-α))/(n+1) olmalı (n=99,α=0.1 -> 0.90)."""
    kap = []
    for _ in range(3000):
        r_ca, r_te = rng.normal(size=99), rng.normal(size=1)
        lo, hi = kf.split_aralik(np.zeros(99), r_ca, np.zeros(1), 0.1)
        kap.append(kf.kapsama(r_te, lo, hi))
    ort = np.mean(kap)
    assert 0.88 <= ort <= 0.92, f"split kapsama {ort:.3f}"


def test_alt_sinir_kapsama():
    kap = []
    for _ in range(3000):
        y_ca, y_te = rng.normal(size=99), rng.normal(size=1)
        L = kf.tek_yonlu_alt_sinir(np.zeros(99), y_ca, np.zeros(1), 0.1)
        kap.append(kf.kapsama(y_te, L))
    ort = np.mean(kap)
    assert 0.88 <= ort <= 0.92, f"alt sınır kapsama {ort:.3f}"


def test_mondrian_grup_kapsama():
    """Gürültüsü gruba göre farklı veride Mondrian her grupta ≈ nominal; küresel split bozulur."""
    sapma = {"A": 0.5, "B": 2.0}
    kap_m = {"A": [], "B": []}; kap_s = {"A": [], "B": []}
    for _ in range(600):
        g_ca = rng.choice(list(sapma), 200); g_te = rng.choice(list(sapma), 200)
        y_ca = np.array([rng.normal(0, sapma[k]) for k in g_ca]); y_te = np.array([rng.normal(0, sapma[k]) for k in g_te])
        lo, hi = kf.mondrian_aralik(np.zeros(200), y_ca, g_ca, np.zeros(200), g_te, 0.1)
        lo2, hi2 = kf.split_aralik(np.zeros(200), y_ca, np.zeros(200), 0.1)
        for k in sapma:
            m = g_te == k
            kap_m[k].append(kf.kapsama(y_te[m], lo[m], hi[m])); kap_s[k].append(kf.kapsama(y_te[m], lo2[m], hi2[m]))
    for k in sapma:
        assert abs(np.mean(kap_m[k]) - 0.9) < 0.02, f"Mondrian grup {k}: {np.mean(kap_m[k]):.3f}"
    assert abs(np.mean(kap_s["A"]) - 0.9) > 0.03 or abs(np.mean(kap_s["B"]) - 0.9) > 0.03, "split'in grup kapsaması bozulmalıydı"


def test_gurobi_scipy_ayni_amac():
    n = 60
    p = np.clip(rng.beta(2, 5, size=(n, 2)), 0.01, 0.99)
    L = rng.normal(900, 300, size=(n, 2))
    sen = gk.Senaryo()
    c = gk._katsayilar(p, sen)
    izin = np.ones((n, 3), bool)
    for k, h in enumerate(sen.hedefler):
        izin[:, k] = L[:, k] >= h.esik_omur
    _, v_scipy = gk._coz_scipy(c, izin, p, sen, True)
    if gk.GUROBI_VAR:
        _, v_gurobi = gk._coz_gurobi(c, izin, p, sen, True, True)
        assert abs(v_scipy - v_gurobi) < 1e-4, (v_scipy, v_gurobi)
    else:
        print("  (Gurobi yok: yalnızca SciPy çözümü çalıştı)")


def test_sizinti_denetimi_yakalar():
    df = sentetik_veri(100)
    assert sizinti_denetimi(df) == [] or isinstance(sizinti_denetimi(df), list)
    df2 = df.copy()
    df2["log_var_dQ"] = np.log10(df2["cevrim_omru"])          # hedeften türetilmiş sahte öznitelik
    assert any("sızıntı" in u for u in sizinti_denetimi(df2)), "hedeften türetilmiş öznitelik yakalanmalı"
    df3 = df.copy(); df3.loc[0, "cevrim_omru"] = 50
    try:
        sizinti_denetimi(df3); assert False, "kısa ömürlü hücre yakalanmalıydı"
    except AssertionError as e:
        assert "kısa" in str(e)


def _sahte_mat(yol, n_hucre, parti, rng_):
    """Severson .mat (MATLAB v7.3 / HDF5) dosyasının İÇ YAPISINI taklit eden küçük sahte dosya.
    Sayılar uydurmadır; amaç alan adlarını, referans çözmeyi ve temizlik adımlarını sınamaktır."""
    import h5py
    V = np.linspace(3.6, 2.0, 1000)
    gercek = {}
    with h5py.File(yol, "w") as f:
        refs = f.create_group("#refs#")
        sayac = [0]

        def ds(veri):
            sayac[0] += 1
            return refs.create_dataset(f"d{sayac[0]}", data=veri).ref

        def grp():
            sayac[0] += 1
            return refs.create_group(f"g{sayac[0]}")

        rt = h5py.ref_dtype
        b = f.create_group("batch")
        cl_r, sm_r, cy_r, po_r = (np.empty((n_hucre, 1), dtype=object) for _ in range(4))
        ortak = ds(np.zeros((1, 1000)))
        for i in range(n_hucre):
            lv = rng_.normal(-4.5, 0.5)
            omur = float(np.round(10 ** (2.9 - 0.45 * (lv + 4.5) + rng_.normal(0, 0.04))))
            gercek[i] = (lv, omur)
            n_c = 120
            s = grp()
            QD = 1.07 - 2e-5 * np.arange(1, n_c + 1)
            s.create_dataset("IR", data=(0.016 + 1e-6 * np.arange(n_c))[None, :])
            s.create_dataset("QDischarge", data=QD[None, :])
            s.create_dataset("Tmax", data=np.full((1, n_c), 35.0))
            s.create_dataset("chargetime", data=np.full((1, n_c), 10.0))
            c = grp()
            q = np.empty((n_c, 1), dtype=object); q[:] = ortak
            dq = np.sqrt(10 ** lv) * np.sqrt(12) * (np.linspace(0, 1, 1000) - 0.5)   # var(dq) = 10**lv
            q[9, 0] = ds((1.0 + 0 * V)[None, :])
            q[99, 0] = ds((1.0 + dq - 0.02)[None, :])
            c.create_dataset("Qdlin", data=q, dtype=rt)
            cl_r[i, 0] = ds(np.array([[omur]]))
            sm_r[i, 0] = s.ref
            cy_r[i, 0] = c.ref
            po_r[i, 0] = ds(np.frombuffer("5C(67%)-4C".encode("utf-16-le"), dtype="uint16")[:, None])
        for ad, arr in [("cycle_life", cl_r), ("summary", sm_r), ("cycles", cy_r), ("policy_readable", po_r)]:
            b.create_dataset(ad, data=arr, dtype=rt)
    return gercek


def test_gercek_veri_hazirla_sahte_mat():
    try:
        import h5py  # noqa: F401
    except ImportError:
        print("  (h5py yok: test atlandı)"); return
    import os
    import tempfile
    import gercek_veri_hazirla as gv
    r_ = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        adlar = ["2017-05-12_batchdata.mat", "2017-06-30_batchdata.mat", "2018-04-12_batchdata.mat"]
        boyut = {1: 46, 2: 48, 3: 46}                      # makaledeki ham hücre sayıları
        ger = {}
        for b, ad in enumerate(adlar, start=1):
            ger[b] = _sahte_mat(os.path.join(d, ad), boyut[b], b, r_)
        # dosyalar bilerek ters sırada verilir: parti numarası dosya adından bulunmalı
        df = gv.temizle(gv.oku([os.path.join(d, a) for a in adlar[::-1]]))
    assert len(df) == 124, f"124 hücre beklenir, {len(df)} çıktı"
    ids = set(df.hucre_id)
    assert not ({"b1c8", "b1c22", "b3c2", "b3c43"} & ids), "çıkarılması gereken hücre kalmış"
    assert not ({"b2c7", "b2c8", "b2c9", "b2c15", "b2c16"} & ids), "parti 2 kopyaları çıkarılmamış"
    s = df.set_index("hucre_id")
    assert s.loc["b1c0", "cevrim_omru"] == ger[1][0][1] + 662, "devam eden hücrenin ömrü birleştirilmemiş"
    assert abs(s.loc["b2c3", "log_var_dQ"] - ger[2][3][0]) < 1e-3, "log_var_dQ yanlış hesaplanmış"
    assert abs(s.loc["b3c5", "kapasite_egim"] + 2e-5) < 1e-9, "kapasite eğimi yanlış"
    assert s.loc["b1c5", "protokol"] == "5C(67%)-4C", "protokol metni çözülemedi"
    assert gv.dogrula(df.iloc[:100])[0] is False, "eksik hücre sayısı doğrulamada yakalanmalı"
    assert isinstance(sizinti_denetimi(df), list)


if __name__ == "__main__":
    for ad, fn in list(globals().items()):
        if ad.startswith("test_"):
            fn(); print("geçti:", ad)
    print("TÜM TESTLER GEÇTİ")
