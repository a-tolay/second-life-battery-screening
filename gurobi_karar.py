"""
gurobi_karar.py — Maliyet-duyarlı kabul/ret ve atama modeli (İP-4, H1/H2)

Karar: her modül i, bir hedefe k atanır:  k ∈ {Sebeke (yüksek ömür şartı), Ev_depolama (düşük şart), Geri_donusum}
Değişken: x[i,k] ∈ {0,1}

Amaç (beklenen kâr, maksimize):
    Σ_i Σ_k x[i,k] * [ v_k * (1 - p_ik)  -  C_FA_k * p_ik  -  c_hazirlik_k ]   +  hurda * Σ_i x[i,GD]
  p_ik = P(gerçek ömür < T_k | x_i)  -> konformal tahmin dağılımından
  Geri dönüşüm: sabit hurda değeri, risk yok.
  Not: Yanlış RET maliyeti amaçta AÇIKÇA yoktur; sağlam modülün geri dönüşüme gitmesiyle kaçırılan
  (v_k - c_k - hurda) fırsat maliyeti olarak dolaylı yer alır. (H2 haritasında ise açık maliyet oranı kullanılır.)

Kısıtlar:
  (1) Σ_k x[i,k] = 1                         her modül tek yere
  (2) Σ_i x[i,k] <= D_k                       talep/kapasite (modül sayısı)
  (3) Σ_i (p_ik - ε_k) x[i,k] <= 0            kabul edilenlerde ORTALAMA yanlış-kabul olasılığı <= ε_k
  (4) L_ik < T_k  =>  x[i,k] = 0              konformal alt-sınır kuralı (sert kısıt);
      L_ik, α = ε_k ile hesaplanır -> (3) ve (4) aynı risk düzeyine bağlanır (revizyonla eklendi).

Gurobi yoksa aynı model SciPy MILP (HiGHS) ile çözülür — amaç değeri aynıdır (birebir aynı atama
olmayabilir: eşit değerli alternatif çözümler olabilir). Ücretsiz pip lisansı ~2000 değişken/kısıt ile sınırlıdır.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_VAR = True
except ImportError:
    GUROBI_VAR = False


@dataclass
class Hedef:
    ad: str
    esik_omur: float        # T_k: kabul için gereken çevrim ömrü (birinci-ömür ömrüne uygulanan vekil eşik)
    deger: float            # v_k: başarılı kullanımda gelir (göreli birim, senaryo)
    yanlis_kabul: float     # C_FA_k: erken arıza/garanti maliyeti
    hazirlik: float         # c_k: test + yeniden paketleme
    talep: int              # D_k
    risk_butcesi: float     # ε_k


@dataclass
class Senaryo:
    hedefler: list = field(default_factory=lambda: [
        Hedef("Sebeke", 1000, 100.0, 250.0, 15.0, talep=25, risk_butcesi=0.05),
        Hedef("Ev_depolama", 600, 70.0, 150.0, 12.0, talep=40, risk_butcesi=0.10),
    ])
    hurda_degeri: float = 20.0


def _katsayilar(p_risk, sen):
    n = p_risk.shape[0]
    K = len(sen.hedefler)
    c = np.zeros((n, K + 1))
    for k, h in enumerate(sen.hedefler):
        c[:, k] = h.deger * (1 - p_risk[:, k]) - h.yanlis_kabul * p_risk[:, k] - h.hazirlik
    c[:, K] = sen.hurda_degeri
    return c


def coz(p_risk: np.ndarray, alt_sinir: np.ndarray, sen: Senaryo,
        alt_sinir_kurali: bool = True, risk_kisiti: bool = True, sessiz: bool = True):
    """p_risk: (n, K) yanlış-kabul olasılıkları; alt_sinir: (n, K) hedef-bazlı konformal alt sınır
    (tek boyutlu verilirse tüm hedeflere uygulanır). Döner: atama (K = geri dönüşüm), amaç değeri."""
    n, K = p_risk.shape
    alt_sinir = np.asarray(alt_sinir, float)
    if alt_sinir.ndim == 1:
        alt_sinir = np.repeat(alt_sinir[:, None], K, axis=1)
    c = _katsayilar(p_risk, sen)
    izin = np.ones((n, K + 1), bool)
    if alt_sinir_kurali:
        for k, h in enumerate(sen.hedefler):
            izin[:, k] = alt_sinir[:, k] >= h.esik_omur
    if GUROBI_VAR:
        return _coz_gurobi(c, izin, p_risk, sen, risk_kisiti, sessiz)
    return _coz_scipy(c, izin, p_risk, sen, risk_kisiti)


def _coz_gurobi(c, izin, p, sen, risk_kisiti, sessiz):
    n, K1 = c.shape
    m = gp.Model("ikinci_omur_atama")
    m.Params.OutputFlag = 0 if sessiz else 1
    x = m.addVars(n, K1, vtype=GRB.BINARY, name="x")
    m.setObjective(gp.quicksum(c[i, k] * x[i, k] for i in range(n) for k in range(K1)), GRB.MAXIMIZE)
    m.addConstrs((x.sum(i, "*") == 1 for i in range(n)), name="tek_atama")
    for k, h in enumerate(sen.hedefler):
        m.addConstr(x.sum("*", k) <= h.talep, name=f"talep_{h.ad}")
        if risk_kisiti:
            m.addConstr(gp.quicksum((p[i, k] - h.risk_butcesi) * x[i, k] for i in range(n)) <= 0,
                        name=f"risk_{h.ad}")
    for i in range(n):
        for k in range(K1):
            if not izin[i, k]:
                x[i, k].UB = 0          # konformal alt-sınır kuralı
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi durum kodu: {m.Status}")
    atama = np.array([max(range(K1), key=lambda k: x[i, k].X) for i in range(n)])
    return atama, m.ObjVal


def _coz_scipy(c, izin, p, sen, risk_kisiti):
    from scipy.optimize import Bounds, LinearConstraint, milp
    n, K1 = c.shape
    N = n * K1
    idx = lambda i, k: i * K1 + k
    A, lo, hi = [], [], []
    for i in range(n):                                   # tek atama
        r = np.zeros(N); r[[idx(i, k) for k in range(K1)]] = 1
        A.append(r); lo.append(1); hi.append(1)
    for k, h in enumerate(sen.hedefler):
        r = np.zeros(N); r[[idx(i, k) for i in range(n)]] = 1
        A.append(r); lo.append(-np.inf); hi.append(h.talep)          # talep
        if risk_kisiti:
            r = np.zeros(N); r[[idx(i, k) for i in range(n)]] = p[:, k] - h.risk_butcesi
            A.append(r); lo.append(-np.inf); hi.append(0)            # risk bütçesi
    res = milp(-c.ravel(), constraints=LinearConstraint(np.array(A), lo, hi),
               integrality=np.ones(N), bounds=Bounds(0, izin.ravel().astype(float)))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(n, K1).argmax(1), -res.fun


def gerceklesen_sonuc(atama, y_gercek, sen: Senaryo) -> dict:
    """Gerçek ömürlerle (test setinde bilinen) kararın sonucunu hesapla.
    yanlis_ret: herhangi bir hedefin şartını karşıladığı halde geri dönüşüme giden modül sayısı.
    DİKKAT: Bu sayı yalnızca temkinli karardan değil, TALEP/KAPASİTE doluluğundan da doğar
    (Oracle satırı bu 'kaçınılmaz' tabanı gösterir)."""
    K = len(sen.hedefler)
    kar, yk, yr, kabul = 0.0, 0, 0, 0
    for i, k in enumerate(atama):
        if k == K:
            kar += sen.hurda_degeri
            yr += int(any(y_gercek[i] >= h.esik_omur for h in sen.hedefler))
        else:
            h = sen.hedefler[k]; kabul += 1
            ok = y_gercek[i] >= h.esik_omur
            kar += (h.deger if ok else -h.yanlis_kabul) - h.hazirlik
            yk += int(not ok)
    return {"kabul": kabul, "yanlis_kabul": yk, "yanlis_ret": yr,
            "yanlis_kabul_orani": yk / max(kabul, 1), "gerceklesen_kar": round(kar, 1)}


def atama_tablosu(atama, sen, hucre_id):
    adlar = [h.ad for h in sen.hedefler] + ["Geri_donusum"]
    return pd.DataFrame({"hucre_id": hucre_id, "hedef": [adlar[k] for k in atama]})
