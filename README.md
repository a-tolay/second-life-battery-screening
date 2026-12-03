# İkinci Ömür Batarya Uygunluk Taraması — Revize Kod

Konformal (kapsama garantili) ömür tahmini + Gurobi ile maliyet-duyarlı kabul/ret ve atama.

> **UYARI:** Varsayılan çalıştırma **sentetik** veri kullanır. Sentetik veriyle üretilen sayılar bataryalar
> hakkında bilimsel bulgu **değildir**; yalnızca kodun çalıştığını gösterir. Rapordaki bulgular için
> `gercek_veri_hazirla.py` + `--csv` ile gerçek veri kullanılmalıdır.

## Kurulum
```bash
pip install -r requirements.txt
```
Gurobi: `pip install gurobipy` ücretsiz, boyut sınırlı lisansla gelir (~2000 değişken/kısıt; bu proje 300 ikili değişken kullanır).
Gurobi bulunamazsa aynı model SciPy/HiGHS ile çözülür.

## Çalıştırma
```bash
python testler.py                      # önce testler (1-2 dk)
python calistir.py                     # sentetik veri, 20 tekrar (~10 dk) -> sonuclar/
python gercek_veri_hazirla.py --mat 2017-05-12_*.mat 2017-06-30_*.mat 2018-04-12_*.mat --cikti ozellikler.csv
                                       # sonunda "Doğrulama geçti" yazmalı (124 hücre)
python calistir.py --csv ozellikler.csv --tekrar 50     # gerçek veriyle (124 hücre hızlı; tekrarı artırın)
python dis_dogrulama.py --csv ozellikler.csv --test_grubu batch3   # İP-5: parti arası dış doğrulama
python calistir.py --model GaussSureci     # noktasal modeli elle sabitle (varsayılan: auto)
```

## Dosyalar
| Dosya | İş paketi | İçerik |
|---|---|---|
| `veri.py` | İP-1 | Sentetik veri (uyarılı), CSV okuyucu, veri hattı/sızıntı denetimi |
| `gercek_veri_hazirla.py` | İP-1 | Severson .mat -> öznitelik CSV; yazarların veri temizliği (124 hücre) ve otomatik doğrulama. Sahte .mat ile test edildi, gerçek dosyayla bu ortamda çalıştırılamadı |
| `dis_dogrulama.py` | İP-5 | Bir partiyi tamamen dışarıda bırakıp doğruluk, kapsama ve kararları ölçer (dağılım kayması) |
| `modeller.py` | İP-2 / S1 | Elastik ağ, gradyan artırma, Gauss süreci; hücre bazlı CV; negatif kontrol; öznitelik önemi |
| `konformal.py` | İP-3 / S2 | Split, normalize, CQR, Mondrian; tek yönlü alt sınır; risk olasılığı |
| `gurobi_karar.py` | İP-4 / H1-H2 | Gurobi MILP: modül -> Şebeke / Ev depolama / Geri dönüşüm |
| `calistir.py` | hepsi | Tüm deneyler, tablolar (CSV), grafikler (PNG), `calistirma_bilgisi.txt` |
| `testler.py` | — | Konformal kapsama, kuantil sırası, Gurobi=SciPy, sızıntı denetimi, sahte .mat ile veri hazırlama testleri |

## Gerçek veride bilinmesi gerekenler
- 124 hücre %50/%25/%25 bölünür: 31 test, ~31 kalibrasyon hücresi. Kalibrasyonda parti başına 15'ten az hücre
  düştüğünden **Mondrian küresel kuantile düşer (≈ Split)**; `calistir.py` bunu uyarı olarak basar.
- Gurobi talepleri (D_k) 100 test modülü içindir; test kümesi farklıysa aynı oranda ölçeklenir (31 hücre -> 8 / 12).
- Test kümesi küçük olduğundan sonuçlar daha gürültülüdür; `--tekrar 50` veya daha fazlası önerilir.

## Gurobi modeli (özet)
max Σ x[i,k]·(v_k(1−p_ik) − C_FA,k·p_ik − c_k) + hurda·x[i,GD]
s.t.  Σ_k x[i,k] = 1;  Σ_i x[i,k] ≤ D_k;  Σ_i (p_ik − ε_k) x[i,k] ≤ 0;  L_ik < T_k ⇒ x[i,k] = 0
p_ik: grup içi konformal kalibrasyon artıklarından; L_ik: hedef-bazlı (α = ε_k) tek yönlü Mondrian alt sınır.
Tüm maliyet ve eşikler **senaryo parametresidir** (`gurobi_karar.Senaryo`), piyasa verisi değildir.
Eşikler birinci ömür çevrim ömrüne uygulanan **vekil** eşiklerdir.
