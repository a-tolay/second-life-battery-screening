# Konformal Tahmin ve Gurobi ile İkinci Ömür Batarya Taraması

[English](README.md) | **Türkçe**

Bu depo, hizmetten çekilen lityum-iyon hücrelerin ikinci ömür kullanımına uygunluğunu tarayan bir
mühendislik tasarımı dersi projesinin kodunu ve verisini içerir. Yöntem üç katmandan oluşur:

1. **Erken ömür tahmini:** Çevrim ömrü, ilk 100 çevrimden çıkarılan özniteliklerle tahmin edilir
   (elastik ağ, gradyan artırma, Gauss süreci).
2. **Konformal tahmin:** Sonlu örneklemde kapsama garantisi olan tahmin aralıkları ve tek yönlü alt
   sınırlar üretilir (split, normalize, CQR ve Mondrian).
3. **Maliyet-duyarlı karar:** Gurobi ile çözülen karma tamsayılı bir model, konformal arıza
   olasılıklarını kullanarak her hücreyi şebeke depolama, ev depolama ya da geri dönüşüme atar.

Bütün sonuçlar herkese açık Severson vd. (2019) veri setinden (124 LFP/grafit hücre) elde edilmiştir.

## Depo içeriği

| Dosya / klasör | Görevi |
|---|---|
| `ozellikler.csv` | 124 hücrenin öznitelik tablosu (7 öznitelik + çevrim ömrü + parti). Bütün sonuçları yeniden üretmek için yeterlidir. |
| `gercek_veri_hazirla.py` | Ham `.mat` dosyalarından `ozellikler.csv` dosyasını üretir; yazarların veri temizliğini ve otomatik doğrulamayı içerir. |
| `calistir.py` | Ana deneylerin hepsini çalıştırır (S1, S2, H1, H2, Gurobi politikaları); tablo ve grafikleri yazar. |
| `dis_dogrulama.py` | Parti arası dış doğrulama (parti 1–2 ile eğitim, parti 3 ile test). |
| `veri.py`, `modeller.py`, `konformal.py`, `gurobi_karar.py` | Veri işleme, noktasal modeller, konformal yöntemler, Gurobi modeli. |
| `testler.py` | Otomatik testler (kapsama, kuantil sırası, Gurobi ile SciPy karşılaştırması, veri hazırlama). |
| `sonuclar/`, `sonuclar_ip5/` | Raporda kullanılan referans çıktılar (karşılaştırma için). |
| `requirements.txt` | Sabitlenmiş paket sürümleri. |

## Kurulum

Python 3.12 önerilir. Yeni bir sanal ortamda:

```bash
pip install -r requirements.txt
```

`pip install gurobipy` ücretsiz, boyut sınırlı bir lisansla gelir (yaklaşık 2000 değişken veya kısıt).
Bu proje en fazla 300 ikili değişken kullandığı için akademik lisans gerekmez. Gurobi bulunamazsa aynı
model SciPy/HiGHS ile çözülür.

## Sonuçları yeniden üretme

```bash
python testler.py                                                         # 1–2 dk, sonunda "TÜM TESTLER GEÇTİ" yazmalı
python calistir.py --csv ozellikler.csv --tekrar 50                       # ana deneyler -> sonuclar/
python dis_dogrulama.py --csv ozellikler.csv --test_grubu batch3 --tekrar 50   # dış doğrulama -> sonuclar_ip5/
```

Her betik birkaç dakika sürer ve rastgelelik sabit bir tohumla başlatılır. Çıktılarını referans
klasörlerle karşılaştır; örneğin şunları görmelisin:

- Gauss süreci: MAE 91,7 çevrim, MAPE %12,4 (`sonuclar/s1_noktasal_modeller.csv`)
- Gurobi MILP ile noktasal kural: yanlış kabul oranı %9,4 → %3,2, kâr +167,4 ± 85,5
  (`sonuclar/gurobi_politika_karsilastirma.csv`, `sonuclar/gurobi_fark_ga.csv`)
- Dışarıda bırakılan parti 3: MAE 210,4 çevrim, split konformal kapsaması 0,90 yerine 0,54
  (`sonuclar_ip5/ip5_dogruluk_kapsama.csv`)

Başka bir işletim sisteminde ya da farklı paket sürümleriyle son basamaklarda küçük farklar olabilir;
bunun nedeni Gauss süreci hiper-parametre aramasının sayısal kütüphanelere duyarlı olmasıdır.
Denemelerimizde bu fark 50 bölmenin birinde seçilen modeli değiştirmiş, sonuçların yorumunu
değiştirmemiştir.

## Öznitelik tablosunu ham veriden üretme (isteğe bağlı)

Ham dosyaların her biri 2–3 GB olduğu için burada tutulmuyor. Üç parti dosyasını
<https://data.matr.io/1/> adresinden (*Batches* bölümü) indir:

- `2017-05-12_batchdata_updated_struct_errorcorrect.mat`
- `2017-06-30_batchdata_updated_struct_errorcorrect.mat`
- `2018-04-12_batchdata_updated_struct_errorcorrect.mat`

Sonra şunu çalıştır:

```bash
python gercek_veri_hazirla.py --mat 2017-05-12_batchdata_updated_struct_errorcorrect.mat 2017-06-30_batchdata_updated_struct_errorcorrect.mat 2018-04-12_batchdata_updated_struct_errorcorrect.mat --cikti ozellikler.csv
```

Betik `Doğrulama geçti: 124 hücre, ... corr = -0.93` satırıyla bitmelidir. Hücre sayısı ve
`log_var_dQ` ile log ömür arasındaki korelasyon Severson vd. (2019)'da bildirilen değerlerle aynıdır.

## Sentetik mod

`python calistir.py` komutu `--csv` olmadan çalıştırılırsa, gerçek verinin yapısını taklit eden
sentetik veri kullanılır. Bu yalnızca kodun çalıştığını gösterir; çıkan sayılar bataryalar hakkında
**bulgu değildir**.

## Veri kaynağı ve atıf

Severson, K. A., Attia, P. M., vd. (2019). Data-driven prediction of battery cycle life before
capacity degradation. *Nature Energy*, 4, 383–391. <https://doi.org/10.1038/s41560-019-0356-8>

Ham veri yazarlarına aittir ve <https://data.matr.io/1/> adresinde yayımlanmaktadır. Veriyi
kullanırsan yukarıdaki makaleye atıf yap.

## Yazar

Asım Tolay — Mühendislik Tasarımı dersi projesi.
