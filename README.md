# Second-Life Battery Screening with Conformal Prediction and Gurobi

**English** | [Türkçe](README_TR.md)

This repository contains the code and data for an engineering design course project on screening
retired lithium-ion cells for second-life use. The pipeline has three layers:

1. **Early life prediction:** cycle life is predicted from features of the first 100 cycles
   (elastic net, gradient boosting, Gaussian process).
2. **Conformal prediction:** prediction intervals and one-sided lower bounds with a finite-sample
   coverage guarantee (split, normalized, CQR and Mondrian variants).
3. **Cost-sensitive decision:** a mixed-integer program solved with Gurobi assigns each cell to grid
   storage, home storage or recycling, using conformal failure probabilities.

All results come from the public Severson et al. (2019) dataset (124 LFP/graphite cells).

## Repository contents

| File / folder | What it does |
|---|---|
| `ozellikler.csv` | Feature table of the 124 cells (7 features + cycle life + batch). Enough to reproduce every result. |
| `gercek_veri_hazirla.py` | Builds `ozellikler.csv` from the raw `.mat` files, including the authors' data cleaning and an automatic check. |
| `calistir.py` | Runs all main experiments (S1, S2, H1, H2, Gurobi policies) and writes tables and figures. |
| `dis_dogrulama.py` | Batch-held-out external validation (train on batches 1–2, test on batch 3). |
| `veri.py`, `modeller.py`, `konformal.py`, `gurobi_karar.py` | Data handling, point models, conformal methods, Gurobi model. |
| `testler.py` | Automated tests (coverage, quantile order, Gurobi vs SciPy, data preparation). |
| `sonuclar/`, `sonuclar_ip5/` | Reference outputs used in the report, for comparison. |
| `requirements.txt` | Pinned package versions. |

File and variable names are in Turkish (e.g. *sonuçlar* = results, *dış doğrulama* = external validation).

## Setup

Python 3.12 is recommended. In a fresh virtual environment:

```bash
pip install -r requirements.txt
```

`pip install gurobipy` comes with a free, size-limited license (about 2000 variables or constraints).
This project needs at most 300 binary variables, so no academic license is required. If Gurobi is
not available, the same model is solved with SciPy/HiGHS.

## Reproducing the results

```bash
python testler.py                                                         # 1–2 min, should end with "TÜM TESTLER GEÇTİ"
python calistir.py --csv ozellikler.csv --tekrar 50                       # main experiments -> sonuclar/
python dis_dogrulama.py --csv ozellikler.csv --test_grubu batch3 --tekrar 50   # external validation -> sonuclar_ip5/
```

Each script takes a few minutes. Random seeds are fixed. Compare your output with the reference
folders; for example, you should get:

- Gaussian process: MAE 91.7 cycles, MAPE 12.4 % (`sonuclar/s1_noktasal_modeller.csv`)
- Gurobi MILP vs point rule: false-acceptance rate 9.4 % → 3.2 %, profit +167.4 ± 85.5
  (`sonuclar/gurobi_politika_karsilastirma.csv`, `sonuclar/gurobi_fark_ga.csv`)
- Held-out batch 3: MAE 210.4 cycles, split-conformal coverage 0.54 instead of 0.90
  (`sonuclar_ip5/ip5_dogruluk_kapsama.csv`)

Small differences in the last digits are possible on another operating system or with other package
versions, because the Gaussian process hyperparameter search depends on the numerical libraries.
In our tests this changed the selected model in 1 of 50 splits; the conclusions did not change.

## Building the feature table from raw data (optional)

The raw files are 2–3 GB each and are not stored here. Download the three batch files from
<https://data.matr.io/1/> (section *Batches*):

- `2017-05-12_batchdata_updated_struct_errorcorrect.mat`
- `2017-06-30_batchdata_updated_struct_errorcorrect.mat`
- `2018-04-12_batchdata_updated_struct_errorcorrect.mat`

Then run:

```bash
python gercek_veri_hazirla.py --mat 2017-05-12_batchdata_updated_struct_errorcorrect.mat 2017-06-30_batchdata_updated_struct_errorcorrect.mat 2018-04-12_batchdata_updated_struct_errorcorrect.mat --cikti ozellikler.csv
```

The script must end with `Doğrulama geçti: 124 hücre, ... corr = -0.93`. The cell count and the
correlation between `log_var_dQ` and log cycle life match the values reported by Severson et al. (2019).

## Synthetic mode

`python calistir.py` without `--csv` runs on synthetic data that mimics the structure of the real
dataset. It only checks that the code works; its numbers are **not** findings about batteries.

## Data source and citation

Severson, K. A., Attia, P. M., et al. (2019). Data-driven prediction of battery cycle life before
capacity degradation. *Nature Energy*, 4, 383–391. <https://doi.org/10.1038/s41560-019-0356-8>

The raw data belongs to its authors and is published at <https://data.matr.io/1/>. Please cite the
paper above if you use the data.

## Author

Asım Tolay — Engineering Design course project.
