# Raw numeric thesis data (`raw_thesis_data/`)

This directory holds every number reported in chapter 4 of the thesis in two
forms: the unmodified per-file source measurements and the statistical
aggregates (mean, SD, 95% CI) that appear in tables and figures.

## Layout

### 1. `0_all_thesis_numerics.csv`
Master file in long format: **one value per row**. Columns:

| column | meaning |
|--------|---------|
| `table_id`    | table identifier (e.g. `baseline_test_gap0`, `gap_dnsmos_test`, `cat_emocja_PESQ`) |
| `model`       | model name (e.g. `MelReGAN`, `RVAE`, `X_noisy`) |
| `metric`      | metric name (`PESQ`, `STOI`, `DNSMOS_P808`, `WER`, `RTF`, …) |
| `category`    | emotion / speaking-style category (empty for tables without split) |
| `gap_ms`      | transmission gap length in ms (empty for tables without split) |
| `column_used` | source CSV column used for the aggregate |
| `n`           | sample count |
| `mean`        | arithmetic mean |
| `sd`          | sample standard deviation (ddof=1) |
| `ci95`        | 95% confidence interval half-width (`1.96 · SD / √n`) |
| `source_file` | source CSV the values were read from |

### 2. `agg_XX_*.csv`
Per-table aggregates:

| file | thesis table |
|------|--------------|
| `agg_01_baseline_test_gap0.csv` | tab:porownanie_baseline |
| `agg_02_gap_dnsmos_test.csv`    | tab:porownanie_gap_dnsmos |
| `agg_03_gap_wer_test.csv`       | tab:porownanie_wer |
| `agg_04_blind.csv`              | tab:porownanie_blind |
| `agg_05_performance.csv`        | tab:porownanie_perf |
| `agg_06_melregan_baseline.csv`  | tab:melregan_baseline |
| `agg_07_melregan_gap.csv`       | tab:melregan_gap |
| `agg_08_melregan_blind.csv`     | tab:melregan_blind |
| `agg_10..14_cat_emocja_*.csv`   | tab:cat_emo_{pesq,stoi,dnsmos,squim_mos,wer} |
| `agg_15..19_cat_styl_*.csv`     | tab:cat_styl_{pesq,stoi,dnsmos,squim_mos,wer} |

### 3. `rawA_source_measurements/`
Copies of the per-file (per-audio) CSVs from `results/`:
- intrusive + reference-free metrics for every model × every gap,
- WER measurements,
- blind-set measurements,
- `test_categories.csv` (file_id → emotion + style mapping).

### 4. `rawB_source_performance/`
Copies of the performance manifests (`_enhancement_manifest-*.csv`) from
`results_performance/`. Each file is prefixed with the model name to avoid
collisions.

## Formulas

- mean:   `mean = (1/n) · Σ x_i`
- std:    `s = sqrt( (1/(n-1)) · Σ (x_i − mean)^2 )`
- 95% CI: `mean ± 1.96 · s / sqrt(n)`

NaN values and rows with `status = error` are dropped before aggregation.

## MelReGAN — the `vs_hfg` convention

For intrusive metrics (PESQ, STOI, ESTOI, SI-SDR) MelReGAN reports both
`_vs_hfg` and `_vs_clean` variants. The thesis uses `vs_hfg` because it
subtracts the HiFi-GAN vocoder loss present in the clean reference; other
models use the default `_vs_clean` variant. The `column_used` column always
records which variant was aggregated.

## Reproducing

```bash
.venv/bin/python evaluation/collect_raw_thesis_data.py
```

The script is deterministic — the same source CSVs produce identical outputs.
