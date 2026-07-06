# Podsumowanie obliczeń metryk

Katalog danych źródłowych: `/Users/hubertmaka/Desktop/Evaluation/MGR Wyniki`

Katalog wydajności: `/Users/hubertmaka/Desktop/Evaluation/MGR Wydajność Modeli`

Kategoryzacja próbek: `/Users/hubertmaka/Desktop/Evaluation/test_categories.csv`


## Formuły

- Średnia $m = \frac{1}{n}\sum x_i$
- Odchylenie standardowe (próbkowe, ddof=1): $s = \sqrt{\frac{1}{n-1}\sum(x_i - m)^2}$
- 95% CI: $\overline{x} \pm 1{,}96 \cdot s / \sqrt{n}$

## Liczba próbek

| Zbiór | n |
|-------|---|
| test/CDiffuSE | 597 |
| test/CleanUNet | 597 |
| test/Conv-TasNet | 597 |
| test/HiFi-GAN | 597 |
| test/MelReGAN | 597 |
| test/MetricGAN+ | 597 |
| test/RVAE | 597 |
| test/SGMSE+ | 597 |
| test/X_noisy | 290 |

## Pliki wynikowe

- `baseline_mean_ci.csv`
- `gap_dnsmos_mean_ci.csv`
- `gap_wer_mean_ci.csv`
- `blind_mean_ci.csv`
- `perf_mean_ci.csv`
- `melregan_baseline_mean_ci.csv`
- `melregan_gap_mean_ci.csv`
- `melregan_blind_mean_ci.csv`
- `categories_emocja_PESQ_mean_ci.csv`
- `categories_emocja_STOI_mean_ci.csv`
- `categories_emocja_DNSMOS_P.808_mean_ci.csv`
- `categories_emocja_SQUIM_MOS_mean_ci.csv`
- `categories_emocja_WER_mean_ci.csv`
- `categories_styl_PESQ_mean_ci.csv`
- `categories_styl_STOI_mean_ci.csv`
- `categories_styl_DNSMOS_P.808_mean_ci.csv`
- `categories_styl_SQUIM_MOS_mean_ci.csv`
- `categories_styl_WER_mean_ci.csv`

Snippety LaTeX (bez otoczki `\begin{tabular}`) w `tex_snippets/`.