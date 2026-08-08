# Zestaw ewaluacyjny do poprawy jakości mowy

[English](README.md) | **Polski**

To repozytorium odtwarza wyniki liczbowe i dźwiękowe pracy magisterskiej
*„MelReGAN: poprawa jakości mowy w dziedzinie spektrogramu melowego”*.
Zawiera:

- autorski model **MelReGAN** w samodzielnym pakiecie [`MelReGAN/`](MelReGAN/);
- nakładki inferencyjne dla siedmiu modeli odniesienia innych autorów
  (CDiffuSE, CleanUNet, Conv-TasNet, HiFi-GAN, MetricGAN+, RVAE, SGMSE+);
- skrypty liczące metryki (referencyjne: PESQ, STOI, ESTOI, SI-SDR;
  bezreferencyjne: DNSMOS, SQUIM; oparte na ASR: WER);
- skrypty agregujące i rysujące, generujące każdą tabelę i rysunek z
  rozdziału 4 pracy;
- podzbiór testowy EARS × WHAM! 16 kHz w katalogu [`test/`](test/)
  (dopasowane pliki czyste + zaszumione) oraz nagrania z
  [`blind_testset/`](blind_testset/).

## Powiązane repozytorium

Sam model — architektura MelReGAN, kod treningowy oraz samodzielne CLI do
oczyszczania pojedynczych plików i całych katalogów — znajduje się w osobnym
repozytorium:

**<https://github.com/hubertmaka/speech-enhancement>**

**To** repozytorium zawiera warstwę ewaluacyjną: sterowniki modeli
odniesienia, skrypty metryk (PESQ / STOI / ESTOI / SI-SDR / DNSMOS / SQUIM /
WER), agregację wyników oraz generowanie tabel i rysunków do pracy.

## Struktura katalogów

| Ścieżka | Przeznaczenie |
|------|---------|
| `MelReGAN/`             | Model autora: architektura, inferencja, CLI, generator przykładów |
| `CDiffuSE/`, `CleanUNet/`, `DVAE_SE/`, `sgmse/` | Wgrane źródła modeli innych autorów (bez modyfikacji) |
| `evaluation/`           | Skrypty metryk / WER / agregacji oraz sterowniki powłoki |
| `checkpoints/melregan/` | Checkpoint Lightning modelu MelReGAN używany wszędzie |
| `pretrained_models/`    | Buforowane wagi SpeechBrain HiFi-GAN + MetricGAN+ |
| `test/`                 | Zbiór testowy EARS × WHAM! 16 kHz: `noisy/`, `clean/`, `clean_aligned/`, `clean_hifigan/`, `clean_src/` |
| `blind_testset/`        | Rzeczywiste nagrania zaszumione, bez referencji czystej |
| `results/`              | Metryki per plik w CSV (dla modelu x przerwy x podzbioru) |
| `results_performance/`  | Manifesty oczyszczania z czasami per plik |
| `results_aggregated/`   | CSV ze średnią / odchyleniem / 95% CI używane w tabelach pracy |
| `raw_thesis_data/`      | Zbiorczy zrzut wszystkich liczb raportowanych w pracy |
| `figures/`              | Wykresy — `figures/{results,thesis,dataset,performance}` |
| `examples/`             | Deterministyczna prezentacja wejść / wyjść MelReGAN (generowana) |
| `test.csv`, `test_categories.csv`, `transcripts.json`, `high_res_metadata.csv`, `speaker_statistics.json`, `WHAM48kHz_audio_files 2.csv` | Metadane używane przez skrypty ewaluacyjne |
| `generate_ears_wham.py` | Odtwarza zmieszany zbiór EARS × WHAM! od zera |

## Konfiguracja

Repozytorium śledzi wyłącznie kod źródłowy i pliki CSV z wynikami. Wagi,
nagrania i środowisko wirtualne są wykluczone przez `.gitignore`, ponieważ
albo kosztują transfer (checkpointy, zbiory danych ~4 GB), albo odtwarzają się
deterministycznie (venv, `enhanced/`, `examples/`). Konfiguracja to zatem
pięcioetapowy bootstrap.

### 1. Python + środowisko wirtualne

Wymagany **Python 3.11+** (referencyjne `.venv` korzystało z 3.13). Karta GPU
NVIDIA jest opcjonalna — CPU działa, ale jest ok. 30x wolniejszy niż CUDA i
ok. 5x wolniejszy niż MPS.

```bash
python3 -m venv .venv
source .venv/bin/activate
bash install_deps.sh
```

`install_deps.sh` instaluje stos torcha z indeksu kół CUDA; na macOS oraz w
systemach Linux bez GPU należy podmienić indeks na koła CPU
(`--index-url https://download.pytorch.org/whl/cpu`).

Wszystkie poniższe polecenia zakładają, że `.venv/bin/python` jest w `PATH`
(przez `source .venv/bin/activate` albo przez poprzedzenie każdego polecenia
`./.venv/bin/python`).

### 2. Checkpoint MelReGAN

Umieść state-dict generatora w:

```
checkpoints/melregan/generator.pt   # ~45 MB
```

Plik jest zapisany jako bezpieczny `torch.save(state_dict)` — można go wczytać
przez `torch.load(..., weights_only=True)` bez efektów ubocznych.

### 3. Bufory SpeechBrain (pobierane automatycznie przy pierwszym uruchomieniu)

`MelReGAN/inference.py` uruchamia `speechbrain.inference.vocoders.HIFIGAN`,
który buforuje wagi w locie:

```
pretrained_models/speechbrain-hifigan-16k/    # wokoder HiFi-GAN 16 kHz
pretrained_models/metricgan-plus-voicebank/   # potrzebne tylko dla MetricGAN+
```

Ręczne pobieranie nie jest wymagane — pierwsze uruchomienie
`MelReGAN/scripts/*.sh` je wypełni. Na świeżym klonie zajmuje to ok. 200 MB.

Wagi modeli innych autorów **nie** są dołączone do repozytorium (zbyt duże dla
GitHuba). Aby je pobrać, postępuj zgodnie z oryginalnymi plikami README:

- `CleanUNet/exp/DNS-large-{full,high}/checkpoint/pretrained.pkl` — zobacz
  [`CleanUNet/README.md`](CleanUNet/README.md) (wydanie NVIDIA CleanUNet).
- `DVAE_SE/trained_models/` — zobacz [`DVAE_SE/README.md`](DVAE_SE/README.md).
- CDiffuSE, sgmse — checkpointy wskazywane przez ich własne sterowniki
  `evaluate_*.py`; zobacz pliki README w podkatalogach.

### 4. Zbiór testowy (mieszanka EARS × WHAM! 16 kHz)

`test/` to gotowy podzbiór ewaluacyjny (~1,9 GB, 597 krotek
(mówca, nagranie, SNR) dla czterech wydzielonych mówców EARS p104–p107).
Odtworzenie:

```bash
# 1. Pobierz korpusy źródłowe (akceptując ich licencje).
#    EARS       — https://sp-uhh.github.io/ears_dataset/   (~30 GB)
#    WHAM! 48k  — https://wham.whisper.ai/                (~17 GB)
# 2. Wskaż mikserowi katalog nadrzędny zawierający EARS/ i WHAM48kHz/:
python generate_ears_wham.py --data_dir path/to/parent --16k

# 3. Mikser tworzy <data_dir>/EARS-WHAM_v2_16k/{train,valid,test}/{noisy,clean}/;
#    przenieś (lub podlinkuj) podkatalog test/ do tego repozytorium:
mv path/to/parent/EARS-WHAM_v2_16k/test  ./test
```

Następnie:
- `test/noisy/<speaker>/<clip_id>_<snr>dB.wav` oraz
  `test/clean/<speaker>/<clip_id>.wav` powstają w mikserze.
- `test/clean_aligned/` — referencja czysta dopasowana długością do pliku
  zaszumionego. Budowa: `evaluation/build_clean_aligned.py`.
- `test/clean_hifigan/` — sygnał czysty przepuszczony przez HiFi-GAN (używany
  w wariancie `*_vs_hfg`). Budowa: `evaluation/run_hifigan_vocoder.py`.
- `test/clean_src/` — kopia `test/clean_aligned/` umieszczona w podkatalogu
  `noisy/`, aby `MelReGAN.evaluate --subset clean_src` widział oczekiwany
  układ. Wystarczy dowiązanie symboliczne.

### 5. Ślepy zbiór testowy

`blind_testset/` to płaski katalog 744 rzeczywistych nagrań 16 kHz bez
referencji czystej. **Nie jest częścią żadnego publicznego zbioru danych** —
nagrania powstały na potrzeby pracy i dostęp do nich jest ograniczony przez
autora. O dostęp należy poprosić przez skrzynkę kontaktową pracy, a pliki WAV
umieścić w `blind_testset/*.wav`.

Pomiń ten krok, jeżeli zależy Ci wyłącznie na odtworzeniu wyników z `test/`;
ścieżka ślepa (`MelReGAN/scripts/run_blind.sh`, `blind_*_metrics.csv`)
pozostanie wtedy nieaktywna.

## Dane testowe

- `test/noisy/` — 597 zaszumionych plików WAV, po jednym na krotkę
  (mówca, nagranie, SNR). SNR zakodowany jest w nazwie pliku. Układ:
  `test/noisy/<speaker>/<clip>.wav`.
- `test/clean/` — odpowiadająca referencja czysta w oryginalnej
  częstotliwości próbkowania.
- `test/clean_aligned/` — referencja czysta dopasowana do długości pliku
  zaszumionego, używana przy metrykach referencyjnych.
- `test/clean_hifigan/` — referencja czysta przepuszczona przez HiFi-GAN
  (wariant `*_vs_hfg` raportowany dla MelReGAN usuwa stratę wokodera obecną w
  `clean_aligned/`).
- `test/clean_src/` — te same pliki czyste udostępnione w katalogu `noisy/`,
  aby `MelReGAN.evaluate` mógł je wskazać przez `--subset clean_src`.
- `blind_testset/` — 744 płaskie pliki `*.wav` bez referencji czystej; mają
  zastosowanie wyłącznie metryki bezreferencyjne (DNSMOS, SQUIM).

Pliki pomocnicze używane w ewaluacji:

- `test.csv` — file_id → metadane nagrania dla zbioru testowego,
- `test_categories.csv` — file_id → emocja + styl mówienia,
- `transcripts.json` — transkrypcje wzorcowe (referencja dla WER),
- `high_res_metadata.csv`, `speaker_statistics.json` — statystyki zbioru
  danych używane przez `plot_dataset_stats.py`.

## Uruchamianie inferencji MelReGAN

Oczyszczenie każdego pliku w `test/noisy/`:

```bash
python -m MelReGAN.evaluate \
    --root_dir . --subset test \
    --enhanced_dir enhanced/melregan_test \
    --ckpt checkpoints/melregan/generator.pt \
    --device cpu
```

Powtórz z `--enable_time_holes --hole_length_ms {20,40,60,80,100}`, aby
odtworzyć wiersze dotyczące uzupełniania przerw. Wygodne sterowniki powłoki
znajdują się w `MelReGAN/scripts/`:

| Skrypt | Co uruchamia |
|--------|--------------|
| `MelReGAN/scripts/run_test_baseline.sh`  | Bazowe oczyszczanie zbioru testowego (przerwy ∈ {0, 20} ms) |
| `MelReGAN/scripts/run_test_gaps.sh`      | Oczyszczanie z przenikaniem o stałej mocy + przebieg metryk |
| `MelReGAN/scripts/run_clean_gaps.sh`     | Oczyszczanie sygnału czystego z wstrzykniętymi przerwami + WER |
| `MelReGAN/scripts/run_blind.sh`          | Oczyszczanie `blind_testset/` (przygotowuje dowiązania twarde) |

Każdy sterownik respektuje zmienne środowiskowe `DEVICE`, `SEG_BATCH`, `GAPS`
i `CKPT`.

## Uruchamianie ewaluacji modeli innych autorów

Wszystkie sterowniki modeli innych autorów znajdują się w `evaluation/` i mają
ten sam kształt CLI: przyjmują katalog zaszumiony i czysty (albo płaski
katalog ślepy) i produkują oczyszczone pliki WAV wraz z plikiem CSV metryk per
plik w katalogu `results/`.

| Model | Sterownik | Uwagi |
|-------|--------|-------|
| CDiffuSE     | `evaluation/evaluate_cdiffuse.py`     | Korzysta z `test/noisy/`, wymaga sklonowanego `CDiffuSE/` |
| CleanUNet    | `evaluation/evaluate_cleanunet.py`    | Używa wag z `CleanUNet/` (`CleanUNet/exp/`) |
| Conv-TasNet  | `evaluation/evaluate_convtasnet.py`   | Checkpoint Asteroid pobierany przy pierwszym uruchomieniu |
| HiFi-GAN     | `evaluation/evaluate_hifigan.py`      | Kaskada mel → wokoder HiFi-GAN (linia bazowa) |
| MetricGAN+   | `evaluation/evaluate_metricgan.py`    | SpeechBrain `speechbrain/metricgan-plus-voicebank` |
| RVAE         | `evaluation/evaluate_rvae.py`         | Używa wag z `DVAE_SE/trained_models/`; sterowniki wsadowe `evaluation/run_rvae_*.sh` |
| SGMSE+       | `evaluation/evaluate_sgmse.py`        | Oczekuje checkpointu `sgmse/` w repozytorium siostrzanym |

Przykład (Conv-TasNet na zaszumionym zbiorze testowym):

```bash
python evaluation/evaluate_convtasnet.py \
    --noisy_dir test/noisy \
    --clean_dir test/clean_aligned \
    --output_dir enhanced/convtasnet \
    --metrics_csv results/convtasnet_metrics.csv \
    --device cpu
```

Sterowniki powłoki dla RVAE uruchamiają wsadowo każdy wariant przerw:

```bash
bash evaluation/run_rvae_all_sequential.sh
bash evaluation/run_rvae_test_gaps.sh
bash evaluation/run_rvae_blind.sh
```

## Liczenie metryk

Po oczyszczeniu uruchom jedno z:

| Skrypt | Wejście | Wyjście |
|--------|-------|--------|
| `evaluation/calculate_metrics.py`         | `--enhanced_dir` + referencje czyste | PESQ/STOI/ESTOI/SI-SDR + DNSMOS/SQUIM per plik |
| `evaluation/calculate_metrics_blind.py`   | `--enhanced_dir` + `--noisy_dir` (ślepy) | Metryki bezreferencyjne na zbiorze ślepym |
| `evaluation/calculate_wer.py`             | `--audio_dir` + `transcripts.json` + `test.csv` | WER z modelu Wav2Vec2 |
| `evaluation/calculate_wer_per_gap.py`     | `--tag {clean,noisy} --src <dir>` | WER po wstrzyknięciu przerw {20,40,60,80,100} ms |
| `evaluation/calculate_noisy_with_gaps.py` | -- | Metryki sygnału zaszumionego z przerwami (dolna referencja) |
| `evaluation/calculate_hifigan_dnsmos_per_gap.py` | `--csv_dir results` | Uzupełnia DNSMOS w plikach CSV HiFi-GAN |

Każde polecenie zapisuje wynik w `results/` pod nazwą
`<model>_metrics[-{gap}ms][_vs_hfg].csv` lub `<model>_wer[-{gap}ms].csv`, dzięki
czemu agregacja odnajduje go automatycznie.

## Budowanie tabel do pracy

Potok dwuetapowy:

```bash
# 1. Skopiuj każdy źródłowy CSV i zbuduj główną tabelę liczbową w formacie długim.
.venv/bin/python evaluation/collect_raw_thesis_data.py
# -> raw_thesis_data/{0_all_thesis_numerics.csv, agg_*.csv, rawA_*, rawB_*, README.md}

# 2. Policz agregaty średnia +/- 95% CI gotowe do wklejenia do LaTeX-a.
.venv/bin/python evaluation/compute_thesis_metrics.py
# -> results_aggregated/*.csv + results_aggregated/tex_snippets/*.tex
```

Nazewnictwo `agg_XX_*.csv` odwzorowuje wprost tabele w pracy (zobacz
`raw_thesis_data/README.md`).

## Odtwarzanie rysunków

```bash
python evaluation/plot_results.py --input-dir results --output-dir figures/results
python evaluation/plot_dataset_stats.py
python evaluation/summarize_performance.py
python evaluation/summarize_model_sizes.py
```

`plot_results.py` generuje sekcję A (sam MelReGAN) i sekcję B (MelReGAN na tle
pozostałych modeli). Etykiety wykresów są po polsku, dzięki czemu pliki PNG
trafiają wprost do pracy.

## Przykłady

`MelReGAN/generate_examples.py` renderuje niewielką, deterministyczną
prezentację do katalogu `examples/`. Każdy wpis zawiera sygnał zaszumiony
podany na wejście MelReGAN, wyjście oczyszczone przez MelReGAN oraz — dla
`test/` — dopasowaną referencję czystą.

```bash
python -m MelReGAN.generate_examples \
    --root_dir . \
    --test_subset test --blind_dir blind_testset \
    --n_test 20 --n_blind 10 --seed 1337 \
    --out examples --device cpu
```

Pełne zestawienie znajduje się w [`examples/README.md`](examples/README.md).

## Atrybucja

Źródła modeli innych autorów są dołączone na ich oryginalnych licencjach —
zobacz pliki `LICENSE` w katalogach `CDiffuSE/`, `CleanUNet/`, `DVAE_SE/`,
`sgmse/` oraz w buforach SpeechBrain w `pretrained_models/`. MelReGAN oraz
każdy skrypt w `evaluation/` i `MelReGAN/` są własną pracą autora.
