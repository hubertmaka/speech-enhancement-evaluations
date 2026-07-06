# Rozmiary i metadane porównywanych modeli

Liczbę parametrów policzono bezpośrednio z lokalnych plików wag (state_dict). Rozmiar na dysku to faktyczny plik checkpointu (dla modeli trenowanych lokalnie zawiera też stany optymalizatora/EMA, dlatego bywa większy niż sam zbiór parametrów).

## Tabela zbiorcza

| Model | Parametry (inferencja) [M] | Parametry razem z treningiem [M] | Wagi fp32 [MB] | Plik na dysku [MB] | Typ |
|---|---:|---:|---:|---:|---|
| RVAE | 1.03 | — | 4.1 | 4.1 | Generatywny (DVAE, noise-agnostic) |
| MetricGAN+ | 1.90 | — | 7.6 | 7.6 | Generatywny (GAN, opt. metryk) |
| CDiffuSE | 4.28 | — | 17.1 | 51.7 | Generatywny (dyfuzja) |
| Conv-TasNet | 5.00 | — | 20.0 | 20.1 | Dyskryminacyjny (maska) |
| MelReGAN | 11.25 | 12.47 | 49.9 | 149.4 | Generatywny (GAN) |
| HiFi-GAN | 13.94 | — | 55.7 | 55.8 | Wokoder neuronowy (GAN) |
| CleanUNet | 46.07 | — | 184.3 | 184.3 | Dyskryminacyjny (maskowanie czasowe) |
| SGMSE+ | 65.59 | — | 262.4 | 1312.8 | Generatywny (dyfuzja) |

## Metadane szczegółowe

| Model | Rodzina architektury | Dane treningowe | Publikacja | Licencja | Źródło wag |
|---|---|---|---|---|---|
| MelReGAN | GAN (mel-spektrogram + neuronowy wokoder) | VoiceBank+DEMAND (16 kHz) | praca własna | własna | checkpoints/melregan/*.ckpt (lokalny) |
| CDiffuSE | Dyfuzyjny warunkowy (Conditional DiffuSE) | VoiceBank+DEMAND (16 kHz) | Lu i in., 2022 (ICASSP) | Apache-2.0 | checkpoints/cdiffuse/weights-370200.pt (lokalny) |
| SGMSE+ | Score-based (SDE, dyfuzja w dziedzinie STFT) | VoiceBank+DEMAND (16 kHz) | Welker/Richter i in., 2022 | MIT | checkpoints/sgmse/*.ckpt (lokalny) |
| CleanUNet | U-Net + Transformer (CleanUNet, DNS-large-high) | DNS Challenge (16 kHz) | Kong i in., 2022 (NVIDIA) | MIT/NVIDIA src | CleanUNet DNS-large-high pretrained.pkl |
| Conv-TasNet | Conv-TasNet (TCN w dziedzinie czasu) | Libri1Mix enh_single (16 kHz) | Luo & Mesgarani, 2019 | MIT (Asteroid) | torch.hub: JorisCos/ConvTasNet_Libri1Mix_enhsingle_16k |
| MetricGAN+ | MetricGAN+ (BLSTM, maska widmowa) | VoiceBank+DEMAND (16 kHz) | Fu i in., 2021 (Interspeech) | Apache-2.0 (SpeechBrain) | HF: speechbrain/metricgan-plus-voicebank |
| HiFi-GAN | HiFi-GAN (wokoder GAN) | LibriTTS (16 kHz) | Kong i in., 2020 (NeurIPS) | Apache-2.0 (SpeechBrain) | HF: speechbrain/tts-hifigan-libritts-16kHz |
| RVAE | DVAE (Recurrent VAE + NMF + VEM) | VoiceBank (clean only, 16 kHz) | Bie i in., 2022 (TASLP) | MIT | DVAE_SE/trained_models/vb_rvae/RVAE_final_epoch277.pt |

## Uwagi metodologiczne

- Parametry policzono jako sumę elementów tensorów w `state_dict` checkpointu.
- Kolumna **Parametry (inferencja)** to liczba parametrów faktycznie wykorzystywanych przy odszumianiu (sieć główna / generator). Kolumna **z treningiem** podawana jest tylko tam, gdzie checkpoint zawiera dodatkowo dyskryminator używany wyłącznie podczas uczenia (MelReGAN).
- W checkpointach inferencyjnych MetricGAN+ i HiFi-GAN (SpeechBrain) zapisany jest **tylko generator** — dyskryminator nie jest dystrybuowany.
- MelReGAN przy inferencji generuje mel-spektrogram, który zamieniany jest na falę zewnętrznym, pretrenowanym wokoderem HiFi-GAN (liczony osobno jako odrębny model).
- Rozmiar pliku na dysku modeli lokalnych (MelReGAN, SGMSE+) obejmuje stany optymalizatora i bufory treningowe, stąd wyraźnie przewyższa rozmiar samych wag.
- Wszystkie modele pracują z częstotliwością próbkowania 16 kHz.
