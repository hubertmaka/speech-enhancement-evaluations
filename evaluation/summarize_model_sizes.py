#!/usr/bin/env python3
# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Zestawienie rozmiarów i metadanych porównywanych modeli enhancement/wokoderów.

Dla każdego modelu liczy:
  - liczbę parametrów (łącznie oraz, gdy to GAN, dla samego generatora używanego przy inferencji),
  - rozmiar wag na dysku (MB) oraz teoretyczny rozmiar samych parametrów (MB w fp32),
  - metadane (rodzina architektury, źródło wag, dane treningowe, paper, licencja, częstotliwość).

Wynik:
  - figures/performance/model_sizes.csv
  - figures/performance/model_sizes.md
  - figures/performance/model_params.png
"""
from __future__ import annotations

import glob
import io
import os
import pickle
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures" / "performance"
HOME = Path.home()
MY_MODEL = "MelReGAN"   # nazwa modelu autorskiego (pogrubiana na wykresach porównawczych)

# Wspólna paleta kolorów modeli (Okabe-Ito) — spójna ze wszystkimi wykresami
# porównawczymi (m.in. plot_results_plots.py, summarize_performance.py).
MODEL_COLORS = {
    "MelReGAN":    "#D55E00",
    "SGMSE+":      "#0072B2",
    "CDiffuSE":    "#009E73",
    "CleanUNet":   "#CC79A7",
    "HiFi-GAN":    "#E69F00",
    "HiFiGAN":     "#E69F00",
    "Conv-TasNet": "#8C564B",
    "ConvTasNet":  "#8C564B",
    "MetricGAN+":  "#56B4E9",
    "RVAE":        "#117733",
}


def find_first(patterns: list[str], pick: str = "first") -> Path | None:
    if pick == "largest":
        hits: list[str] = []
        for pat in patterns:
            hits.extend(glob.glob(os.path.expanduser(pat), recursive=True))
        hits = [h for h in hits if os.path.isfile(h)]
        if not hits:
            return None
        return Path(max(hits, key=lambda h: os.path.getsize(h)))
    # pick == "first": zachowaj priorytet kolejno\u015bci wzorc\u00f3w
    for pat in patterns:
        hits = sorted(h for h in glob.glob(os.path.expanduser(pat), recursive=True)
                      if os.path.isfile(h))
        if hits:
            return Path(hits[0])
    return None


class _Dummy:
    """Atrapa podstawiana za klasy niedostępne przy odpicklowaniu."""
    def __init__(self, *a, **k):
        pass
    def __setstate__(self, state):
        pass


class _TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return _Dummy


_TOLERANT = types.ModuleType("tolerant_pickle")
_TOLERANT.Unpickler = _TolerantUnpickler
_TOLERANT.load = pickle.load
_TOLERANT.loads = pickle.loads
_TOLERANT.Pickler = pickle.Pickler
_TOLERANT.dump = pickle.dump
_TOLERANT.dumps = pickle.dumps


def tolerant_load(path: Path):
    """Ładuje checkpoint, ignorując nieznane klasy (zachowuje tensory)."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:
        return torch.load(str(path), map_location="cpu",
                          pickle_module=_TOLERANT, weights_only=False)


# (klucz, etykieta, lista wzorców ścieżek do wag, prefiks generatora lub None,
#  prefiksy do pominięcia przy liczeniu "inference")
MODELS = {
    "melregan": dict(
        label="MelReGAN",
        paths=[str(ROOT / "checkpoints/melregan/*.ckpt")],
        gen_prefixes=["generator", "g_", "mel", "net_g"],
        is_gan=True,
        disc_prefixes=["discriminator", "disc", "mpd", "msd"],
    ),
    "cdiffuse": dict(
        label="CDiffuSE",
        paths=[str(ROOT / "checkpoints/cdiffuse/weights-370200.pt"),
               str(ROOT / "checkpoints/cdiffuse/*.pt")],
        gen_prefixes=None,
        is_gan=False,
        disc_prefixes=None,
    ),
    "sgmse": dict(
        label="SGMSE+",
        paths=[str(ROOT / "checkpoints/sgmse/*.ckpt")],
        gen_prefixes=None,
        is_gan=False,
        disc_prefixes=None,
    ),
    "cleanunet": dict(
        label="CleanUNet",
        paths=[str(ROOT / "CleanUNet/exp/DNS-large-high/checkpoint/pretrained.pkl")],
        gen_prefixes=None,
        is_gan=False,
        disc_prefixes=None,
    ),
    "convtasnet": dict(
        label="Conv-TasNet",
        paths=[
            str(HOME / ".cache/torch/asteroid/models--JorisCos--ConvTasNet_Libri1Mix_enhsingle_16k/snapshots/**/*"),
            str(HOME / ".cache/torch/asteroid/models--JorisCos--ConvTasNet_Libri1Mix_enhsingle_16k/blobs/*"),
            str(HOME / ".cache/huggingface/hub/models--JorisCos--ConvTasNet_Libri1Mix_enhsingle_16k/**/*.bin"),
        ],
        pick="largest",
        gen_prefixes=None,
        is_gan=False,
        disc_prefixes=None,
    ),
    "metricgan": dict(
        label="MetricGAN+",
        paths=[str(ROOT / "pretrained_models/metricgan-plus-voicebank/enhance_model.ckpt")],
        gen_prefixes=None,
        is_gan=True,
        disc_prefixes=["discriminator", "disc"],
    ),
    "hifigan": dict(
        label="HiFi-GAN",
        paths=[str(ROOT / "pretrained_models/speechbrain-hifigan-16k/generator.ckpt")],
        gen_prefixes=None,
        is_gan=True,
        disc_prefixes=["mpd", "msd", "discriminator", "disc"],
    ),
    "rvae": dict(
        label="RVAE",
        paths=[str(ROOT / "DVAE_SE/trained_models/vb_rvae/RVAE_final_epoch277.pt")],
        gen_prefixes=None,
        is_gan=False,
        disc_prefixes=None,
    ),
}

# Metadane opisowe (do tekstu pracy)
META = {
    "melregan":   dict(rodzina="GAN (mel-spektrogram + neuronowy wokoder)", typ="Generatywny (GAN)",
                       dane="VoiceBank+DEMAND (16 kHz)", paper="praca własna",
                       licencja="własna", sr="16 kHz", uwagi="Model autorski; działa w dziedzinie mel + wokoder"),
    "cdiffuse":   dict(rodzina="Dyfuzyjny warunkowy (Conditional DiffuSE)", typ="Generatywny (dyfuzja)",
                       dane="VoiceBank+DEMAND (16 kHz)", paper="Lu i in., 2022 (ICASSP)",
                       licencja="Apache-2.0", sr="16 kHz", uwagi="6 kroków odwrotnej dyfuzji przy inferencji"),
    "sgmse":      dict(rodzina="Score-based (SDE, dyfuzja w dziedzinie STFT)", typ="Generatywny (dyfuzja)",
                       dane="VoiceBank+DEMAND (16 kHz)", paper="Welker/Richter i in., 2022",
                       licencja="MIT", sr="16 kHz", uwagi="Solver PC; sieć score = NCSN++ (duża)"),
    "cleanunet":  dict(rodzina="U-Net + Transformer (CleanUNet, DNS-large-high)", typ="Dyskryminacyjny (maskowanie czasowe)",
                       dane="DNS Challenge (16 kHz)", paper="Kong i in., 2022 (NVIDIA)",
                       licencja="MIT/NVIDIA src", sr="16 kHz", uwagi="Wariant 'large-high'; 5 warstw Transformera"),
    "convtasnet": dict(rodzina="Conv-TasNet (TCN w dziedzinie czasu)", typ="Dyskryminacyjny (maska)",
                       dane="Libri1Mix enh_single (16 kHz)", paper="Luo & Mesgarani, 2019",
                       licencja="MIT (Asteroid)", sr="16 kHz", uwagi="Wagi JorisCos/Asteroid"),
    "metricgan":  dict(rodzina="MetricGAN+ (BLSTM, maska widmowa)", typ="Generatywny (GAN, opt. metryk)",
                       dane="VoiceBank+DEMAND (16 kHz)", paper="Fu i in., 2021 (Interspeech)",
                       licencja="Apache-2.0 (SpeechBrain)", sr="16 kHz", uwagi="Generator BLSTM; optymalizacja PESQ"),
    "hifigan":    dict(rodzina="HiFi-GAN (wokoder GAN)", typ="Wokoder neuronowy (GAN)",
                       dane="LibriTTS (16 kHz)", paper="Kong i in., 2020 (NeurIPS)",
                       licencja="Apache-2.0 (SpeechBrain)", sr="16 kHz", uwagi="Sam generator; mel→fala"),
    "rvae":       dict(rodzina="DVAE (Recurrent VAE + NMF + VEM)", typ="Generatywny (DVAE, noise-agnostic)",
                       dane="VoiceBank (clean only, 16 kHz)", paper="Bie i in., 2022 (TASLP)",
                       licencja="MIT", sr="16 kHz", uwagi="Inferencja iteracyjna (VEM, niter=30); NMF rank K=8"),
}

SOURCE = {
    "melregan": "checkpoints/melregan/*.ckpt (lokalny)",
    "cdiffuse": "checkpoints/cdiffuse/weights-370200.pt (lokalny)",
    "sgmse": "checkpoints/sgmse/*.ckpt (lokalny)",
    "cleanunet": "CleanUNet DNS-large-high pretrained.pkl",
    "convtasnet": "torch.hub: JorisCos/ConvTasNet_Libri1Mix_enhsingle_16k",
    "metricgan": "HF: speechbrain/metricgan-plus-voicebank",
    "hifigan": "HF: speechbrain/tts-hifigan-libritts-16kHz",
    "rvae": "DVAE_SE/trained_models/vb_rvae/RVAE_final_epoch277.pt",
}


def extract_state_dict(obj):
    """Wyciąga właściwy state_dict (mapę nazwa->tensor) z różnych formatów checkpointów."""
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "generator", "ema", "weights"):
            if key in obj and isinstance(obj[key], dict):
                inner = obj[key]
                # czasem zagnieżdżone jeszcze raz
                if all(isinstance(v, torch.Tensor) for v in inner.values()):
                    return inner
                return extract_state_dict(inner)
        # może to już jest płaski state_dict
        tensor_items = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        if tensor_items:
            return tensor_items
    return {}


def count_params(sd: dict) -> int:
    return int(sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor)))


def count_gen_params(sd: dict, prefixes: list[str] | None) -> int | None:
    if not prefixes:
        return None
    sel = {k: v for k, v in sd.items()
           if isinstance(v, torch.Tensor) and any(k.lower().startswith(p) or f".{p}" in k.lower() for p in prefixes)}
    return count_params(sel) if sel else None


def count_by_prefixes(sd: dict, prefixes: list[str] | None) -> int:
    if not prefixes:
        return 0
    sel = {k: v for k, v in sd.items()
           if isinstance(v, torch.Tensor) and any(k.lower().startswith(p) or f".{p}" in k.lower() for p in prefixes)}
    return count_params(sel)


def top_level_keys(obj):
    if isinstance(obj, dict):
        return list(obj.keys())[:12]
    return [type(obj).__name__]


def fmt_m(n: int | None) -> str:
    if n is None:
        return "—"
    return f"{n/1e6:.2f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, cfg in MODELS.items():
        path = find_first(cfg["paths"], cfg.get("pick", "first"))
        if path is None:
            print(f"[BRAK PLIKU] {key}: {cfg['paths']}")
            rows.append(dict(model=cfg["label"], params=None, gen_params=None,
                             infer_params=None, train_params=None,
                             is_gan=cfg.get("is_gan", False),
                             disk_mb=None, param_mb=None, n_tensors=0, path="—",
                             keys=""))
            continue
        disk_mb = path.stat().st_size / 1e6
        try:
            obj = tolerant_load(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[BŁĄD ŁADOWANIA] {key}: {exc}")
            rows.append(dict(model=cfg["label"], params=None, gen_params=None,
                             infer_params=None, train_params=None,
                             is_gan=cfg.get("is_gan", False),
                             disk_mb=disk_mb, param_mb=None, n_tensors=0,
                             path=str(path), keys=""))
            continue
        keys = top_level_keys(obj)
        sd = extract_state_dict(obj)
        total = count_params(sd)
        gen = count_gen_params(sd, cfg.get("gen_prefixes"))
        # Podział na część treningową (dyskryminator itp.) i inferencyjną (reszta).
        train_only = count_by_prefixes(sd, cfg.get("disc_prefixes"))
        infer = total - train_only
        # teoretyczny rozmiar parametrów (fp32 = 4 B)
        param_mb = sum(v.numel() * v.element_size() for v in sd.values()
                       if isinstance(v, torch.Tensor)) / 1e6
        rows.append(dict(model=cfg["label"], params=total, gen_params=gen,
                         infer_params=infer, train_params=train_only,
                         is_gan=cfg.get("is_gan", False),
                         disk_mb=disk_mb, param_mb=param_mb, n_tensors=len(sd),
                         path=str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path),
                         keys=", ".join(map(str, keys))))
        extra = f" | train-only={train_only/1e6:5.2f} M" if train_only else ""
        print(f"{cfg['label']:>14}: {total/1e6:7.2f} M params | "
              f"infer={infer/1e6:6.2f} M{extra} | disk={disk_mb:7.1f} MB | tensors={len(sd)}")

    # CSV
    import csv
    csv_path = OUT_DIR / "model_sizes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_total", "params_total_M", "params_generator_M",
                    "params_inferencja_M", "params_tylko_trening_M", "is_gan",
                    "disk_size_MB", "param_size_fp32_MB", "n_tensors",
                    "rodzina", "typ", "dane_treningowe", "sample_rate", "paper",
                    "licencja", "zrodlo_wag", "uwagi", "sciezka", "klucze_checkpointu"])
        for r in rows:
            mk = next(k for k, c in MODELS.items() if c["label"] == r["model"])
            m = META[mk]
            w.writerow([r["model"], r["params"], fmt_m(r["params"]), fmt_m(r["gen_params"]),
                        fmt_m(r["infer_params"]), fmt_m(r["train_params"]),
                        "tak" if r["is_gan"] else "nie",
                        f"{r['disk_mb']:.1f}" if r["disk_mb"] else "",
                        f"{r['param_mb']:.1f}" if r["param_mb"] else "",
                        r["n_tensors"], m["rodzina"], m["typ"], m["dane"], m["sr"],
                        m["paper"], m["licencja"], SOURCE[mk], m["uwagi"],
                        r["path"], r["keys"]])

    # Markdown
    md = ["# Rozmiary i metadane porównywanych modeli\n"]
    md.append("Liczbę parametrów policzono bezpośrednio z lokalnych plików wag (state_dict). "
              "Rozmiar na dysku to faktyczny plik checkpointu (dla modeli trenowanych lokalnie "
              "zawiera też stany optymalizatora/EMA, dlatego bywa większy niż sam zbiór parametrów).\n")
    md.append("## Tabela zbiorcza\n")
    md.append("| Model | Parametry (inferencja) [M] | Parametry razem z treningiem [M] | Wagi fp32 [MB] | Plik na dysku [MB] | Typ |")
    md.append("|---|---:|---:|---:|---:|---|")
    for r in sorted(rows, key=lambda x: (x["infer_params"] is None, x["infer_params"] or 0)):
        mk = next(k for k, c in MODELS.items() if c["label"] == r["model"])
        m = META[mk]
        if r["params"] is None:
            md.append(f"| {r['model']} | — | — | — | — | {m['typ']} |")
            continue
        total_txt = fmt_m(r["params"]) if r["train_params"] else "—"
        md.append(f"| {r['model']} | {fmt_m(r['infer_params'])} | {total_txt} | "
                  f"{r['param_mb']:.1f} | {r['disk_mb']:.1f} | {m['typ']} |")

    md.append("\n## Metadane szczegółowe\n")
    md.append("| Model | Rodzina architektury | Dane treningowe | Publikacja | Licencja | Źródło wag |")
    md.append("|---|---|---|---|---|---|")
    for key, cfg in MODELS.items():
        m = META[key]
        md.append(f"| {cfg['label']} | {m['rodzina']} | {m['dane']} | {m['paper']} "
                  f"| {m['licencja']} | {SOURCE[key]} |")

    md.append("\n## Uwagi metodologiczne\n")
    md.append("- Parametry policzono jako sumę elementów tensorów w `state_dict` checkpointu.")
    md.append("- Kolumna **Parametry (inferencja)** to liczba parametrów faktycznie wykorzystywanych przy "
              "odszumianiu (sieć główna / generator). Kolumna **z treningiem** podawana jest tylko tam, "
              "gdzie checkpoint zawiera dodatkowo dyskryminator używany wyłącznie podczas uczenia (MelReGAN).")
    md.append("- W checkpointach inferencyjnych MetricGAN+ i HiFi-GAN (SpeechBrain) zapisany jest **tylko "
              "generator** — dyskryminator nie jest dystrybuowany.")
    md.append("- MelReGAN przy inferencji generuje mel-spektrogram, który zamieniany jest na falę "
              "zewnętrznym, pretrenowanym wokoderem HiFi-GAN (liczony osobno jako odrębny model).")
    md.append("- Rozmiar pliku na dysku modeli lokalnych (MelReGAN, SGMSE+) obejmuje stany optymalizatora "
              "i bufory treningowe, stąd wyraźnie przewyższa rozmiar samych wag.")
    md.append("- Wszystkie modele pracują z częstotliwością próbkowania 16 kHz.\n")
    (OUT_DIR / "model_sizes.md").write_text("\n".join(md), encoding="utf-8")

    # Wykres
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plotted = [r for r in rows if r["params"]]
    # Na wykresie pokazujemy tylko część używaną po treningu (inferencja).
    plotted.sort(key=lambda x: x["infer_params"])
    labels = [r["model"] for r in plotted]
    infer_m = [r["infer_params"] / 1e6 for r in plotted]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, 5))
    colors = [MODEL_COLORS.get(l, "#888888") for l in labels]
    bars = ax.bar(x, infer_m, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Liczba parametrów [mln]")
    ax.set_title("Rozmiar modeli — liczba parametrów (część używana przy inferencji)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    # Pogrubienie nazwy modelu autorskiego
    for lab in ax.get_xticklabels():
        if lab.get_text() == MY_MODEL:
            lab.set_fontweight("bold")

    for xi, v in zip(x, infer_m):
        ax.text(xi, v, f"{v:.1f}M", ha="center", va="bottom", fontsize=8)

    ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "model_params.png", dpi=150)
    plt.close(fig)

    print(f"\nZapisano:\n  {csv_path}\n  {OUT_DIR / 'model_sizes.md'}\n  {OUT_DIR / 'model_params.png'}")


if __name__ == "__main__":
    main()
