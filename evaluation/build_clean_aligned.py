# Author: Hubert Mąka
# Copyright (c) 2026 Hubert Mąka
# SPDX-License-Identifier: MIT
"""Buduje katalog ``test/clean_aligned`` przez utworzenie symlinków/kopii
plików z ``test/clean`` tak, aby nazwy odpowiadały plikom w ``test/noisy``.

Nazwy w ``test/clean`` mają postać ``pXXX/<id>.wav`` (jeden plik na utterance),
a w ``test/noisy`` ``pXXX/<id>_<snr>dB.wav`` (jeden plik per SNR). Dla każdego
pliku w noisy znajdujemy odpowiadający plik clean (po prefiksie ``<id>``)
i tworzymy w ``clean_aligned`` symlink o tej samej nazwie co noisy.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

UTT_RE = re.compile(r"^(\d+)(?:_-?\d+(?:\.\d+)?dB)?$", re.IGNORECASE)


def _utt_id(stem: str) -> str | None:
    m = UTT_RE.match(stem)
    return m.group(1) if m else None


def build(clean_dir: Path, noisy_dir: Path, out_dir: Path, copy: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_files = {
        (p.parent.name, p.stem): p for p in clean_dir.rglob("*.wav")
    }
    n_ok = 0
    n_miss = 0
    miss_examples: list[str] = []
    for noisy_path in sorted(noisy_dir.rglob("*.wav")):
        speaker = noisy_path.parent.name
        uid = _utt_id(noisy_path.stem)
        if uid is None:
            n_miss += 1
            continue
        clean_p = clean_files.get((speaker, uid))
        if clean_p is None:
            n_miss += 1
            if len(miss_examples) < 5:
                miss_examples.append(str(noisy_path.relative_to(noisy_dir)))
            continue
        target_dir = out_dir / speaker
        target_dir.mkdir(parents=True, exist_ok=True)
        link_path = target_dir / noisy_path.name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        if copy:
            import shutil
            shutil.copy2(clean_p, link_path)
        else:
            link_path.symlink_to(clean_p.resolve())
        n_ok += 1
    print(f"Utworzono {n_ok} pozycji w {out_dir} (brakuj\u0105ce: {n_miss})")
    if miss_examples:
        print("Przyk\u0142ady brakuj\u0105cych:", miss_examples)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--noisy", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--copy", action="store_true", help="Kopiuj zamiast symlinka")
    args = p.parse_args()
    build(args.clean.resolve(), args.noisy.resolve(), args.out.resolve(), args.copy)


if __name__ == "__main__":
    main()
