"""Wspólne wczytywanie danych i podział na zbiory.

Jeden plik dla całego projektu, żeby wszystkie modele były trenowane
i testowane na DOKŁADNIE tym samym podziale danych.

Typowe użycie:
    from src.data import find_data_root, scan_images, select_countries, make_splits, save_splits
    root = find_data_root()
    df, images_root = scan_images(root)
    countries = select_countries(df, n_countries=25)
    splits = make_splits(df, countries)
    save_splits(splits, "results/splits.csv")

A w notebookach z modelami:
    from src.data import find_data_root, find_images_root, load_splits
    splits = load_splits("results/splits.csv", find_images_root(find_data_root()))
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Kolejność, w jakiej szukamy danych: zmienna środowiskowa, Kaggle, lokalny folder.
_CANDIDATE_ROOTS = [
    os.environ.get("GEO_DATA_DIR"),
    "/kaggle/input",
    "data/raw",
    "../data/raw",
]


def find_data_root() -> Path:
    """Zwraca pierwszy istniejący katalog z danymi."""
    for cand in _CANDIDATE_ROOTS:
        if cand and Path(cand).is_dir():
            return Path(cand).resolve()
    raise FileNotFoundError(
        "Nie znaleziono danych. Na Kaggle dodaj dataset jako Input; lokalnie rozpakuj go do "
        "data/raw albo ustaw zmienną środowiskową GEO_DATA_DIR."
    )


def _is_image(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTS


def find_images_root(root: str | Path) -> Path:
    """Znajduje katalog, w którym leżą foldery krajów.

    Struktura zbioru to <coś>/<Kraj>/<zdjęcie>.jpg, ale <coś> zależy od tego,
    gdzie zbiór został rozpakowany. Bierzemy najczęstszego "dziadka" plików graficznych.
    """
    parents: Counter[str] = Counter()
    for dirpath, _dirs, files in os.walk(root):
        n = sum(1 for f in files if _is_image(f))
        if n:
            parents[str(Path(dirpath).parent)] += n
    if not parents:
        raise FileNotFoundError(f"Brak plików graficznych w {root}")
    return Path(parents.most_common(1)[0][0])


def scan_images(root: str | Path) -> tuple[pd.DataFrame, Path]:
    """Zwraca (DataFrame[rel_path, country], images_root).

    rel_path jest względna względem images_root, np. "Poland/abc.jpg",
    więc CSV z podziałem działa tak samo lokalnie i na Kaggle.
    """
    images_root = find_images_root(root)
    rows = []
    for country_dir in sorted(p for p in images_root.iterdir() if p.is_dir()):
        for dirpath, _dirs, files in os.walk(country_dir):
            for f in files:
                if _is_image(f):
                    full = Path(dirpath) / f
                    rows.append((full.relative_to(images_root).as_posix(), country_dir.name))
    df = pd.DataFrame(rows, columns=["rel_path", "country"])
    return df, images_root


def country_counts(df: pd.DataFrame) -> pd.Series:
    return df["country"].value_counts()


def select_countries(df: pd.DataFrame, n_countries: int = 25, min_images: int | None = None) -> list[str]:
    """Wybiera kraje z największą liczbą zdjęć (opcjonalnie z progiem minimum)."""
    counts = country_counts(df)
    if min_images is not None:
        counts = counts[counts >= min_images]
    return counts.head(n_countries).index.tolist()


def make_splits(
    df: pd.DataFrame,
    countries: list[str],
    max_per_class: int | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Stratyfikowany podział train/val/test w obrębie wybranych krajów.

    max_per_class przycina najliczniejsze klasy (losowo), żeby zmniejszyć niezbalansowanie.
    Zwraca DataFrame[rel_path, country, label, split]; label to indeks kraju (alfabetycznie).
    """
    rng = np.random.default_rng(seed)
    countries = sorted(countries)
    label_of = {c: i for i, c in enumerate(countries)}
    parts = []
    for c in countries:
        sub = df[df["country"] == c].sort_values("rel_path")  # stała kolejność przed losowaniem
        idx = rng.permutation(len(sub))
        if max_per_class is not None:
            idx = idx[:max_per_class]
        sub = sub.iloc[idx].copy()
        n = len(sub)
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        split = np.array(["train"] * n, dtype=object)
        split[:n_test] = "test"
        split[n_test : n_test + n_val] = "val"
        sub["split"] = split
        sub["label"] = label_of[c]
        parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    return out[["rel_path", "country", "label", "split"]]


def save_splits(splits: pd.DataFrame, path: str | Path = "results/splits.csv") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)
    return path


def load_splits(path: str | Path, images_root: str | Path) -> pd.DataFrame:
    """Wczytuje podział i dokleja kolumnę 'path' z pełną ścieżką do zdjęcia."""
    df = pd.read_csv(path)
    images_root = Path(images_root)
    df["path"] = [str(images_root / p) for p in df["rel_path"]]
    return df


def class_names(splits: pd.DataFrame) -> list[str]:
    """Nazwy klas w kolejności etykiet (label 0, 1, 2, ...)."""
    return splits.drop_duplicates("label").sort_values("label")["country"].tolist()
