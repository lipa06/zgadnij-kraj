# Zgadnij kraj ze zdjęcia – klasyfikacja zdjęć Street View

Projekt zaliczeniowy z Podstaw Sztucznej Inteligencji (UEP).
Cel: na podstawie pojedynczego zdjęcia ze Street View rozpoznać, w jakim kraju zostało zrobione.

## Dane
[GeoLocation – Geoguessr Images (50K)](https://www.kaggle.com/datasets/ubitquitin/geolocation-geoguessr-images-50k) – ok. 50 tys. zdjęć, jeden folder na kraj.
Używamy 25 krajów z największą liczbą zdjęć, podział 70/15/15 (stratyfikowany, seed 42) zapisany w `results/splits.csv`.

## Jak uruchomić
**Kaggle (zalecane – darmowe GPU):**
1. New Notebook → *File → Import Notebook* → wybierz plik z `notebooks/`.
2. *Add Input* → wyszukaj „geoguessr images 50k” i dodaj dataset.
3. Włącz GPU (*Settings → Accelerator → GPU*) i internet (*Settings → Internet on*).
4. Pierwsza komórka notebooka klonuje to repo, żeby był dostępny `src/data.py` (`REPO_URL` = https://github.com/lipa06/zgadnij-kraj).

**Lokalnie:**
```
pip install -r requirements.txt
kaggle datasets download -d ubitquitin/geolocation-geoguessr-images-50k -p data/raw --unzip
jupyter notebook
```

## Struktura
| Plik | Zawartość |
|---|---|
| `src/data.py` | skanowanie zbioru, wybór krajów, jeden podział train/val/test dla wszystkich modeli |
| `notebooks/01_eda.ipynb` | eksploracyjna analiza danych + utworzenie `results/splits.csv` |
| `notebooks/02_cnn_od_zera.ipynb` | model 1 – CNN od zera |
| `notebooks/03_resnet_finetune.ipynb` | model 2 – transfer learning |
| `notebooks/04_clip_zero_shot.ipynb` | model 3 – CLIP (opcjonalnie) |
| `results/` | podział danych i wyniki modeli |

## Autor
Projekt realizowany samodzielnie.
