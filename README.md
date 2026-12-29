# Zgadnij kraj ze zdjęcia – klasyfikacja zdjęć Street View

Projekt zaliczeniowy z Podstaw Sztucznej Inteligencji (UEP).
Cel: na podstawie pojedynczego zdjęcia ze Street View rozpoznać, w jakim kraju zostało zrobione.

## Dane
[GeoLocation – Geoguessr Images (50K)](https://www.kaggle.com/datasets/ubitquitin/geolocation-geoguessr-images-50k) – ok. 50 tys. zdjęć, jeden folder na kraj.
Używamy 25 krajów z największą liczbą zdjęć, podział 70/15/15 (stratyfikowany, seed 42) zapisany w `results/splits.csv`.

## Wyniki (zbiór testowy, 3693 zdjęcia, 25 krajów)
| Wariant | Accuracy | Top-5 | Macro-F1 |
|---|---|---|---|
| A: CNN od zera, bez augmentacji | 48,9% | 85,4% | 0,482 |
| B: CNN od zera, z augmentacją | 41,4% | 79,5% | 0,411 |
| C: ResNet50, zamrożony backbone | 42,5% | 79,1% | 0,412 |
| D: ResNet50, pełny fine-tuning | 58,2% | 85,7% | 0,575 |
| E: ResNet50, fine-tuning z augmentacją | 56,7% | 84,8% | 0,562 |
| F: CLIP zero-shot (bez uczenia) | 39,7% | 77,6% | 0,378 |
| **G: CLIP + regresja logistyczna** | **63,6%** | **92,6%** | **0,624** |

Losowe zgadywanie: 4%. Rekomendowany model: G. Sprawdzono też, że ResNet50 nie korzysta z interfejsu gry widocznego na zdjęciach (`results/kontrola.json`).

## Jak uruchomić
**Kaggle (zalecane – darmowe GPU):**
1. New Notebook → *File → Import Notebook* → wybierz plik z `notebooks/`.
2. *Add Input* → wyszukaj „geoguessr images 50k” i dodaj dataset.
3. Włącz GPU (*Settings → Accelerator → GPU*) i internet (*Settings → Internet on*).
4. Notebook 04 potrzebuje dodatkowo wyniku notebooka 03 (*Add Input → Your Work*).
5. Pierwsza komórka notebooka klonuje to repo, żeby był dostępny `src/data.py` (`REPO_URL` = https://github.com/lipa06/zgadnij-kraj).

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
| `notebooks/04_dodatkowe_eksperymenty.ipynb` | augmentacja, model 3 – CLIP, kontrola interfejsu gry, Grad-CAM |
| `results/` | podział danych i wyniki modeli |
| `raport/` | raport z projektu (PDF i PPTX) |

## Autor
Projekt realizowany samodzielnie.
