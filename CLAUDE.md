# Projekt zaliczeniowy – Podstawy Sztucznej Inteligencji (UEP)

## Organizacja
- Grupy max. 2-osobowe – **ten projekt realizowany samodzielnie (1 osoba).**
- Temat nie musi być uzgadniany (można skonsultować z prowadzącym).
- Zbiór danych dowolny (można własny, np. związany z pracą licencjacką). Sugerowane źródła: Google Dataset Search, Hugging Face Datasets, Kaggle, „Dodatkowe zbiory danych” (Moodle).
- **Termin oddania:** niedziela, 31 stycznia 2027, 23:59 (Moodle – „Finalny raport projektu”).
- Szablon raportu: `Raport_z_projektu (1).pptx` (pobrany z Moodle, kopia w Downloads).

## Wymagane elementy (bez nich – brak oceny)
1. **Prezentacja w PDF** przesłana na Moodle (na bazie szablonu PPTX).
2. **Kod** jako załącznik: repo GitHub, ZIP ze skryptami / notebookami Jupyter, link do Colab itp.
   - Colab wymaga nadania uprawnień → lepiej wyeksportować notebook (.ipynb) do otwarcia offline.

## Zakres raportu / prezentacji
- Tytuł projektu
- Skład grupy i faktyczny podział zadań
- Opis przeprowadzonych prac i rezultatów, obowiązkowo:
  - szczegółowy opis problemu,
  - szczegółowy opis zbioru danych do treningu i testowania (EDA),
  - opis miar oceny jakości rozwiązania,
  - opis zastosowanych metod i przeprowadzonych eksperymentów,
  - syntetyczne przedstawienie wyników, porównanie metod, rekomendacja najlepszej.

## Struktura szablonu PPTX (9 slajdów)
1. **Tytuł** – „Raport z realizacji projektu”, Przedmiot: podstawy sztucznej inteligencji.
2. **Autorzy projektu** – imiona i nazwiska (max 2).
3. **Opis problemu** – cel projektu? co ma być wynikiem? co wynik wnosi, jakie ma znaczenie?
4. **EDA (Exploratory Data Analysis)** – oceniane jest nie tylko wykonanie, ale **komentarz**: co widać w zbiorze, na co trzeba uważać. Można dołączyć notebook. Przykład: medium.com/data-science „A Data Scientist's Essential Guide to Exploratory Data Analysis”.
5. **Ocena wyników** – opis użytych miar; definicje z bibliografii **z linkami do źródeł**.
6. **Opis zastosowanych metod** – jakie metody, jakie mają założenia. **Minimum 2 modele (architektury)**; liczy się jakość, nie ilość.
7. **Eksperymenty** – jakie eksperymenty przeprowadzono (liczba zależna od liczby metod).
8. **Analiza uzyskanych wyników** – syntetyczne porównanie metod + rekomendacja najlepszej.
9. **Rekomendacja** – podsumowanie: co się udało, co nie, kierunek dalszych prac.

## Temat (WYBRANY)
**Rozpoznawanie kraju na podstawie zdjęcia ze Street View** – klasyfikacja obrazów (klasy = kraje).

### Dane
- Kaggle: „GeoLocation – Geoguessr Images (50K)” (slug: `ubitquitin/geolocation-geoguessr-images-50k`) – ~50 tys. zdjęć Street View, 7.18 GB, układ `compressed_dataset/<Kraj>/*.jpg`, 124 foldery krajów (od 1 do ~12k zdjęć; USA ≈ 1/5 zbioru) – silnie niezbalansowany. Sprawdzone na stronie zbioru 2026-12-01.
- Zawężamy do **top N krajów** pod względem liczby zdjęć (domyślnie N = 25), opcjonalnie limit zdjęć na klasę.
- Podział stratyfikowany train/val/test = 70/15/15, `SEED = 42`, zapisany raz do `results/splits.csv` – **wszystkie modele używają tego samego podziału** (kod: `src/data.py`).
- Danych NIE trzymamy w repo (`data/` w .gitignore). Trening na Kaggle Notebooks (GPU, 30 h/tydz.).

### Modele (min. 2 architektury)
1. CNN od zera (baseline).
2. Transfer learning: ResNet50 / EfficientNet (fine-tuning).
3. (opcjonalnie) CLIP zero-shot / linear probe.

### Miary
accuracy, top-5 accuracy, macro-F1 (niezbalansowane klasy), macierz pomyłek. Definicje z linkami do źródeł w raporcie.

### Eksperymenty
od zera vs fine-tuning vs CLIP; z/bez augmentacji; zamrożony backbone vs pełny fine-tuning; kraje vs kontynenty (opcjonalnie).

### Struktura repo
- `src/data.py` – skanowanie zbioru, wybór krajów, podział, zapis/odczyt splitów (nie zmieniać po wygenerowaniu splits.csv).
- `notebooks/01_eda.ipynb` – EDA + wygenerowanie `results/splits.csv`.
- `notebooks/02_cnn_od_zera.ipynb`, `03_resnet_finetune.ipynb`, `04_dodatkowe_eksperymenty.ipynb` – modele.
- `results/` – splity i wyniki modeli (CSV/JSON), żeby łatwo porównać.

### Ustalenia robocze
- Projekt realizowany **samodzielnie** – bez podziału zadań.
- **Temat zatwierdzony przez prowadzącą (2026-12-01).**
- Wspólny kod treningu/ewaluacji: `src/train.py` (dataset, transformacje, pętla treningu, metryki, zapis wyników do `results/<nazwa>.json`). Wszystkie modele używają tych samych funkcji → porównywalne wyniki.
- Augmentacja: **bez odbicia lustrzanego w poziomie** – zamienia stronę ruchu (lewo-/prawostronny), czyli fałszuje cechę kraju.
