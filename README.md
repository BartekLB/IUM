# IUM - laboratorium 3

[![CI](https://github.com/BartekLB/IUM/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/BartekLB/IUM/actions/workflows/ci.yml)

Projekt przekształca pipeline klasyfikacji Iris w niezależne moduły gotowe do
automatycznego uruchamiania i testowania.

## Ciągła integracja Lab 6

Workflow `.github/workflows/ci.yml` uruchamia się po pushu do `main` i przy pull
requestach. Push do `main` buduje obraz z Dockerfile Lab 5, publikuje go w GitHub
Container Registry i testuje konkretną wersję obrazu oznaczoną identyfikatorem
commita. Pull request używa obrazu oznaczonego `main` i sprawdza kod oraz zależności
z pull requesta. Pierwszy push do `main` tworzy ten obraz. Pakiet GHCR musi dawać
temu repozytorium dostęp przez GitHub Actions.

Na `main` dodaj sekret repozytorium `API_KEY`. Do ćwiczenia wystarczy fikcyjna,
niepusta wartość. Workflow sprawdza tylko jej obecność. Po przejściu testów model
jest dostępny do pobrania jako artefakt `iris-model` (plik `models/model.pkl`,
serializacja joblib). Zakładka Actions pokazuje krok, na którym zatrzymał się
nieudany przebieg.

## Struktura

- `data_prep.py` - wczytanie i deterministyczny podział danych;
- `train.py` - budowa, trening i zapis pipeline'u do `models/`;
- `evaluate.py` - wczytanie gotowego modelu i zapis metryk;
- `.env` - lokalna konfiguracja uruchomienia;
- `.env.example` - lista wymaganych kluczy konfiguracyjnych;
- `tests/test_data_prep.py` - testy jednostkowe przygotowania danych.

## Wymagania

- Python 3.11;
- zależności z `requirements.txt`;
- lokalny plik `.env` utworzony na podstawie `.env.example`.

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python data_prep.py
python train.py
python evaluate.py
python -m pytest -q
```

## Konfiguracja

Wszystkie ścieżki, parametry podziału i hiperparametry klasyfikatora pochodzą z
`.env`. Plik ten jest pomijany przez Git, a repozytorium zawiera wyłącznie pusty
szablon `.env.example`.
