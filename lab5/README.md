# Laboratorium 5 — Konteneryzacja projektu ML

Polecenia w katalogu głównym repozytorium, w WSL z Dockerem i wtyczką Compose:

```sh
docker build -t ium-ml:lab5 .
WAIT_FOR_VISUALIZE=0 docker compose up --no-build --exit-code-from train train
docker compose up --no-build
```

W trybie wielousługowym `visualize` odpytuje `http://train:5000/status` po nazwie
DNS usługi. `train` czeka na to żądanie przez maksymalnie 30 s, aby było możliwe
nawet przy bardzo krótkim treningu Iris. Następnie wykonuje `data_prep.py`,
`train.py` i `evaluate.py` i kończy pracę. `visualize` nadal działa i udostępnia
wyniki pod adresem <http://127.0.0.1:8080/wyniki_lab5.txt> po zapisie raportu.

Stan kontenerów i limit zasobów można sprawdzić w drugim terminalu:

```sh
docker compose ps -a
docker stats --no-stream $(docker compose ps -q train)
docker compose logs --no-color train visualize
ls -lh models/iris_pipeline_lab5.joblib results/wyniki_lab5.txt
docker compose down
```

Próbkę `docker stats` należy pobrać w trakcie działania `train`. Dane są
montowane tylko do odczytu. Modele i wyniki pozostają na hoście po `down`.

`lab5/requirements.txt` zawiera zależności pipeline'u scikit-learn zgodne
z Pythonem 3.11. Główny `requirements.txt` obsługuje także wcześniejszy
eksperyment z PyTorch.
