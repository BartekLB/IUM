"""Verify the trainer over Compose DNS, then serve the results directory."""

import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen


def check_train(url: str) -> None:
    deadline = monotonic() + 25
    print(f"Sprawdzanie usługi train pod adresem {url}")
    while True:
        try:
            with urlopen(url, timeout=2) as response:
                status = json.load(response)
                if status != {"service": "train", "status": "available"}:
                    raise ValueError(f"Nieoczekiwana odpowiedź usługi train: {status}")
                print(f"HTTP {response.status} z {url}: {status}")
                return
        except URLError as error:
            if monotonic() >= deadline:
                raise RuntimeError(f"Usługa train jest niedostępna pod adresem {url}") from error
            sleep(0.5)


def main() -> None:
    check_train(os.environ["TRAIN_STATUS_URL"])
    directory = os.environ["RESULTS_DIR"]
    port = int(os.environ["HTTP_PORT"])
    handler = partial(SimpleHTTPRequestHandler, directory=directory)
    with ThreadingHTTPServer(("0.0.0.0", port), handler) as server:
        print(f"Serwowanie wyników z {directory} na porcie {port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
