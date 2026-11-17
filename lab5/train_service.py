"""Run the Lab 3 pipeline with an internal HTTP discovery endpoint."""

import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread


def main() -> None:
    discovered = Event()

    class StatusHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/status":
                self.send_error(404)
                return

            response = b'{"service":"train","status":"available"}\n'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)
            discovered.set()

    with ThreadingHTTPServer(("0.0.0.0", 5000), StatusHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            print("Status usługi train dostępny na porcie 5000")
            # The discovery window keeps the one-shot trainer reachable for Compose.
            if os.environ.get("WAIT_FOR_VISUALIZE") == "1" and not discovered.wait(30):
                raise TimeoutError("Usługa visualize nie odpytała endpointu /status")

            stages = (
                ("1/3 Wczytanie danych", "data_prep.py"),
                ("2/3 Trening modelu", "train.py"),
                ("3/3 Ewaluacja modelu", "evaluate.py"),
            )
            for label, script in stages:
                print(label)
                subprocess.run([sys.executable, script], check=True)
            print("Pipeline zakończony poprawnie")
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
