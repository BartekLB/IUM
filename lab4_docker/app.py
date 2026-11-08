"""Minimal application used in laboratory 4."""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    """Wypisz wiadomość i zapisz ją w katalogu montowanym jako wolumen."""
    greeting = os.getenv("GREETING", "Witaj z aplikacji uruchomionej w Dockerze")
    output_path = Path("/data/wynik.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(greeting + "\n", encoding="utf-8")
    print(greeting, flush=True)


if __name__ == "__main__":
    main()
