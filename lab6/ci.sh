#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
    wheels)
        python -m pip download --only-binary=:all: --dest .ci-wheels -r lab5/requirements.txt
        ;;
    install)
        python -m pip install --no-index --find-links .ci-wheels -r lab5/requirements.txt
        python -m pip check
        ;;
    test)
        python -m pytest -q tests/test_data_prep.py
        ;;
    secret)
        if [[ -z "${API_KEY:-}" ]]; then
            echo 'API_KEY is missing.' >&2
            exit 1
        fi
        echo 'API_KEY is configured.'
        ;;
    train)
        set -a
        source lab5/.env.train
        set +a
        export MODEL_PATH=models/model.pkl
        export WAIT_FOR_VISUALIZE=0
        python lab5/train_service.py
        test -s "$MODEL_PATH"
        ;;
    *)
        echo "Usage: $0 {wheels|install|test|secret|train}" >&2
        exit 2
        ;;
esac
