#!/usr/bin/env bash
# Lanza la matriz 5 arquitecturas × 2 variants × 5 folds.
# Por defecto corre en dry-run (sin gastar tokens); quitar --dry-run
# para la corrida real con API key configurada.

set -euo pipefail

cd "$(dirname "$0")/.."

# Parse args
DRY_RUN="--dry-run"
LIMIT=""
COST_CAP=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-dry-run)
            DRY_RUN=""
            shift
            ;;
        --limit)
            LIMIT="--limit $2"
            shift 2
            ;;
        --cost-cap)
            COST_CAP="--cost-cap $2"
            shift 2
            ;;
        *)
            echo "Unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

CMD=".venv/bin/python -m src.pipeline_runner --matrix $LIMIT $COST_CAP $DRY_RUN"

echo ">>> Ejecutando: $CMD"
$CMD

echo ""
echo ">>> Construyendo manifest..."
.venv/bin/python -m evaluation.build_manifest

echo ""
echo ">>> Listo. Resultados en results/; manifest en results/manifest.json"