#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
WORK_DIR="${1:-work}"
M="${M:-64}"
BATCH="${BATCH:-1}"
OUT="${2:-results/brlp_m${M}}"
PAIRS="${PAIRS:-pairs.csv}"
# Keep all data, weights, evaluation outputs and subject metadata local.
python run_brlp.py --work "$WORK_DIR" --pairs "$PAIRS" --output "$OUT/predictions" --m "$M" --batch "$BATCH" "${@:3}"
if [[ "${SYNTHSEG_BACKEND:-freesurfer}" == "standalone" ]]; then
    bash segment_standalone.sh "$OUT/predictions"
else
    python segment_predictions.py --predictions "$OUT/predictions"
fi
grid_args=()
if [ "${SAVE_GRIDS:-0}" = "1" ]; then grid_args+=(--save-grids); fi
python evaluate.py --work "$WORK_DIR" --pairs "$PAIRS" --method brlp --predictions "$OUT/predictions" --output "$OUT/evaluation" "${grid_args[@]}"
python evaluate.py --work "$WORK_DIR" --pairs "$PAIRS" --method persistence --output "$OUT/persistence"
python report.py --evaluation "$OUT/evaluation" --persistence "$OUT/persistence" --run-config "$OUT/predictions/run_config.json" --output "$OUT/report.md"
cp "$PAIRS" "$OUT/pairs_used.csv"
cp .venv/requirements-resolved.txt "$OUT/software_versions.txt"
python - "$OUT" <<'PY'
import sys, shutil
from pathlib import Path
p=Path(sys.argv[1]);shutil.make_archive(str(p),'zip',root_dir=p)
print('Results archive:',str(p)+'.zip')
PY
