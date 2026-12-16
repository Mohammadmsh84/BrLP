#!/usr/bin/env bash
# Standalone CPU SynthSeg 2.0, as used in the pilot. Resume completed cases.
set -euo pipefail
shopt -s nullglob
PREDICTIONS="${1:?Usage: segment_standalone.sh PREDICTIONS_DIR}"
SYNTHSEG_HOME="${SYNTHSEG_HOME:-$HOME/SynthSeg}"
SYNTHSEG_PYTHON="${SYNTHSEG_PYTHON:-$SYNTHSEG_HOME/.venv/bin/python}"
THREADS="${THREADS:-1}"
test -x "$SYNTHSEG_PYTHON"
test -f "$SYNTHSEG_HOME/scripts/commands/SynthSeg_predict.py"
test -s "$SYNTHSEG_HOME/models/synthseg_2.0.h5"
test -s "$SYNTHSEG_HOME/models/synthseg_qc_2.0.h5"
files=("$PREDICTIONS"/*/prediction.nii.gz)
if (( ${#files[@]} == 0 )); then
  echo 'No BrLP predictions found.' >&2
  exit 1
fi
for src in "${files[@]}"; do
  folder="$(dirname "$src")"
  test -s "$src"
  if [[ -s "$folder/prediction_segm.nii.gz" && -s "$folder/synthseg_qc.csv" ]]; then
    echo "Already segmented: $(basename "$folder")"
  else
    "$SYNTHSEG_PYTHON" "$SYNTHSEG_HOME/scripts/commands/SynthSeg_predict.py" \
      --i "$src" --o "$folder/prediction_segm.nii.gz" \
      --qc "$folder/synthseg_qc.csv" --fast --cpu --threads "$THREADS"
    test -s "$folder/prediction_segm.nii.gz"
    test -s "$folder/synthseg_qc.csv"
  fi
done
