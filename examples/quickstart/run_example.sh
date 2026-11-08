#!/usr/bin/env bash
# CASPER quick-start. Trains a small network on the included data, scores it, plots it and checks the result.
# Runs on the CPU on purpose, so the numbers can be compared with expected_output/.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

OUTPUT=examples/quickstart/output
rm -rf "$OUTPUT"
python train.py --config examples/quickstart/config_quickstart.yaml
python examples/quickstart/evaluate_example.py
python examples/quickstart/plot_results.py
python examples/quickstart/compare_with_expected.py
echo "Figure: $OUTPUT/quickstart_t2.png"
