#!/usr/bin/env bash
# Full NLP pipeline: corpus generation -> sentiment + topics + aspects.
set -e
cd "$(dirname "$0")"
python3 src/generate_data.py
python3 src/train.py
echo "Done. See reports/results.json. Dashboard: streamlit run app.py"
