#!/bin/bash
set -e

echo "=============================="
echo " VLM PEFT Benchmark Setup"
echo "=============================="

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. source venv/bin/activate"
echo "  2. huggingface-cli login   # for gated models (Llama)"
echo "  3. python datasets/download_datasets.py"
echo "  4. bash scripts/run_all_experiments.sh"
