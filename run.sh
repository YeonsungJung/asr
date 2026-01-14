#!/bin/bash
# Multilingual Voice Router - Run Script
set -e
cd "$(dirname "$0")"

# Check API key
if [ -z "$OPENROUTER_API_KEY" ]; then
    echo "Error: OPENROUTER_API_KEY not set"
    echo "Run: export OPENROUTER_API_KEY=your_key"
    exit 1
fi

# Install dependencies
pip install -q -r requirements.txt

# Check and download data if needed
if [ ! -d "data/en" ] || [ ! -f "data/metadata.json" ]; then
    echo "Downloading dataset from HuggingFace..."
    python -c "
from huggingface_hub import hf_hub_download
import tarfile
tar_path = hf_hub_download('ysjung77/asr', 'data.tar.gz', repo_type='dataset')
with tarfile.open(tar_path, 'r:gz') as tar:
    tar.extractall('.')
print('Data downloaded successfully')
"
fi

# Run pipeline
ITERATIONS=${1:-10}
echo "Running pipeline with $ITERATIONS iterations..."
python pipeline.py --iterations $ITERATIONS
