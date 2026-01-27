#!/bin/bash
set -e

# Configuration
MODEL_ID=${1:-"distilgpt2"}
REVISION="main"
CACHE_DIR=".cache/models"
VENV_DIR=".venv"
OUTPUT_LMOD="models/${MODEL_ID}.lmod"

echo "=== E2E GPT-2 Conversion Pipeline: ${MODEL_ID} ==="

# 1. Bootstrap environment
./scripts/bootstrap_venv.sh

# Activate venv
source "$VENV_DIR/bin/activate"

# 2. Fetch assets
python3 scripts/fetch_gpt2_assets.py --model "$MODEL_ID" --revision "$REVISION" --cache-dir "$CACHE_DIR"

# 3. Convert to LMOD
PTH_PATH="${CACHE_DIR}/${MODEL_ID}/${REVISION}/model.pth"
mkdir -p "$(dirname "$OUTPUT_LMOD")"

echo "Converting ${PTH_PATH} to ${OUTPUT_LMOD}..."
python3 tools/convert_gpt2.py --input "$PTH_PATH" --output "$OUTPUT_LMOD"

# 4. Smoke Test
echo "=== Running Smoke Test (Inspect) ==="
if [ -f "./build/gpt2_inference" ]; then
    ./build/gpt2_inference inspect "$OUTPUT_LMOD"
    
    # 5. Real Prompt Test
    PROMPT=${2:-"The meaning of life is"}
    echo "=== Running Real Prompt Test: \"$PROMPT\" ==="
    
    # Tokenize
    TOKEN_IDS=$(python3 tools/hf_tokenize.py --model "$MODEL_ID" --text "$PROMPT")
    echo "Token IDs: $TOKEN_IDS"
    
    # Generate
    GEN_IDS_RAW=$(./build/gpt2_inference generate --model "$OUTPUT_LMOD" --tokens "$TOKEN_IDS" --max_new 10 --sampler greedy)
    
    # Extract generated IDs (the part after "Output: ")
    GEN_IDS=$(echo "$GEN_IDS_RAW" | grep "Output:" | cut -d':' -f2 | xargs | tr ' ' ',')
    echo "Generated IDs: $GEN_IDS"
    
    # Detokenize
    RESULT=$(python3 tools/hf_detokenize.py --model "$MODEL_ID" --tokens "$GEN_IDS")
    echo "Full Output: $RESULT"
else
    echo "Warning: ./build/gpt2_inference not found. Skipping binary smoke test."
    echo "You may need to build the C++ project first: cmake -B build && make -C build"
fi

echo "=== E2E Pipeline Completed Successfully ==="
echo "Final model: ${OUTPUT_LMOD}"
