#!/bin/bash

# Ensure huggingface_hub is installed
if ! python -c "import huggingface_hub" &> /dev/null; then
    echo "huggingface_hub not found. Installing..."
    pip install -U huggingface_hub
fi

# Create the custom_model directory if it doesn't exist
mkdir -p ./custom_model

echo "Downloading DiT_epoch_00002_step_15000_star15.pth..."
huggingface-cli download WeirdhostRnD/seed-star-v1.5 DiT_epoch_00002_step_15000_star15.pth --local-dir ./custom_model --repo-type model --cache-dir /home/dzakirm/.gemini/tmp/77df9d671e7e419d376672edeac0ab2cc5c02e617ce1d4b2419466dcec719d61/hf_cache

echo "Downloading config_dit_mel_seed_uvit_whisper_base_f0_44k.yml..."
huggingface-cli download WeirdhostRnD/seed-star-v1.5 config_dit_mel_seed_uvit_whisper_base_f0_44k.yml --local-dir ./custom_model --repo-type model --cache-dir /home/dzakirm/.gemini/tmp/77df9d671e7e419d376672edeac0ab2cc5c02e617ce1d4b2419466dcec719d61/hf_cache

echo "Download complete. Files are in ./custom_model/"