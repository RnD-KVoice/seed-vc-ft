#!/bin/bash

# Output directory
mkdir -p test_results

echo "Running Singing Voice Conversion Inference..."

python inference.py \
  --source "processed_dataset/isolated_vocals_2406_001_2406_001_seg10.wav" \
  --target "examples/source/Wiz Khalifa,Charlie Puth - See You Again [vocals]_[cut_28sec].wav" \
  --output "test_results_voice_on_source" \
  --checkpoint "./runs/seed_star_finetune_bs1/ft_model.pth" \
  --config "./runs/seed_star_finetune_bs1/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml" \
  --diffusion-steps 50 \
  --length-adjust 1.0 \
  --inference-cfg-rate 0.7 \
  --f0-condition True \
  --auto-f0-adjust False \
  --fp16 True

echo "Inference complete! Check the 'test_results' folder."
