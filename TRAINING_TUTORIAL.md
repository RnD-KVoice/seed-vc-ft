# Seed-VC Fine-tuning Tutorial

This guide explains how to fine-tune Seed-VC models on your own dataset.

## 1. Data Preparation

Before starting, ensure your dataset is ready:
- **Format:** `.wav`, `.flac`, `.mp3`, `.m4a`, `.opus`, or `.ogg`.
- **Structure:** A flat folder containing audio files (e.g., `downloaded_audio/`) or subfolders. Structure does not strictly matter as long as the script can find the files.
- **Length:** Audio clips should ideally be between **1 to 30 seconds**.
- **Quality:** Clean audio without background music (BGM) or noise is best for high-quality results.
- **Quantity:** Minimum 1 utterance per speaker. More data generally equals better similarity.

---

## 2. Training Commands

Choose the command below that matches your desired use case.

### 🎶 Option A: Singing Voice Conversion (SVC) - **Recommended for you**
**Best for:** High-quality singing voice transfer (44.1kHz).
**Model:** `seed-uvit-whisper-base`

```bash
python train.py \
  --config configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --dataset-dir downloaded_audio \
  --run-name my_svc_finetune \
  --batch-size 4 \
  --max-steps 2000 \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 2
```

### 🗣️ Option B: Offline Voice Conversion (VC)
**Best for:** Standard speech-to-speech conversion where real-time latency isn't a concern (22.05kHz).
**Model:** `seed-uvit-whisper-small-wavenet`

```bash
python train.py \
  --config configs/presets/config_dit_mel_seed_uvit_whisper_small_wavenet.yml \
  --dataset-dir downloaded_audio \
  --run-name my_offline_vc_finetune \
  --batch-size 4 \
  --max-steps 2000 \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 2
```

### ⏱️ Option C: Real-time Voice Conversion
**Best for:** Low-latency streaming/live usage (22.05kHz).
**Model:** `seed-uvit-tat-xlsr-tiny`

```bash
python train.py \
  --config configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml \
  --dataset-dir downloaded_audio \
  --run-name my_realtime_finetune \
  --batch-size 4 \
  --max-steps 2000 \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 2
```

### 🧠 Option D: V2 Model (Voice & Accent Conversion)
**Best for:** Disentangling accent and timbre, better anonymization.
**Model:** `hubert-bsqvae-small`

```bash
accelerate launch train_v2.py \
  --dataset-dir downloaded_audio \
  --run-name my_v2_finetune \
  --batch-size 2 \
  --max-steps 2000 \
  --max-epochs 1000 \
  --save-every 500 \
  --num-workers 2 \
  --train-cfm
```

---

## 3. Key Parameters Explained

- `--dataset-dir`: Path to your folder of audio files.
- `--run-name`: Name for this training run. Checkpoints are saved in `./runs/<run-name>/`.
- `--max-steps`: Total training steps. **2000+** is recommended for decent results, though you can see effects after just 100-200 steps.
- `--batch-size`: Adjust based on your GPU VRAM. If you get "Out of Memory" errors, lower this (e.g., to 2 or 1).
- `--save-every`: How often to save a checkpoint (e.g., every 500 steps).

---

## 4. Inference with Fine-tuned Models

Once training is complete, your model will be in `runs/<run-name>/ft_model.pth` (and a config file).

**For Singing Voice Conversion (SVC):**

```bash
python inference.py \
  --source path/to/source_song.wav \
  --target path/to/reference_audio_from_dataset.wav \
  --output output_folder \
  --checkpoint-path runs/my_svc_finetune/ft_model.pth \
  --config-path runs/my_svc_finetune/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --f0-condition True \
  --diffusion-steps 50
```

**Important Inference Flags for SVC:**
- `--f0-condition True`: **Crucial** for singing to keep the melody correct.
- `--diffusion-steps 50`: Higher steps (30-50) improve audio quality for singing.
- `--auto-f0-adjust False`: Keep this False for singing unless the source pitch is vastly different from the target's vocal range.
```