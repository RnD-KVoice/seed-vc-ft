import os
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm

# Configuration
input_dir = 'downloaded_audio'
output_dir = 'processed_dataset'
target_sr = 44100  # Matching the SVC model requirement
min_duration = 2.0
max_duration = 20.0 # Keeping it well under 30s for safety
top_db = 30         # Silence threshold

os.makedirs(output_dir, exist_ok=True)

print(f"Processing audio from {input_dir} to {output_dir}...")

# Get list of all files first
audio_files = []
for root, dirs, files in os.walk(input_dir):
    for file in files:
        if file.lower().endswith(('.wav', '.flac', '.mp3', '.m4a', '.opus', '.ogg')):
            audio_files.append(os.path.join(root, file))

processed_count = 0

# Use tqdm for the progress bar
for file_path in tqdm(audio_files, desc="Slicing Audio", unit="file"):
    filename_no_ext = os.path.splitext(os.path.basename(file_path))[0]
    
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=target_sr, mono=True)
        
        # Split by silence
        # non_silent_intervals is a list of [start, end] samples
        non_silent_intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
        
        for i, (start, end) in enumerate(non_silent_intervals):
            segment = y[start:end]
            duration = len(segment) / sr
            
            # If segment is too long, split it further simply by length
            if duration > max_duration:
                # Calculate number of chunks needed
                num_chunks = int(np.ceil(duration / max_duration))
                chunk_samples = int(np.ceil(len(segment) / num_chunks))
                
                for j in range(num_chunks):
                    chunk_start = j * chunk_samples
                    chunk_end = min((j + 1) * chunk_samples, len(segment))
                    sub_segment = segment[chunk_start:chunk_end]
                    
                    if len(sub_segment) / sr >= min_duration:
                        out_name = f"{filename_no_ext}_seg{i}_chunk{j}.wav"
                        out_path = os.path.join(output_dir, out_name)
                        sf.write(out_path, sub_segment, sr)
                        processed_count += 1
                        
            elif duration >= min_duration:
                # Save valid segment
                out_name = f"{filename_no_ext}_seg{i}.wav"
                out_path = os.path.join(output_dir, out_name)
                sf.write(out_path, segment, sr)
                processed_count += 1
                
    except Exception as e:
        tqdm.write(f"Error processing {file_path}: {e}")

print(f"\nDone! Created {processed_count} valid audio segments in '{output_dir}'.")