from datasets import load_dataset, Audio
import os

dataset = load_dataset("KVoice/JayVoice")
# Cast to Audio(decode=False) to get raw bytes/path without immediate decoding
dataset = dataset.cast_column("audio", Audio(decode=False))

# Access the training split
train_data = dataset["train"]

# Define output directory
output_dir = "downloaded_audio"
os.makedirs(output_dir, exist_ok=True)

# Loop through the dataset and save audio files
for i, item in enumerate(train_data):
    audio_info = item["audio"]
    audio_bytes = audio_info["bytes"]
    audio_path = audio_info.get("path", "")
    
    # Determine filename
    file_name = item.get("file_name", f"audio_{i}")
    
    # Try to determine extension from audio_path if file_name lacks one
    if not os.path.splitext(file_name)[1]:
        ext = os.path.splitext(audio_path)[1] if audio_path else ".wav"
        if not ext:
            ext = ".wav" # Fallback
        file_name += ext
        
    output_path = os.path.join(output_dir, file_name)
    
    # Write raw bytes
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
        
    print(f"Saved {output_path}")

print("All audio files downloaded and saved.")

