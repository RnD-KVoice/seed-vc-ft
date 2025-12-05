import os
import librosa
import soundfile as sf

dataset_dir = 'downloaded_audio'
min_duration = 1.0
max_duration = 30.0

short_files = []
long_files = []
valid_files = []

print(f"Scanning {dataset_dir} for audio length issues...")

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        if file.lower().endswith(('.wav', '.flac', '.mp3', '.m4a', '.opus', '.ogg')):
            file_path = os.path.join(root, file)
            try:
                # Just get duration to be fast
                duration = librosa.get_duration(path=file_path)
                
                if duration < min_duration:
                    short_files.append((file_path, duration))
                elif duration > max_duration:
                    long_files.append((file_path, duration))
                else:
                    valid_files.append(file_path)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

print(f"\nSummary:")
print(f"Valid files: {len(valid_files)}")
print(f"Too short (< {min_duration}s): {len(short_files)}")
print(f"Too long (> {max_duration}s): {len(long_files)}")

if short_files:
    print("\nSample short files:")
    for f, d in short_files[:5]:
        print(f"  {f}: {d:.2f}s")

if long_files:
    print("\nSample long files:")
    for f, d in long_files[:5]:
        print(f"  {f}: {d:.2f}s")
