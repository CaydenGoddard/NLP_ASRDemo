"""
record.py

Records a short clip from your microphone and saves it as sample.wav
(16 kHz mono, which is the sample rate Whisper uses internally).

Usage:  python record.py
"""

import sounddevice as sd
from scipy.io.wavfile import write

SECONDS = 10          # assignment suggests 5-15 seconds
SAMPLE_RATE = 16000   # 16 kHz
OUTPUT_FILE = "sample.wav"

input("Press Enter, then read your sentence out loud...")
print(f"Recording for {SECONDS} seconds...")
audio = sd.rec(int(SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE,
               channels=1, dtype="int16")
sd.wait()
write(OUTPUT_FILE, SAMPLE_RATE, audio)
print(f"Saved {OUTPUT_FILE}")
