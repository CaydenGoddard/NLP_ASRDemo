# NLP_ASRDemo
 
**Assignment 15.5: Automatic Speech Recognition Demo and Analysis**
Cayden Goddard · Moraine Park Technical College
 
This project uses OpenAI's [Whisper](https://github.com/openai/whisper) speech recognition model to transcribe a short recording of my voice. It then compares the output to a reference transcript, word by word, to measure how accurate the transcription was.
 
## Files
 
| File | Purpose |
|------|---------|
| `ASR.py` | Loads Whisper, transcribes `sample.wav`, and compares the result to the reference transcript |
| `record.py` | Records a 10-second clip from the microphone and saves it as `sample.wav` (16 kHz, mono) |
| `sample.wav` | The audio clip used for this assignment |
| `requirements.txt` | Python packages needed to run the project |
 
## How it works
 
1. **Transcribe:** `ASR.py` loads the Whisper `base` model and transcribes `sample.wav`.
2. **Normalize:** Both the ASR output and the reference transcript are lowercased and stripped of punctuation, so "Wisconsin." and "wisconsin" count as the same word.
3. **Align:** The two word sequences are lined up using minimum edit distance (Levenshtein distance at the word level). Each word is labeled as one of the following:
   - **Correct**: the word matches
   - **Substitution**: the wrong word was recognized
   - **Deletion**: a spoken word is missing from the output
   - **Insertion**: the output has a word that was never spoken
4. **Score:** The program reports the **Word Error Rate**:
 
   ```
   WER = (Substitutions + Deletions + Insertions) / Number of words in the reference
   ```
 
## Setup
 
Requires Python 3 and [FFmpeg](https://ffmpeg.org/). Whisper uses FFmpeg to read audio files.
 
```bash
# Windows: install FFmpeg, then restart the terminal
winget install ffmpeg
 
# Install the Python packages
pip install -r requirements.txt
```
 
## Usage
 
```bash
# Optional: record a new clip (overwrites sample.wav)
python record.py
 
# Transcribe and analyze
python ASR.py
```
 
If you record a new clip, update `REFERENCE_TRANSCRIPT` in `ASR.py` to match what you said.
 
## Results
 
| | Transcript |
|---|---|
| **Reference** | My name is Cayden Goddard, and I'm studying artificial intelligence at Moraine Park Technical College in Wisconsin. |
| **Whisper (base)** | My name is Kaden Gutterd and I'm studying Artificial Intelligence at Marine Park Technical Appalachian Wisconsin. |
 
| Metric | Value |
|--------|-------|
| Reference words | 17 |
| Correct | 12 |
| Substitutions | 4 (Cayden → Kaden, Goddard → Gutterd, Moraine → Marine, in → Appalachian) |
| Deletions | 1 (college) |
| Insertions | 0 |
| **Word Error Rate** | **29.41%** |
 
**Takeaway:** Whisper recognized every common word correctly. All five errors were on proper nouns: my name, and the name of my school. When the model wasn't sure what it heard, it fell back on more common words that sound similar ("Marine" for "Moraine"). It also merged "College in" into the single word "Appalachian." This shows that ASR accuracy depends heavily on vocabulary: words that rarely appear in the model's training data are the most likely to be misrecognized.
