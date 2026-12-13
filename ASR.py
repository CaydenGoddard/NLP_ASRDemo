"""
ASR.py

Automatic Speech Recognition (ASR) Demo
NLP_ASRDemo - Assignment 15.5

What this program does:
1. Loads an OpenAI Whisper model
2. Transcribes a .wav audio file
3. Prints the recognized text
4. Compares it to a reference transcript and reports correct words,
   substitutions, deletions (missing words), insertions, and Word Error Rate (WER)
"""

import re
import whisper


# -----------------------------
# SETTINGS
# -----------------------------
AUDIO_FILE = "sample.wav"
MODEL_SIZE = "base"  # options: tiny, base, small, medium, large

# Part 3: what was ACTUALLY said in the clip (type it exactly as spoken)
REFERENCE_TRANSCRIPT = (
    "My name is Cayden Goddard, and I'm studying artificial intelligence "
    "at Moraine Park Technical College in Wisconsin."
)


# -----------------------------
# LOAD MODEL
# -----------------------------
def load_model():
    """
    Load the Whisper model.
    """
    model = whisper.load_model(MODEL_SIZE)
    return model


# -----------------------------
# TRANSCRIBE AUDIO
# -----------------------------
def transcribe_audio(model, audio_file):
    """
    Transcribe the given audio file.
    """
    # fp16=False avoids a warning when running on a CPU
    result = model.transcribe(audio_file, language="en", fp16=False)

    # Return only the text portion of the result
    transcription = result["text"].strip()

    return transcription


# -----------------------------
# ANALYSIS HELPERS
# -----------------------------
def normalize(text):
    """
    Lowercase and strip punctuation so "Dog." and "dog" count as the same word.
    Apostrophes are kept so "don't" stays one word.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return text.split()


def align_words(reference, hypothesis):
    """
    Align reference and ASR words with minimum edit distance (Levenshtein)
    at the word level. Returns a list of (operation, ref_word, hyp_word) where
    operation is one of: CORRECT, SUBSTITUTION, DELETION, INSERTION.
    """
    n, m = len(reference), len(hypothesis)

    # dp[i][j] = cost of turning the first i ref words into the first j hyp words
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,  # match or substitution
                dp[i - 1][j] + 1,         # deletion (word missing from ASR)
                dp[i][j - 1] + 1,         # insertion (extra word in ASR)
            )

    # Walk back through the table to recover the alignment
    alignment = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
            0 if reference[i - 1] == hypothesis[j - 1] else 1
        ):
            op = "CORRECT" if reference[i - 1] == hypothesis[j - 1] else "SUBSTITUTION"
            alignment.append((op, reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            alignment.append(("DELETION", reference[i - 1], None))
            i -= 1
        else:
            alignment.append(("INSERTION", None, hypothesis[j - 1]))
            j -= 1

    alignment.reverse()
    return alignment


def analyze(reference_text, asr_text):
    """
    Compare the ASR output to the reference transcript and print a report.
    """
    ref_words = normalize(reference_text)
    hyp_words = normalize(asr_text)
    alignment = align_words(ref_words, hyp_words)

    correct = [r for op, r, h in alignment if op == "CORRECT"]
    subs = [(r, h) for op, r, h in alignment if op == "SUBSTITUTION"]
    dels = [r for op, r, h in alignment if op == "DELETION"]
    ins = [h for op, r, h in alignment if op == "INSERTION"]

    print("\n--- WORD-BY-WORD ALIGNMENT ---")
    print(f"{'REFERENCE':<15}{'ASR OUTPUT':<15}RESULT")
    for op, r, h in alignment:
        print(f"{(r or '***'):<15}{(h or '***'):<15}{op}")

    print("\n--- ERROR SUMMARY ---")
    print(f"Correct words ({len(correct)}): {', '.join(correct) or 'none'}")
    print(f"Incorrect words / substitutions ({len(subs)}): "
          + (", ".join(f"'{r}' -> '{h}'" for r, h in subs) or "none"))
    print(f"Missing words / deletions ({len(dels)}): {', '.join(dels) or 'none'}")
    print(f"Inserted words ({len(ins)}): {', '.join(ins) or 'none'}")

    # WER = (S + D + I) / N, where N = number of words in the reference
    errors = len(subs) + len(dels) + len(ins)
    wer = errors / len(ref_words) if ref_words else 0.0
    print(f"\nReference word count: {len(ref_words)}")
    print(f"Total errors (S + D + I): {errors}")
    print(f"Word Error Rate (WER): {wer:.2%}")
    print(f"Word Accuracy: {max(0.0, 1 - wer):.2%}")


# -----------------------------
# MAIN
# -----------------------------
def main():
    print(f"Loading Whisper model ({MODEL_SIZE})...")

    try:
        model = load_model()
    except Exception as e:
        print("ERROR loading model:", e)
        return

    print("Model loaded successfully.")

    try:
        transcription = transcribe_audio(model, AUDIO_FILE)
    except FileNotFoundError:
        print(f"ERROR: Could not find {AUDIO_FILE}")
        return
    except Exception as e:
        print("ERROR during transcription:", e)
        return

    print("\n--- TRANSCRIPTION RESULT ---")
    print(transcription)
    print("----------------------------")

    print("\n--- REFERENCE TRANSCRIPT ---")
    print(REFERENCE_TRANSCRIPT)
    print("----------------------------")

    analyze(REFERENCE_TRANSCRIPT, transcription)


if __name__ == "__main__":
    main()
