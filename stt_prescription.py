#!/usr/bin/env python3
"""
stt_prescription.py
Offline lightweight STT for medical prescriptions (Vosk)
Supports: microphone live input OR pre-recorded .wav input
Features:
 - Post-processing: common-medical-word correction
 - Converts number words to digits (e.g. "five hundred" -> "500")
 - Normalizes units (milligrams -> mg)
 - Reports model size, cold-start time, and (optionally) RAM usage
"""

import os
import sys
import time
import json
import wave
import argparse
import queue
import re
from pathlib import Path

try:
    import psutil
except Exception:
    psutil = None

try:
    import sounddevice as sd
except Exception:
    sd = None

from vosk import Model, KaldiRecognizer

# -------------------------
# Simple text->int converter
# Supports numbers up to millions (typical prescription needs)
# -------------------------
numwords = {}
units = [
    "zero","one","two","three","four","five","six","seven","eight","nine","ten",
    "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen",
]
tens = ["", "", "twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"]
scales = ["hundred","thousand","million","billion","trillion"]

for idx, word in enumerate(units): numwords[word] = (1, idx)
for idx, word in enumerate(tens): 
    if word: numwords[word] = (1, idx * 10)
numwords["hundred"] = (100, 0)
numwords["thousand"] = (1000, 0)
numwords["million"] = (1000000, 0)
numwords["billion"] = (1000000000, 0)

def text2int(text):
    """
    Convert number-words in a phrase into numeric digits.
    Example: "five hundred twenty five" -> "525"
    This function finds contiguous runs of number words and replaces them with digits.
    """
    tokens = re.split(r'(\W+)', text)  # keep separators
    out_tokens = []
    cur = 0
    cur_scale = 0
    in_number = False

    def flush_number():
        nonlocal cur, cur_scale, in_number
        if not in_number:
            return None
        value = cur + cur_scale
        cur = 0
        cur_scale = 0
        in_number = False
        return str(value)

    i = 0
    while i < len(tokens):
        t = tokens[i].lower()
        if t.strip() == "":
            out_tokens.append(tokens[i])
            i += 1
            continue
        # check if token is a number word
        word = re.sub(r'[^\w-]', '', t)
        if word in numwords:
            in_number = True
            scale, increment = numwords[word]
            if scale == 1:
                cur += increment
            else:
                # scale like hundred/thousand...
                if cur == 0:
                    cur = 1
                cur = cur * scale + cur_scale
                # keep cur_scale additive
            i += 1
            # if next token is hyphenated like twenty-five handle by splitting earlier
            continue
        else:
            # not a number word
            if in_number:
                num_text = flush_number()
                if num_text is not None:
                    out_tokens.append(num_text)
            out_tokens.append(tokens[i])
            i += 1

    # flush at end
    if in_number:
        num_text = flush_number()
        if num_text: out_tokens.append(num_text)

    return "".join(out_tokens)

# -------------------------
# Medical corrections & normalization
# -------------------------
MED_CORRECTIONS = {
    # common misrecognitions -> canonical
    "parasitamol": "paracetamol",
    "paracitamol": "paracetamol",
    "para cetamol": "paracetamol",
    "amoxycillin": "amoxicillin",
    "amoxacillin": "amoxicillin",
    "ibuprofen": "ibuprofen",
    "metformin": "metformin",
    # units
    "milligrams": "mg",
    "milligram": "mg",
    "milli gram": "mg",
    "millilitre": "ml",
    "milliliters": "ml",
    "tablets": "tablet",
    "capsules": "capsule",
    # dosing words lowercased
    "once daily": "once daily",
    "twice daily": "twice daily",
    "after food": "after food",
    "before food": "before food",
    "as needed": "as needed",
}

UNIT_PATTERNS = [
    (re.compile(r'\bmilligrams?\b', re.IGNORECASE), 'mg'),
    (re.compile(r'\bmilliliters?\b', re.IGNORECASE), 'ml'),
    (re.compile(r'\btablets?\b', re.IGNORECASE), 'tablet'),
    (re.compile(r'\bcapsules?\b', re.IGNORECASE), 'capsule'),
]

DOSING_PATTERNS = [
    (re.compile(r'\bonce daily\b', re.IGNORECASE), 'once daily'),
    (re.compile(r'\btwice daily\b', re.IGNORECASE), 'twice daily'),
    (re.compile(r'\bthree times a day\b', re.IGNORECASE), 'three times a day'),
    (re.compile(r'\bafter food\b', re.IGNORECASE), 'after food'),
    (re.compile(r'\bbefore food\b', re.IGNORECASE), 'before food'),
]

def apply_corrections(s: str):
    s = s.strip().lower()
    # basic replacements from dictionary (wordwise)
    words = s.split()
    words = [MED_CORRECTIONS.get(w, w) for w in words]
    s = " ".join(words)

    # unify units
    for pat, repl in UNIT_PATTERNS:
        s = pat.sub(repl, s)

    # unify dosing phrases
    for pat, repl in DOSING_PATTERNS:
        s = pat.sub(repl, s)

    # collapse multiple spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# convert things like "500 mg" formatting (ensure space)
def tidy_units(s: str):
    # ensure digit + space + unit
    s = re.sub(r'(\d)\s*(mg|ml)\b', r'\1 \2', s)
    return s

def normalize_prescription_text(raw_text: str):
    # 1. lower and basic cleanup
    text = raw_text.lower()
    text = re.sub(r'[^\w\s-]', ' ', text)  # remove punctuation except hyphen
    # 2. convert number words to digits
    text = text2int(text)
    # 3. apply corrections and unit normalization
    text = apply_corrections(text)
    # 4. tidy units
    text = tidy_units(text)
    # 5. fix spacing
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------
# Utility: measure model dir size
# -------------------------
def get_dir_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            try:
                total += os.path.getsize(fp)
            except Exception:
                pass
    return total

# -------------------------
# STT logic: microphone or wav
# -------------------------
q = queue.Queue()

def mic_callback(indata, frames, time_, status):
    if status:
        print("Mic status:", status)
    q.put(bytes(indata))

def run_from_mic(model_path):
    if sd is None:
        raise RuntimeError("sounddevice not available. Install with 'pip install sounddevice' to use microphone.")
    model = Model(model_path)
    rec = KaldiRecognizer(model, 16000)
    print("\n🎤 Listening (press Ctrl+C to stop)...\n")
    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=mic_callback):
        while True:
            data = q.get()
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                raw = res.get("text", "")
                norm = normalize_prescription_text(raw)
                if raw.strip() == "":
                    # partials might be empty
                    continue
                print("📝 Raw  :", raw)
                print("✅ Final:", norm, "\n")

def run_from_wav(model_path, wav_path):
    model = Model(model_path)
    rec = KaldiRecognizer(model, 16000)
    wf = wave.open(wav_path, "rb")
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
        print("Note: WAV not 16k mono 16-bit. Converting on-the-fly may be required for best results.")
        # Still attempt but results may degrade.
    print(f"\n🎧 Processing WAV: {wav_path}\n")
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            raw = res.get("text", "")
            norm = normalize_prescription_text(raw)
            if raw.strip():
                print("📝 Raw  :", raw)
                print("✅ Final:", norm, "\n")
    # final partial
    final = json.loads(rec.FinalResult())
    raw = final.get("text", "")
    if raw.strip():
        norm = normalize_prescription_text(raw)
        print("📝 Raw  :", raw)
        print("✅ Final:", norm, "\n")

# -------------------------
# Main: arg parsing, metrics, run
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="Offline STT for medical prescriptions (Vosk).")
    ap.add_argument("--wav", type=str, help="Path to .wav file to transcribe (optional). If omitted, uses microphone.")
    ap.add_argument("--model", type=str, default="model", help="Path to Vosk model directory (default: model)")
    args = ap.parse_args()

    model_path = args.model
    if not os.path.isdir(model_path):
        print("ERROR: Model directory not found at:", model_path)
        print("Put the unzipped vosk model inside a folder named 'model' next to this script.")
        sys.exit(1)

    # Cold-start measurement (time to load model)
    t0 = time.time()
    try:
        model = Model(model_path)
    except Exception as e:
        print("Model load error:", e)
        sys.exit(1)
    cold_start = time.time() - t0

    # model size
    model_bytes = get_dir_size(model_path)
    model_mb = model_bytes / (1024*1024)

    print("=== STT Prescription Prototype ===")
    print(f"Model path: {model_path}")
    print(f"Model size: {model_mb:.2f} MB")
    print(f"Cold start (model load): {cold_start:.2f} seconds")
    if psutil:
        p = psutil.Process(os.getpid())
        mem_mb = p.memory_info().rss / (1024*1024)
        print(f"Current Python RSS memory: {mem_mb:.2f} MB (before inference)")
    else:
        print("psutil not installed — RAM usage not measured (optional: pip install psutil)")

    # Choose run mode
    try:
        if args.wav:
            run_from_wav(model_path, args.wav)
        else:
            run_from_mic(model_path)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print("Runtime error:", e)

    # final memory check
    if psutil:
        p = psutil.Process(os.getpid())
        print(f"Final Python RSS memory: {p.memory_info().rss / (1024*1024):.2f} MB")

if __name__ == "__main__":
    main()
