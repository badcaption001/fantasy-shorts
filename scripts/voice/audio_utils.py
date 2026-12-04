"""Audio helpers: text cleanup, silence padding, loudness, create-only file writing,
WAV reading, validation and narration comparison.
Pure numpy + the standard library. No network, no secrets.

SAFETY RULE: nothing in this module ever deletes, renames or overwrites a file.
Every write uses create-only mode and raises OutputExistsError if the path exists."""
import difflib
import json
import math
import numbers
import os
import re
import unicodedata
import wave

import numpy as np

SAMPLE_RATE = 24000            # Kokoro's native rate. FFmpeg resamples later.
LEAD_SILENCE_SEC = 0.10        # breathing room before each scene's speech
TAIL_SILENCE_SEC = 0.35        # pause after each scene
CTA_TAIL_SILENCE_SEC = 0.50    # slightly longer pause after the closing call to action
TARGET_RMS_DBFS = -20.0        # speech loudness target (final mastering happens in FFmpeg)
PEAK_LIMIT_DBFS = -1.0
MAX_GAIN_DB = 12.0
MIN_GAIN_DB = -24.0
MIN_SPEECH_SEC = 0.5
SILENCE_RMS_DBFS = -55.0
MAX_ABS_SAMPLE = 1.0           # float samples must lie in -1.0..1.0 (rejected, never clipped)
WORDS_PER_SEC_NOMINAL = 2.45   # same pace assumption as the story generator
NARRATION_MATCH_THRESHOLD = 0.90

_EMOJI = re.compile("[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")


class OutputExistsError(Exception):
    """A file or folder we were about to create already exists. We never overwrite."""


class InvalidAudioError(ValueError):
    """Audio has an unsupported shape or type, or contains unusable values."""


def check_sample_rate(sr):
    """Return None if `sr` is exactly the supported rate (24,000 Hz), otherwise a clear message.
    Zero, negative, non-whole, non-finite, non-numeric and every other rate are rejected."""
    if isinstance(sr, bool) or not isinstance(sr, numbers.Real):
        return f"sample rate must be a number of Hz, got {sr!r}"
    if not math.isfinite(sr):
        return f"sample rate must be a finite number, got {sr!r}"
    if sr != int(sr):
        return f"sample rate must be a whole number of Hz, got {sr!r}"
    if sr <= 0:
        return f"sample rate must be positive, got {sr!r}"
    if int(sr) != SAMPLE_RATE:
        return f"unexpected sample rate {int(sr)} Hz: only {SAMPLE_RATE} Hz is supported"
    return None


def check_mono_shape(x):
    """Return (array, None) for floating-point ONE-dimensional mono audio, otherwise (None, message).
    Nothing is flattened, reshaped or converted: stereo, multi-channel, batched and integer
    audio are rejected."""
    try:
        arr = np.asarray(x)
    except (ValueError, TypeError):
        return None, "audio data could not be read as numbers"
    if np.issubdtype(arr.dtype, np.integer):
        return None, (f"integer audio ({arr.dtype}) is not supported: expected floating-point "
                      f"samples between -1.0 and 1.0")
    if not np.issubdtype(arr.dtype, np.floating):
        return None, f"audio has an unsupported data type ({arr.dtype})"
    if arr.ndim == 0:
        return None, "audio is a single value, not a one-dimensional list of samples"
    if arr.ndim != 1:
        return None, (f"unsupported audio shape {arr.shape}: expected one-dimensional mono "
                      f"samples (stereo, multi-channel and batched audio are not supported)")
    return arr, None


# ------------------------------------------------------- create-only output ----
def ensure_root(path):
    """Make sure the top output folder exists (harmless if it already does)."""
    os.makedirs(path, exist_ok=True)


def make_new_dir(path):
    """Create ONE new folder. Refuses to reuse an existing folder."""
    try:
        os.mkdir(path)
    except FileExistsError:
        raise OutputExistsError(f"refusing to reuse an existing folder: {path}")


def write_json_new(path, obj):
    """Create a new JSON file. Refuses to overwrite."""
    try:
        f = open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise OutputExistsError(f"refusing to overwrite an existing file: {path}")
    with f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def write_wav_new(path, x, sr=SAMPLE_RATE):
    """Create a new 16-bit mono PCM WAV (what FFmpeg reads without fuss). Refuses to overwrite.
    Invalid input (sample rate other than 24,000 Hz, wrong shape or type, integer samples, empty,
    NaN or infinite, or samples outside -1.0..1.0) is rejected BEFORE any file is created, so
    rejected audio never leaves a file behind. Out-of-range samples are never clipped silently."""
    problem = check_sample_rate(sr)
    arr = None
    if problem is None:
        arr, problem = check_mono_shape(x)
    if problem is None and arr.size == 0:
        problem = "no audio samples"
    if problem is None and not np.all(np.isfinite(arr)):
        problem = "audio contains NaN or infinite values"
    if problem is None and float(np.max(np.abs(arr))) > MAX_ABS_SAMPLE:
        problem = (f"audio samples are outside the supported range of -1.0 to 1.0 "
                   f"(peak {float(np.max(np.abs(arr))):.3f}); out-of-range audio is rejected, "
                   f"never clipped")
    if problem:
        raise InvalidAudioError(problem)
    pcm = (np.asarray(arr, dtype=np.float64) * 32767.0).astype("<i2")
    try:
        f = open(path, "xb")
    except FileExistsError:
        raise OutputExistsError(f"refusing to overwrite an existing file: {path}")
    with f:
        w = wave.open(f, "wb")
        try:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sr))
            w.writeframes(pcm.tobytes())
        finally:
            w.close()
    return len(pcm)


def read_wav_info(path):
    with wave.open(path, "rb") as w:
        frames, rate = w.getnframes(), w.getframerate()
        return {"channels": w.getnchannels(), "sampwidth": w.getsampwidth(), "rate": rate,
                "frames": frames, "duration_sec": frames / rate if rate else 0.0}


# ------------------------------------------------------------- text cleanup ----
def _finish_sentence(t):
    t = t.strip()
    return t if not t or t[-1] in ".!?" else t + "."


def prepare_text(text):
    """Clean narration so the voice does not read symbols aloud or stumble on them."""
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = (t.replace("\u2019", "'").replace("\u2018", "'")
          .replace("\u201c", '"').replace("\u201d", '"'))
    t = re.sub(r"\s*[\u2013\u2014]\s*", ", ", t)
    t = _EMOJI.sub("", t)
    t = re.sub(r"[*_#~`<>\[\]{}|\\^]", "", t)
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"\s+", " ", t)
    return _finish_sentence(t)


def simplify_text(text):
    """Stricter cleanup used on the retry: letters, digits and basic punctuation only."""
    t = unicodedata.normalize("NFKD", str(text or ""))
    t = t.encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"[^A-Za-z0-9 .,!?'\-:;]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return _finish_sentence(t)


# ------------------------------------------------- narration comparison ----
def tokenize_for_compare(text):
    """Words only: lower-case, no punctuation, quotes, dashes, emoji or extra spacing.
    Harmless formatting differences therefore disappear before comparing."""
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = _EMOJI.sub(" ", t)
    t = re.sub(r"[^a-z0-9']+", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def compare_tokens(a, b):
    """Return (similarity 0..1, up to 5 sample differences). 1.0 = same words in same order."""
    if not a and not b:
        return 1.0, []
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal" and len(diffs) < 5:
            diffs.append(f"{tag}: '{' '.join(a[i1:i2])[:40]}' vs '{' '.join(b[j1:j2])[:40]}'")
    return sm.ratio(), diffs


# ------------------------------------------------------------------ loudness ----
def rms_dbfs(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(x * x)))
    return -120.0 if r <= 1e-9 else 20.0 * math.log10(r)


def peak_dbfs(x):
    x = np.asarray(x, dtype=np.float64)
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return -120.0 if p <= 1e-9 else 20.0 * math.log10(p)


def speech_rms_dbfs(x, sr=SAMPLE_RATE):
    """RMS over the parts that are actually speech (ignores quiet gaps between words)."""
    x = np.asarray(x, dtype=np.float64)
    frame = int(sr * 0.02)
    n = len(x) // frame
    if n == 0:
        return rms_dbfs(x)
    f = x[: n * frame].reshape(n, frame)
    fr = np.sqrt((f * f).mean(axis=1))
    active = fr[fr > 10 ** (-45 / 20)]
    if active.size == 0:
        return -120.0
    return 20.0 * math.log10(float(np.sqrt((active * active).mean())))


def normalise(x):
    """Bring speech to the target loudness without clipping. Returns (audio, gain_db)."""
    x, problem = check_mono_shape(x)
    if problem:
        raise InvalidAudioError(problem)
    x = np.asarray(x, dtype=np.float32)
    cur = speech_rms_dbfs(x)
    if cur <= -100:
        return x, 0.0
    gain_db = max(MIN_GAIN_DB, min(MAX_GAIN_DB, TARGET_RMS_DBFS - cur))
    y = x * (10 ** (gain_db / 20))
    pk = float(np.max(np.abs(y)))
    limit = 10 ** (PEAK_LIMIT_DBFS / 20)
    if pk > limit:
        scale = limit / pk
        y = y * scale
        gain_db += 20 * math.log10(scale)
    return y.astype(np.float32), gain_db


def pad(x, lead_sec, tail_sec, sr=SAMPLE_RATE):
    x, problem = check_mono_shape(x)
    if problem:
        raise InvalidAudioError(problem)
    return np.concatenate([np.zeros(int(lead_sec * sr), np.float32),
                           np.asarray(x, np.float32),
                           np.zeros(int(tail_sec * sr), np.float32)])


def validate_samples(x, n_words, speed, sr=SAMPLE_RATE):
    """Return a list of problems with raw synthesized audio (empty list = good).
    Checked in this order: sample rate (exactly 24,000 Hz), shape and type (only
    one-dimensional floating-point mono samples), emptiness, NaN or infinity, the -1.0..1.0
    range (out-of-range audio is rejected, never clipped), then speech length and silence."""
    problem = check_sample_rate(sr)
    if problem:
        return [problem]
    x, problem = check_mono_shape(x)
    if problem:
        return [problem]
    if x.size == 0:
        return ["no audio samples"]
    if not np.all(np.isfinite(x)):
        return ["audio contains NaN or infinite values"]
    peak = float(np.max(np.abs(x)))
    if peak > MAX_ABS_SAMPLE:
        return [f"audio samples are outside the supported range of -1.0 to 1.0 "
                f"(peak {peak:.3f}); out-of-range audio is rejected, never clipped"]
    problems = []
    dur = len(x) / sr
    if dur < MIN_SPEECH_SEC:
        problems.append(f"speech is only {dur:.2f}s long")
    expected = max(n_words, 1) / WORDS_PER_SEC_NOMINAL / max(speed, 0.1)
    ratio = dur / expected
    if ratio < 0.35 or ratio > 3.0:
        problems.append(f"speech length {dur:.1f}s is implausible for {n_words} words "
                        f"(expected about {expected:.1f}s)")
    if rms_dbfs(x) < SILENCE_RMS_DBFS:
        problems.append("audio is silent")
    return problems
