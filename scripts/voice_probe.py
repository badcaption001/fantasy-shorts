
#!/usr/bin/env python3
"""Voice audition (Step 1): speak the opening of one story with several Kokoro voices.

Free and local: no API key, no paid service, no Cloudflare neurons, no ledger.
Output goes to out/voice_probe/ (WAV files + voice_probe_manifest.json).

Usage: python scripts/voice_probe.py --story-index 1 --speed 0.95
"""

import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
import wave
from importlib import metadata

SAMPLE_RATE = 24000
OUT_DIR = os.path.join("out", "voice_probe")

# Voice name, language code: "a" = American English, "b" = British English
VOICES = [
    ("bm_george", "b"),
    ("bm_lewis", "b"),
    ("am_michael", "a"),
    ("am_adam", "a"),
    ("bf_emma", "b"),
    ("af_heart", "a"),
]

FALLBACK_TEXT = (
    "The moon rose over Valdrath, and every shadow in the city began to "
    "whisper. Nobody remembered who had opened the sealed gate."
)


def pick_text(stories_path, story_index, scenes=2):
    """Narration of the first scenes. Falls back to a sample."""
    try:
        with open(stories_path, encoding="utf-8") as f:
            story = json.load(f)["stories"][story_index - 1]

        text = " ".join(
            s["narration"] for s in story["scenes"][:scenes]
        ).strip()

        if text:
            return text, f"story {story_index}: {story.get('title', '?')}"

    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass

    return (
        FALLBACK_TEXT,
        "built-in sample sentence (data/stories.json was not readable)"
    )


def write_wav(path, audio):
    """Save float audio (-1..1) as 16-bit mono WAV."""
    import numpy as np

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")

    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())

    return len(pcm) / SAMPLE_RATE


def speak(pipeline, voice, text, speed):
    """Run Kokoro once. Returns audio array and word tokens."""
    import numpy as np

    chunks = []
    tokens = []

    for result in pipeline(text, voice=voice, speed=speed):
        if result.audio is None:
            continue

        chunks.append(result.audio.detach().cpu().numpy())
        tokens.extend(result.tokens or [])

    if not chunks:
        raise RuntimeError("Kokoro produced no audio")

    return np.concatenate(chunks), tokens


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kokoro voice audition")

    ap.add_argument("--stories", default="data/stories.json")
    ap.add_argument("--story-index", type=int, default=1)
    ap.add_argument("--speed", type=float, default=0.95)

    args = ap.parse_args(argv)

    if not 1 <= args.story_index <= 3:
        ap.error("--story-index must be 1, 2 or 3")

    if not 0.6 <= args.speed <= 1.3:
        ap.error("--speed must be between 0.6 and 1.3")

    text, source = pick_text(args.stories, args.story_index)

    print(f"Text source: {source}")
    print(f"Words: {len(text.split())} | speed: {args.speed}")

    os.makedirs(OUT_DIR, exist_ok=True)

    try:
        from kokoro import KPipeline
    except Exception as e:
        print(
            f"ERROR: Kokoro could not be imported "
            f"({type(e).__name__}: {e})"
        )
        return 1

    try:
        version = metadata.version("kokoro")
    except metadata.PackageNotFoundError:
        version = "unknown"

    pipelines = {}
    load_seconds = {}
    rows = []
    sample_tokens = None

    for voice, lang in VOICES:
        row = {
            "voice": voice,
            "lang_code": lang,
            "status": "failed"
        }
        rows.append(row)

        try:
            if lang not in pipelines:
                t = time.time()
                pipelines[lang] = KPipeline(lang_code=lang)
                load_seconds[lang] = round(time.time() - t, 2)

            t = time.time()
            audio, tokens = speak(
                pipelines[lang], voice, text, args.speed
            )
            synth = time.time() - t

            wav = os.path.join(OUT_DIR, f"{voice}.wav")
            dur = write_wav(wav, audio)

            has_ts = any(
                getattr(tok, "start_ts", None) is not None
                for tok in tokens
            )

            row.update(
                status="ok",
                wav=os.path.basename(wav),
                duration_sec=round(dur, 2),
                synth_sec=round(synth, 2),
                rtf=round(synth / dur, 3) if dur else None,
                word_timestamps=has_ts
            )

            if has_ts and sample_tokens is None:
                sample_tokens = [
                    (
                        tok.text,
                        round(tok.start_ts, 2),
                        round(tok.end_ts, 2)
                    )
                    for tok in tokens
                    if getattr(tok, "start_ts", None) is not None
                    and getattr(tok, "end_ts", None) is not None
                ][:10]

        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:150]}"
            print(f"  {voice}: FAILED ({row['error']})")

    manifest = {
        "created_utc": dt.datetime.now(
            dt.timezone.utc
        ).isoformat(timespec="seconds"),
        "kokoro_version": version,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "model_load_seconds": load_seconds,
        "text_source": source,
        "text": text,
        "speed": args.speed,
        "sample_rate": SAMPLE_RATE,
        "voices": rows,
        "word_timestamp_sample": sample_tokens
    }

    manifest_path = os.path.join(
        OUT_DIR, "voice_probe_manifest.json"
    )

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    lines = [
        f"{'voice':<11}{'audio s':>9}{'synth s':>9}"
        f"{'RTF':>8}  word timestamps"
    ]

    for r in rows:
        if r["status"] == "ok":
            lines.append(
                f"{r['voice']:<11}"
                f"{r['duration_sec']:>9}"
                f"{r['synth_sec']:>9}"
                f"{r['rtf']:>8}  "
                f"{'yes' if r['word_timestamps'] else 'no'}"
            )
        else:
            lines.append(f"{r['voice']:<11}  FAILED")

    print(
        f"\nKokoro {version} | Python {manifest['python']} "
        f"| CPUs {manifest['cpu_count']} "
        f"| model load {load_seconds}s"
    )

    print("\n".join(lines))

    if sample_tokens:
        print("Word timing sample:", sample_tokens[:5])

    summ = os.environ.get("GITHUB_STEP_SUMMARY")

    if summ:
        with open(summ, "a", encoding="utf-8") as f:
            f.write(
                "### Voice audition\n```\n"
                + "\n".join(lines)
                + "\n```\n"
            )

    ok = sum(r["status"] == "ok" for r in rows)

    print(f"\n{ok}/{len(rows)} voices produced audio.")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
