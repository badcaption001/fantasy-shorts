
#!/usr/bin/env python3
"""Generate narration audio for every scene of the stories in data/stories.json.

Free and local: Kokoro-82M on the GitHub runner. No API key, no paid service,
no Cloudflare neurons, no ledger, no publishing.

Usage:
  python scripts/generate_voice.py --story all --speed 0.95
  python scripts/generate_voice.py --story 1 --max-scenes 2
  python scripts/generate_voice.py --selftest

SAFETY: this program only ever CREATES files. It never deletes, renames or overwrites
anything. Every run writes into a brand-new folder; if that folder (or any file in it)
already exists, the run stops with a clear message.

ONE narrator per story. If am_michael fails on any piece, his folder is KEPT (marked
"abandoned" in the manifest) and the whole story is redone with am_adam in a separate
folder. The manifest's "selected" block names the one folder the video step must read.
"""

import argparse
import datetime as dt
import json
import logging
import math
import os
import platform
import re
import signal
import sys
import time
import uuid

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from voice import audio_utils as au  # noqa: E402
from voice.base import SynthResult, VoiceError, VoiceProvider  # noqa: E402
from voice.kokoro_provider import KokoroProvider  # noqa: E402


PRIMARY_VOICE = "am_michael"
FALLBACK_VOICE = "am_adam"
ATTEMPTS_PER_VOICE = 2

OUT_ROOT = os.path.join("out", "audio")

TARGET_MIN_SEC = 30.0
TARGET_MAX_SEC = 60.0

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")

MANIFEST_NAME = "audio_manifest.json"
SCHEMA_VERSION = 1

OUTPUT_POLICY = "create-only: no file is ever deleted, renamed or overwritten"

log = logging.getLogger("voice")


# ----------------------------------------------------------------- run id ----

def make_run_id(now=None, environ=None):
    """Unique, colon-free folder name: time + GitHub run number + 4 random characters."""
    now = now or dt.datetime.now(dt.timezone.utc)
    env = os.environ if environ is None else environ

    gh = re.sub(r"[^0-9]", "", env.get("GITHUB_RUN_ID", "")) or "local"
    attempt = re.sub(r"[^0-9]", "", env.get("GITHUB_RUN_ATTEMPT", "")) or "1"

    return f"{now:%Y%m%dT%H%M%SZ}-gh{gh}-{attempt}-{uuid.uuid4().hex[:4]}"


# ------------------------------------------------------------ story input ----

def load_stories(path):
    """Load and validate the top-level stories collection."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    stories = data.get("stories") if isinstance(data, dict) else None

    if not isinstance(stories, list) or not stories:
        raise ValueError("stories file has no 'stories' list")

    return stories


def select_stories(stories, which):
    """Select all stories or one story by its 1-based position."""
    if which == "all":
        return list(enumerate(stories, 1))

    idx = int(which)

    if not 1 <= idx <= len(stories):
        raise ValueError(
            f"story {idx} does not exist (file has {len(stories)})"
        )

    return [(idx, stories[idx - 1])]


def plan_items(story, max_scenes=0):
    """Ordered narration pieces: every scene, then the closing call to action."""
    sid = story.get("id") if isinstance(story, dict) else None

    if (
        not isinstance(sid, str)
        or sid in {".", ".."}
        or not SAFE_ID.fullmatch(sid)
    ):
        raise ValueError(
            f"story id {sid!r} is missing or unsafe for a folder name"
        )

    scenes = story.get("scenes")

    if not isinstance(scenes, list) or not scenes:
        raise ValueError("story has no scenes")

    if max_scenes > 0:
        scenes = scenes[:max_scenes]

    items = []
    used_scene_numbers = set()

    for pos, sc in enumerate(scenes, 1):
        text = (
            str(sc.get("narration", "")).strip()
            if isinstance(sc, dict)
            else ""
        )

        if not text:
            raise ValueError(f"scene {pos} has no narration text")

        raw_scene = sc.get("scene", pos)

        # Boolean values must not be accepted as scene numbers.
        if isinstance(raw_scene, bool):
            raise ValueError(
                f"scene {pos} has an invalid Boolean scene number"
            )

        n = (
            raw_scene
            if isinstance(raw_scene, int) and raw_scene > 0
            else pos
        )

        # Prevent two scenes from targeting the same WAV filename.
        if n in used_scene_numbers:
            raise ValueError(f"duplicate scene number {n}")

        used_scene_numbers.add(n)

        items.append({
            "kind": "scene",
            "scene": n,
            "text": text,
            "filename": f"scene_{n:02d}.wav",
        })

    cta = str(story.get("cta", "")).strip()

    if cta:
        items.append({
            "kind": "cta",
            "scene": None,
            "text": cta,
            "filename": "cta.wav",
        })

    return sid, items


# ------------------------------------------- narration vs full_narration ----

def check_narration(story, items, partial):
    """WARNING-ONLY comparison of what we will speak with full_narration.

    Both sides are reduced to plain lower-case words. Punctuation, quotes,
    dashes, emoji, spacing and capitals are ignored.

    A warning appears only if fewer than 90% of the words line up.
    This never blocks audio and never triggers the fallback voice.
    """
    result = {
        "status": "skipped",
        "similarity": None,
        "compared_with": None,
        "detail": None,
        "sample_differences": [],
    }

    try:
        full = story.get("full_narration")

        if partial:
            result["detail"] = (
                "partial run (--max-scenes): comparison skipped"
            )

        elif not isinstance(full, str) or not full.strip():
            result["detail"] = (
                "story has no full_narration text: comparison skipped"
            )

        else:
            scenes = [
                item["text"]
                for item in items
                if item["kind"] == "scene"
            ]

            cta = [
                item["text"]
                for item in items
                if item["kind"] == "cta"
            ]

            target = au.tokenize_for_compare(full)

            best = None

            for label, parts in (
                ("scenes+cta", scenes + cta),
                ("scenes", scenes),
            ):
                ratio, diffs = au.compare_tokens(
                    au.tokenize_for_compare(" ".join(parts)),
                    target,
                )

                if best is None or ratio > best[0]:
                    best = (ratio, diffs, label)

            ratio, diffs, label = best

            result.update(
                similarity=round(ratio, 3),
                compared_with=label,
                status=(
                    "match"
                    if ratio >= au.NARRATION_MATCH_THRESHOLD
                    else "differs"
                ),
                sample_differences=diffs if ratio < 1.0 else [],
            )

            if result["status"] == "differs":
                result["detail"] = (
                    "scene narration and full_narration share only "
                    f"{ratio:.0%} of their words"
                )

    except Exception as e:  # noqa: BLE001
        # A comparison problem must never stop narration.
        result.update(
            status="skipped",
            detail=f"comparison skipped ({type(e).__name__})",
        )

    return result


# -------------------------------------------------------- one piece of audio ----

def clean_words(words, speech_sec):
    """Keep Kokoro's word timings only if they look sane.

    Returns (words, status).
    """
    if not isinstance(words, (list, tuple)):
        return [], "invalid"

    if not words:
        return [], "unavailable"

    if (
        isinstance(speech_sec, bool)
        or not isinstance(
            speech_sec,
            (int, float, np.integer, np.floating),
        )
        or not math.isfinite(float(speech_sec))
        or speech_sec <= 0
    ):
        return [], "invalid"

    shifted = []
    last_start = -1.0
    last_end = -1.0

    for word in words:
        if not isinstance(word, dict):
            return [], "invalid"

        text = word.get("text")
        start = word.get("start")
        end = word.get("end")

        if not isinstance(text, str) or not text.strip():
            return [], "invalid"

        if (
            isinstance(start, (bool, np.bool_))
            or isinstance(end, (bool, np.bool_))
            or not isinstance(
                start,
                (int, float, np.integer, np.floating),
            )
            or not isinstance(
                end,
                (int, float, np.integer, np.floating),
            )
        ):
            return [], "invalid"

        start = float(start)
        end = float(end)

        if not math.isfinite(start) or not math.isfinite(end):
            return [], "invalid"

        if start < 0 or end < start:
            return [], "invalid"

        if (
            start < last_start - 1e-6
            or end < last_end - 1e-6
        ):
            return [], "invalid"

        if end > speech_sec + 0.75:
            return [], "invalid"

        shifted.append({
            "text": text,
            "start": round(start + au.LEAD_SILENCE_SEC, 3),
            "end": round(end + au.LEAD_SILENCE_SEC, 3),
        })

        last_start = start
        last_end = end

    return shifted, "kokoro"


def synthesize_item(provider, voice, item, speed, voice_dir):
    """Make one WAV. Synthesize and validate in memory, then write once."""
    rec = {
        "kind": item["kind"],
        "scene": item["scene"],
        "text": item["text"],
        "voice": voice,
        "audio_file": item["filename"],
        "status": "failed",
        "attempts": 0,
        "errors": [],
    }

    n_words = len(item["text"].split())
    good = None

    for attempt in range(1, ATTEMPTS_PER_VOICE + 1):
        rec["attempts"] = attempt

        text = (
            au.prepare_text(item["text"])
            if attempt == 1
            else au.simplify_text(item["text"])
        )

        try:
            # Generate audio first.
            res = provider.synthesize(text, voice, speed)

            # Validate the provider's return type.
            if not isinstance(res, SynthResult):
                raise VoiceError(
                    f"provider returned {type(res).__name__}, "
                    "expected SynthResult"
                )

            # Validate sample rate and audio.
            au.check_sample_rate(res.sample_rate)

            problems = au.validate_samples(
                res.audio,
                n_words,
                speed,
                sr=res.sample_rate,
            )

            if problems:
                raise VoiceError("; ".join(problems))

            good = (
                np.asarray(res.audio, dtype=np.float32),
                res,
            )
            break

        except Exception as e:  # noqa: BLE001
            msg = (
                f"attempt {attempt}: {type(e).__name__}: "
                f"{str(e)[:160]}"
            )

            rec["errors"].append(msg)

            log.warning(
                "%s %s -> %s",
                voice,
                item["filename"],
                msg,
            )

    if good is None:
        return rec

    audio, res = good

    speech_sec = len(audio) / au.SAMPLE_RATE
    path = os.path.join(voice_dir, item["filename"])

    try:
        norm, gain_db = au.normalise(audio)

        tail = (
            au.CTA_TAIL_SILENCE_SEC
            if item["kind"] == "cta"
            else au.TAIL_SILENCE_SEC
        )

        padded = au.pad(
            norm,
            au.LEAD_SILENCE_SEC,
            tail,
        )

        au.write_wav_new(path, padded)

    except au.OutputExistsError:
        raise

    except au.InvalidAudioError as e:
        rec["errors"].append(
            f"audio rejected before writing: {str(e)[:160]}"
        )
        return rec

    except OSError as e:
        rec["errors"].append(
            f"could not write file: {type(e).__name__}: {str(e)[:120]}"
        )
        return rec

    try:
        info = au.read_wav_info(path)

    except Exception as e:  # noqa: BLE001
        rec["errors"].append(
            f"written file is unreadable: {type(e).__name__}"
        )
        return rec

    if (
        (
            info["rate"],
            info["channels"],
            info["sampwidth"],
        )
        != (au.SAMPLE_RATE, 1, 2)
        or info["frames"] != len(padded)
    ):
        rec["errors"].append(
            f"written file failed verification: {info}"
        )
        return rec

    words, word_status = clean_words(
        res.words,
        speech_sec,
    )

    rec.update(
        status="ok",
        duration_sec=round(info["duration_sec"], 3),
        speech_sec=round(speech_sec, 3),
        sample_rate=info["rate"],
        channels=1,
        bit_depth=16,
        gain_db=round(gain_db, 2),
        rms_dbfs=round(au.rms_dbfs(norm), 1),
        peak_dbfs=round(au.peak_dbfs(norm), 1),
        word_timing=word_status,
        words=words,
    )

    return rec


def render_story(provider, voice, items, speed, voice_dir, sink):
    """Render all pieces with ONE voice into ONE folder.

    Records go into sink as they finish. Stops at the first failure.
    Returns True if every piece succeeded.
    """
    for pos, item in enumerate(items):
        rec = synthesize_item(
            provider,
            voice,
            item,
            speed,
            voice_dir,
        )

        sink.append(rec)

        if rec["status"] != "ok":
            # Record remaining pieces as skipped.
            for rest in items[pos + 1:]:
                sink.append({
                    "kind": rest["kind"],
                    "scene": rest["scene"],
                    "text": rest["text"],
                    "voice": voice,
                    "audio_file": rest["filename"],
                    "status": "skipped",
                    "attempts": 0,
                    "errors": [],
                })

            return False

        log.info(
            "%s %s ok (%.2fs)",
            voice,
            item["filename"],
            rec["duration_sec"],
        )

    return True


# -------------------------------------------------------------- story record ----

def new_record(index, story):
    title = (
        story.get("title", "?")
        if isinstance(story, dict)
        else "?"
    )

    return {
        "story_index": index,
        "story_id": None,
        "title": str(title),
        "status": "in_progress",
        "selected": None,
        "fallback_used": False,
        "primary_failure": None,
        "attempts": [],
        "narration_check": None,
        "total_duration_sec": None,
        "total_speech_sec": None,
        "within_30_60_seconds": None,
        "warnings": [],
        "error": None,
    }


def selected_audio(record):
    """Return the selected voice folder only for a completed story.

    Failed, interrupted or aborted stories return None.
    Abandoned folders are never listed as selected audio.
    """
    if (
        not isinstance(record, dict)
        or record.get("status") != "ok"
        or not record.get("selected")
    ):
        return None

    return record["selected"]


# ------------------------------------------------------------- process story ----

def process_story(
    provider,
    index,
    story,
    speed,
    run_dir,
    max_scenes,
    sink,
):
    """Narrate one story. Files that were written are always kept."""
    record = new_record(index, story)
    sink.append(record)

    story_dir = None

    try:
        try:
            sid, items = plan_items(story, max_scenes)

        except ValueError as e:
            record.update(
                status="failed",
                error=f"invalid story: {e}",
            )

            log.error(
                "story %s: %s",
                index,
                record["error"],
            )

            return record

        record["story_id"] = sid
        story_dir = os.path.join(run_dir, sid)

        try:
            au.make_new_dir(story_dir)

        except au.OutputExistsError:
            story_dir = None

            record.update(
                status="failed",
                error=(
                    f"story id {sid!r} was already used in this run; "
                    "not overwriting anything"
                ),
            )

            log.error(
                "story %s: %s",
                index,
                record["error"],
            )

            return record

        record["narration_check"] = check_narration(
            story,
            items,
            partial=max_scenes > 0,
        )

        nc = record["narration_check"]

        if nc["status"] == "differs":
            record["warnings"].append(
                f"narration check: {nc['detail']} "
                f"(e.g. {'; '.join(nc['sample_differences'][:2])})"
            )

        # Try the primary voice first, then the fallback voice.
        for voice in (PRIMARY_VOICE, FALLBACK_VOICE):
            voice_dir = os.path.join(story_dir, voice)

            # A new folder per voice: voices never mix.
            au.make_new_dir(voice_dir)

            attempt = {
                "voice": voice,
                "audio_dir": voice,
                "status": "in_progress",
                "error": None,
                "items": [],
            }

            record["attempts"].append(attempt)

            log.info(
                "story %s (%s): narrating %d pieces with %s",
                index,
                sid,
                len(items),
                voice,
            )

            success = render_story(
                provider,
                voice,
                items,
                speed,
                voice_dir,
                attempt["items"],
            )

            if success:
                attempt["status"] = "selected"

                record["selected"] = {
                    "voice": voice,
                    "audio_dir": voice,
                    "audio_dir_from_run": f"{sid}/{voice}",
                    "files": [
                        item["audio_file"]
                        for item in attempt["items"]
                    ],
                }

                record.update(
                    status="ok",
                    fallback_used=(voice != PRIMARY_VOICE),
                )

                break

            # Find the first failed item.
            bad = next(
                item
                for item in attempt["items"]
                if item["status"] == "failed"
            )

            # Keep the files, but the video step must ignore this folder.
            attempt["status"] = "abandoned"

            attempt["error"] = (
                f"{bad['audio_file']}: "
                f"{bad['errors'][-1] if bad['errors'] else 'unknown'}"
            )

            if voice == PRIMARY_VOICE:
                record["primary_failure"] = attempt["error"]

                log.warning(
                    "story %s: %s failed (%s); keeping its files and "
                    "redoing the whole story with %s in a separate folder",
                    index,
                    voice,
                    attempt["error"],
                    FALLBACK_VOICE,
                )

            else:
                record.update(
                    status="failed",
                    error=f"both voices failed. Last: {attempt['error']}",
                )

                log.error(
                    "story %s: %s",
                    index,
                    record["error"],
                )

        # IMPORTANT: this block runs AFTER the voice-selection loop.
        if record["status"] == "ok":
            chosen = next(
                attempt
                for attempt in record["attempts"]
                if attempt["status"] == "selected"
            )

            total = sum(
                item["duration_sec"]
                for item in chosen["items"]
            )

            record["total_duration_sec"] = round(total, 2)

            record["total_speech_sec"] = round(
                sum(
                    item["speech_sec"]
                    for item in chosen["items"]
                ),
                2,
            )

            record["within_30_60_seconds"] = (
                TARGET_MIN_SEC <= total <= TARGET_MAX_SEC
            )

            if not record["within_30_60_seconds"]:
                record["warnings"].append(
                    f"total narration is {total:.1f}s, outside the "
                    f"{TARGET_MIN_SEC:.0f}-{TARGET_MAX_SEC:.0f}s target"
                )

            if not any(
                item["kind"] == "cta"
                for item in items
            ):
                record["warnings"].append(
                    "story has no cta text, so no cta.wav was made"
                )

        for warning in record["warnings"]:
            log.warning(
                "story %s: %s",
                index,
                warning,
            )

        return record

    except BaseException as e:
        # Interruption or a safety stop: record it, keep every file.
        interrupted = isinstance(
            e,
            (KeyboardInterrupt, SystemExit),
        )

        record["status"] = (
            "interrupted"
            if interrupted
            else "aborted"
        )

        record["error"] = (
            f"{type(e).__name__}: {str(e)[:200]}"
        )

        for attempt in record["attempts"]:
            if attempt["status"] == "in_progress":
                attempt["status"] = record["status"]

        raise

    finally:
        if story_dir is not None:
            try:
                au.write_json_new(
                    os.path.join(story_dir, MANIFEST_NAME),
                    record,
                )

            except Exception as werr:  # noqa: BLE001
                log.error(
                    "could not write the story manifest (%s); "
                    "nothing was overwritten",
                    type(werr).__name__,
                )


# ------------------------------------------------------------------ run ----

def run(args, provider):
    """Returns (exit_code, run_manifest_or_None).

    Exit 0: all stories ok
    Exit 1: some story failed or an unexpected error occurred
    Exit 2: stopped before or for safety reasons
    """
    try:
        stories = load_stories(args.stories)
        chosen = select_stories(stories, args.story)

    except (OSError, ValueError, json.JSONDecodeError) as e:
        log.error(
            "cannot read stories: %s",
            e,
        )
        return 2, None

    try:
        provider.load()

    except VoiceError as e:
        log.error(
            "voice engine unavailable: %s",
            e,
        )
        return 2, None

    except Exception as e:  # noqa: BLE001
        log.error(
            "could not initialize voice engine (%s): %s",
            type(e).__name__,
            str(e)[:200],
        )
        return 2, None

    run_id = args.run_id or make_run_id()
    run_dir = os.path.join(args.out, run_id)

    try:
        au.ensure_root(args.out)

    except OSError as e:
        log.error(
            "could not create output root (%s): %s",
            type(e).__name__,
            str(e)[:200],
        )
        return 2, None

    try:
        au.make_new_dir(run_dir)

    except au.OutputExistsError:
        log.error(
            "run folder %s already exists. Refusing to reuse it; "
            "nothing was written. Start a new run instead.",
            run_dir,
        )
        return 2, None

    except OSError as e:
        log.error(
            "could not create run folder (%s): %s",
            type(e).__name__,
            str(e)[:200],
        )
        return 2, None

    log.info(
        "run folder: %s",
        run_dir,
    )

    started = time.time()

    results = []
    status = "complete"
    code = 0
    manifest = None

    try:
        for index, story in chosen:
            process_story(
                provider,
                index,
                story,
                args.speed,
                run_dir,
                args.max_scenes,
                results,
            )

    except au.OutputExistsError as e:
        status = "aborted"
        code = 2

        log.error(
            "STOPPED SAFELY: %s. Everything written so far was kept.",
            e,
        )

    except KeyboardInterrupt:
        status = "interrupted"

        log.error(
            "interrupted. Everything written so far was kept."
        )

        raise

    except Exception as e:  # noqa: BLE001
        status = "aborted"
        code = 1

        log.exception(
            "unexpected error (%s). Everything written so far was kept.",
            type(e).__name__,
        )

    finally:
        ok = sum(
            record["status"] == "ok"
            for record in results
        )

        if status == "complete" and ok != len(chosen):
            status = "partial"

        # Protect manifest creation if provider.describe() fails.
        try:
            provider_info = provider.describe()

            if not isinstance(provider_info, dict):
                provider_info = {
                    "provider": type(provider).__name__,
                    "description_error": (
                        "describe() did not return a dictionary"
                    ),
                }

        except Exception as e:  # noqa: BLE001
            provider_info = {
                "provider": type(provider).__name__,
                "description_error": type(e).__name__,
            }

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "output_policy": OUTPUT_POLICY,
            "status": status,
            "created_utc": dt.datetime.now(
                dt.timezone.utc
            ).isoformat(timespec="seconds"),
            "provider": provider_info,
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "sample_rate": au.SAMPLE_RATE,
            "speed": args.speed,
            "primary_voice": PRIMARY_VOICE,
            "fallback_voice": FALLBACK_VOICE,
            "elapsed_sec": round(
                time.time() - started,
                1,
            ),
            "summary": {
                "stories_requested": len(chosen),
                "stories_ok": ok,
                "stories_not_ok": len(chosen) - ok,
            },
            "stories": results,
        }

        try:
            au.write_json_new(
                os.path.join(run_dir, MANIFEST_NAME),
                manifest,
            )

        except Exception as werr:  # noqa: BLE001
            log.error(
                "could not write the run manifest (%s)",
                type(werr).__name__,
            )

    print_summary(manifest)

    if code == 0 and manifest["summary"]["stories_not_ok"]:
        code = 1

    log.info(
        "run %s finished: %s, %d/%d stories ok",
        run_id,
        status,
        ok,
        len(chosen),
    )

    return code, manifest


# -------------------------------------------------------------- summary ----

def print_summary(manifest):
    lines = [
        f"{'story':<7}{'status':<12}{'voice':<12}{'seconds':>8}  title"
    ]

    for record in manifest["stories"]:
        voice = (
            record["selected"] or {}
        ).get("voice")

        lines.append(
            f"{record['story_index']:<7}"
            f"{record['status']:<12}"
            f"{str(voice):<12}"
            f"{str(record['total_duration_sec']):>8}  "
            f"{record['title']}"
            f"{'  (fallback voice)' if record['fallback_used'] else ''}"
        )

    print("\n" + "\n".join(lines))


# ------------------------------------------------------------- selftest ----

class _ToneProvider(VoiceProvider):
    """Stand-in voice for the offline self-test: a quiet tone per word."""

    name = "tone"

    def load(self):
        """No model loading is required for the offline test provider."""
        return

    def describe(self):
        """Return metadata for the offline test provider."""
        return {
            "provider": self.name,
            "mode": "offline-selftest",
        }

    def synthesize(self, text, voice, speed):
        n = max(len(text.split()), 1)

        t = np.linspace(
            0,
            n / 2.45 / speed,
            int(24000 * n / 2.45 / speed),
            dtype=np.float32,
        )

        return SynthResult(
            0.05 * np.sin(
                2 * np.pi
                * (220 if voice == PRIMARY_VOICE else 330)
                * t
            ),
            24000,
            [],
        )


def selftest():
    """Offline checks using a synthetic tone; no Kokoro or network required."""
    import tempfile

    assert (
        au.prepare_text("Run \u2014 now\u2026 \U0001F525")
        == "Run, now..."
    )

    assert (
        au.simplify_text("Caf\u00e9 \u201cok\u201d")
        == "Cafe ok."
    )

    x = (
        0.05
        * np.sin(np.linspace(0, 2000, 24000))
    ).astype(np.float32)

    y, gain = au.normalise(x)

    assert (
        abs(au.speech_rms_dbfs(y) - au.TARGET_RMS_DBFS) < 0.5
        and au.peak_dbfs(y) <= -0.99
    )

    assert au.validate_samples(
        np.zeros(48000, np.float32),
        3,
        1.0,
    )

    assert (
        au.compare_tokens(
            au.tokenize_for_compare("The Moon, rose!"),
            au.tokenize_for_compare("the moon rose"),
        )[0]
        == 1.0
    )

    d = tempfile.mkdtemp()

    story = {
        "id": "selftest-s1",
        "title": "T",
        "cta": "Follow for more tales tonight.",
        "scenes": [
            {
                "scene": i,
                "narration": (
                    "The moon rose over the silent city tonight "
                    "and the old gate began to glow."
                ),
            }
            for i in (1, 2, 3)
        ],
    }

    stories_file = os.path.join(d, "stories.json")

    au.write_json_new(
        stories_file,
        {"stories": [story]},
    )

    args = parse_args([
        "--stories",
        stories_file,
        "--out",
        os.path.join(d, "audio"),
        "--run-id",
        "selftest-run",
    ])

    code, manifest = run(
        args,
        _ToneProvider(),
    )

    story_record = manifest["stories"][0]

    assert (
        code == 0
        and story_record["status"] == "ok"
        and story_record["selected"]["voice"] == PRIMARY_VOICE
    )

    wav = os.path.join(
        d,
        "audio",
        "selftest-run",
        "selftest-s1",
        "am_michael",
        "scene_01.wav",
    )

    info = au.read_wav_info(wav)

    assert (
        info["rate"] == 24000
        and info["channels"] == 1
        and info["sampwidth"] == 2
    )

    # Reusing the same run ID must be refused.
    code2, manifest2 = run(
        args,
        _ToneProvider(),
    )

    assert code2 == 2 and manifest2 is None

    print(
        "selftest OK (no Kokoro, no network, "
        "create-only protection verified)"
    )

    return 0


# ----------------------------------------------------------------- arguments ----

def parse_args(argv):
    ap = argparse.ArgumentParser(
        description=(
            "Kokoro narration generator "
            "(free, local, create-only)"
        )
    )

    ap.add_argument(
        "--stories",
        default="data/stories.json",
    )

    ap.add_argument(
        "--story",
        default="all",
        help="all, or a story number such as 1",
    )

    ap.add_argument(
        "--speed",
        type=float,
        default=0.95,
    )

    ap.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="0 = every scene",
    )

    ap.add_argument(
        "--out",
        default=OUT_ROOT,
    )

    ap.add_argument(
        "--run-id",
        default=None,
        help="normally automatic",
    )

    ap.add_argument(
        "--selftest",
        action="store_true",
    )

    args = ap.parse_args(argv)

    if args.story != "all" and not (
        args.story.isdigit()
        and int(args.story) >= 1
    ):
        ap.error(
            "--story must be 'all' or a number like 1"
        )

    if (
        not math.isfinite(args.speed)
        or not 0.6 <= args.speed <= 1.3
    ):
        ap.error(
            "--speed must be between 0.6 and 1.3"
        )

    if args.max_scenes < 0:
        ap.error(
            "--max-scenes cannot be negative"
        )

    if (
        args.run_id is not None
        and (
            args.run_id in {".", ".."}
            or not SAFE_ID.fullmatch(args.run_id)
        )
    ):
        ap.error(
            "--run-id may only contain letters, digits, "
            "dot, dash and underscore, and cannot be '.' or '..'"
        )

    return args


# -------------------------------------------------------------------- main ----

def _on_terminate(signum, frame):
    raise KeyboardInterrupt("terminated by signal")


def main(argv=None):
    args = parse_args(
        argv if argv is not None else sys.argv[1:]
    )

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.selftest:
        return selftest()

    signal.signal(
        signal.SIGTERM,
        _on_terminate,
    )

    try:
        code, _ = run(
            args,
            KokoroProvider(lang_code="a"),
        )

    except KeyboardInterrupt:
        return 130

    return code


if __name__ == "__main__":
    sys.exit(main())
