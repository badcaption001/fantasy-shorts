
"""Kokoro-82M provider (free, open source, runs on CPU). Output: 24 kHz mono."""

from importlib import metadata

import numpy as np

from .base import SynthResult, VoiceError, VoiceProvider


class KokoroProvider(VoiceProvider):
    name = "kokoro"
    sample_rate = 24000

    def __init__(self, lang_code="a"):
        self.lang_code = lang_code
        self._pipeline = None

    def load(self):
        if self._pipeline is not None:
            return

        try:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code=self.lang_code)
        except Exception as e:
            raise VoiceError(
                f"Kokoro could not be loaded "
                f"({type(e).__name__}: {e})"
            ) from e

    def describe(self):
        try:
            version = metadata.version("kokoro")
        except metadata.PackageNotFoundError:
            version = "unknown"

        return {
            "provider": self.name,
            "kokoro_version": version,
            "lang_code": self.lang_code,
        }

    def synthesize(self, text, voice, speed):
        self.load()

        chunks = []
        words = []
        offset = 0.0

        try:
            for result in self._pipeline(
                text,
                voice=voice,
                speed=speed,
            ):
                if result.audio is None:
                    continue

                raw = result.audio.detach().cpu().numpy()

                if not np.issubdtype(raw.dtype, np.floating):
                    raise VoiceError(
                        f"Kokoro returned {raw.dtype} audio; "
                        "expected floating-point samples"
                    )

                arr = np.asarray(raw, dtype=np.float32)

                if arr.ndim != 1:
                    raise VoiceError(
                        f"Kokoro returned audio with unsupported shape "
                        f"{arr.shape}; expected one-dimensional mono samples"
                    )

                for tok in (result.tokens or []):
                    start = getattr(tok, "start_ts", None)
                    end = getattr(tok, "end_ts", None)
                    word = str(getattr(tok, "text", "")).strip()

                    if start is None or end is None or not word:
                        continue

                    words.append({
                        "text": word,
                        "start": round(offset + float(start), 3),
                        "end": round(offset + float(end), 3),
                    })

                chunks.append(arr)
                offset += len(arr) / self.sample_rate

        except VoiceError:
            raise
        except Exception as e:
            raise VoiceError(
                f"Kokoro synthesis failed "
                f"({type(e).__name__}: {e})"
            ) from e

        if not chunks:
            raise VoiceError("Kokoro produced no audio")

        return SynthResult(
            audio=np.concatenate(chunks),
            sample_rate=self.sample_rate,
            words=words,
        )
