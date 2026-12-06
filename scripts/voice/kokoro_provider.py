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

        try:
            generator = self._pipeline(
                text,
                voice=voice,
                speed=speed,
            )

            for item in generator:
                if not isinstance(item, (tuple, list)) or len(item) != 3:
                    raise VoiceError(
                        "Unexpected Kokoro output format; "
                        "expected (graphemes, phonemes, audio)"
                    )

                graphemes, phonemes, audio = item

                if audio is None:
                    continue

                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()

                raw = np.asarray(audio)

                if not np.issubdtype(raw.dtype, np.floating):
                    raise VoiceError(
                        f"Kokoro returned {raw.dtype} audio; "
                        "expected floating-point samples"
                    )

                if raw.ndim != 1:
                    raise VoiceError(
                        f"Kokoro returned audio with unsupported shape "
                        f"{raw.shape}; expected one-dimensional mono samples"
                    )

                chunks.append(raw.astype(np.float32, copy=False))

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
            words=[],
        )
