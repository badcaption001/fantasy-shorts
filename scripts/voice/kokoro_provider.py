"""Kokoro-82M provider (free, open source, runs on CPU). Output: 24 kHz mono."""
from importlib import metadata

import numpy as np

from .base import SynthResult, VoiceError, VoiceProvider


class KokoroProvider(VoiceProvider):
    name = "kokoro"
    sample_rate = 24000

    def __init__(self, lang_code="a"):      # "a" = American English (am_michael, am_adam)
        self.lang_code = lang_code
        self._pipeline = None

    def load(self):
        if self._pipeline is not None:
            return
        try:
            from kokoro import KPipeline
        except Exception as e:  # noqa: BLE001
            raise VoiceError(f"Kokoro is not installed ({type(e).__name__}: {e})")
        self._pipeline = KPipeline(lang_code=self.lang_code)

    def describe(self):
        try:
            version = metadata.version("kokoro")
        except metadata.PackageNotFoundError:
            version = "unknown"
        return {"provider": self.name, "kokoro_version": version, "lang_code": self.lang_code}

    def synthesize(self, text, voice, speed):
        self.load()
        chunks, words, offset = [], [], 0.0
        for result in self._pipeline(text, voice=voice, speed=speed):
            if result.audio is None:
                continue
            raw = result.audio.detach().cpu().numpy()
            if not np.issubdtype(raw.dtype, np.floating):      # never turn integer audio into floats
                raise VoiceError(f"Kokoro returned {raw.dtype} audio; expected floating-point samples")
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim != 1:                          # never flatten: that would hide stereo audio
                raise VoiceError(f"Kokoro returned audio with unsupported shape {arr.shape}; "
                                 f"expected one-dimensional mono samples")
            for tok in (result.tokens or []):          # best-effort word timings
                s, e = getattr(tok, "start_ts", None), getattr(tok, "end_ts", None)
                txt = str(getattr(tok, "text", "")).strip()
                if s is None or e is None or not txt:
                    continue
                words.append({"text": txt, "start": round(offset + float(s), 3),
                              "end": round(offset + float(e), 3)})
            chunks.append(arr)
            offset += len(arr) / self.sample_rate
        if not chunks:
            raise VoiceError("Kokoro produced no audio")
        return SynthResult(np.concatenate(chunks), self.sample_rate, words)
