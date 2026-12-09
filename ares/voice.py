"""Voice: RECEIVING (speech to text through the ares_rx helper) and TRANSMIT (spoken replies)."""
from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import numpy as np

from . import config

HELPER = Path(__file__).parent / "rx" / "ares_rx"
BUILD_HINT = "swiftc -O ares/rx/ares_rx.swift -o ares/rx/ares_rx"
MIC_FIX = ("Allow the microphone for your terminal app in System Settings › Privacy & Security, "
           "then restart the terminal.")


class Heard:
    """Text assembled from helper events.

    Final segments carry their own leading space, so they are joined with nothing between;
    a volatile event is only the tail after the last final.
    """

    def __init__(self) -> None:
        self.finals = ""
        self.volatile = ""

    def apply(self, event: Dict[str, Any]) -> None:
        if event["type"] == "final":
            self.finals += event["text"]
            self.volatile = ""
        elif event["type"] == "volatile":
            self.volatile = event["text"]

    @property
    def text(self) -> str:
        return self.finals + self.volatile


class Receiver:
    """One utterance: one helper process, listening until told to stop."""

    def __init__(self, locale: str, file: Optional[Path] = None) -> None:
        self.locale = locale
        self.file = file
        self._proc: Optional[asyncio.subprocess.Process] = None

    async def events(self) -> AsyncIterator[Dict[str, Any]]:
        arguments = ["--locale", self.locale]
        if self.file is not None:
            arguments += ["--file", str(self.file)]
        self._proc = await asyncio.create_subprocess_exec(
            str(HELPER), *arguments, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            async for line in self._proc.stdout:
                if line.strip():
                    yield json.loads(line)
        finally:
            if self._proc.returncode is None:
                self._proc.kill()
            await self._proc.wait()

    def stop(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.stdin.write(b"stop\n")


def level_bar(db: float) -> str:
    """A small meter from a level in decibels (about -60 quiet to 0 loud)."""
    glyphs = "▁▂▃▄▅▆▇█"
    index = int(max(0.0, min(1.0, (db + 60) / 60)) * (len(glyphs) - 1))
    return glyphs[index]


# --- TRANSMIT: spoken replies ---------------------------------------------------
#
# Effects are numpy-only: scipy does not import on this macOS with Python 3.10.

VOICE_ON_NOTE = ("Voice output is on: answer in one to three plain sentences, no markdown, "
                 "until told otherwise.")
VOICE_OFF_NOTE = "Voice output is off: normal formatting is allowed again."
CEILING = 10 ** (-1 / 20)  # -1 dBFS
BLOCK_FRAMES = 512
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN = re.compile(r"[*_#>|`]+")


def _band(x: np.ndarray, rate: int, low_hz: float = 180, high_hz: float = 8000) -> np.ndarray:
    """High-pass and low-pass in one pass: a Butterworth-shaped gain applied in the FFT domain."""
    n = len(x) + 2048
    f = np.fft.rfftfreq(n, 1 / rate)
    f[0] = 1e-6
    gain = 1 / np.sqrt(1 + (low_hz / f) ** 4) / np.sqrt(1 + (f / high_hz) ** 8)
    return np.fft.irfft(np.fft.rfft(x, n) * gain, n)[: len(x)].astype(np.float32)


def _limit(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y * (CEILING / peak)).astype(np.float32) if peak > CEILING else y.astype(np.float32)


def fx_light(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE) -> np.ndarray:
    drive = 1.8
    return _limit(np.tanh(drive * _band(x, rate)) / np.tanh(drive))


def fx_machine(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE) -> np.ndarray:
    y = fx_light(x, rate)
    t = np.arange(len(y)) / rate
    y = 0.7 * y + 0.3 * y * np.sin(2 * np.pi * 50 * t)
    delay = int(0.004 * rate)
    y[delay:] = y[delay:] + 0.35 * y[:-delay]
    return _limit(y)


def fx_dry(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE) -> np.ndarray:
    return x.astype(np.float32)


_FRAME, _HOP = 512, 128


def _stft(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, (_FRAME, _FRAME + _HOP))
    count = (len(padded) - _FRAME) // _HOP
    index = np.arange(_FRAME)[None, :] + _HOP * np.arange(count)[:, None]
    return np.fft.rfft(padded[index] * np.hanning(_FRAME), axis=1)


def _istft(spectrum: np.ndarray, length: int) -> np.ndarray:
    window = np.hanning(_FRAME)
    frames = np.fft.irfft(spectrum, _FRAME, axis=1) * window
    out = np.zeros(_HOP * (len(frames) - 1) + _FRAME)
    norm = np.zeros_like(out)
    for i, frame in enumerate(frames):
        out[i * _HOP:i * _HOP + _FRAME] += frame
        norm[i * _HOP:i * _HOP + _FRAME] += window ** 2
    return (out / np.maximum(norm, 1e-3))[_FRAME:_FRAME + length]


def fx_program(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE, pitch_hz: float = 98.0,
               bands: int = 28, dry: float = 0.15) -> np.ndarray:
    """Channel vocoder: the speech's band envelopes on a fixed-pitch harmonic carrier (a monotone
    program voice), plus a little noise for consonants and some band-limited dry speech for words."""
    t = np.arange(len(x)) / rate
    harmonics = np.arange(1, int(7500 // pitch_hz) + 1)
    carrier = np.zeros(len(x))
    for k in harmonics:
        carrier += np.sin(2 * np.pi * k * pitch_hz * t) / np.sqrt(k)
    carrier /= np.max(np.abs(carrier))
    carrier += 0.25 * np.random.default_rng(0).standard_normal(len(x))
    speech, tone = _stft(x), _stft(carrier)
    edges = np.geomspace(90, 8000, bands + 1)
    freqs = np.fft.rfftfreq(_FRAME, 1 / rate)
    shaped = np.zeros_like(tone)
    for low, high in zip(edges[:-1], edges[1:]):
        bins = (freqs >= low) & (freqs < high)
        if not bins.any():
            continue
        level = np.sqrt(np.mean(np.abs(speech[:, bins]) ** 2, axis=1, keepdims=True))
        own = np.sqrt(np.mean(np.abs(tone[:, bins]) ** 2, axis=1, keepdims=True))
        shaped[:, bins] = tone[:, bins] * level / np.maximum(own, 1e-9)
    voiced = _istft(shaped, len(x))
    voiced /= max(float(np.max(np.abs(voiced))), 1e-9)
    clear = _band(x, rate, 1000, 4000)
    clear /= max(float(np.max(np.abs(clear))), 1e-9)
    return _limit((1 - dry) * voiced + dry * clear)


def _comb(x: np.ndarray, delay: int, gain: float) -> np.ndarray:
    """Feedback comb y[n] = x[n] + gain * y[n - delay], one delay-length block at a time."""
    y = np.array(x, dtype=np.float64)
    for start in range(delay, len(y), delay):
        end = min(start + delay, len(y))
        y[start:end] += gain * y[start - delay:end - delay]
    return y


def fx_grid(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE, ring_hz: float = 30.0,
            depth: float = 0.5, comb_ms: float = 5.0, comb_gain: float = 0.55,
            levels: int = 96) -> np.ndarray:
    """Heavier metal: ring modulation at a low carrier, a resonant comb, light bit reduction."""
    y = fx_light(x, rate).astype(np.float64)
    t = np.arange(len(y)) / rate
    y = (1 - depth) * y + depth * y * np.sin(2 * np.pi * ring_hz * t)
    y = _comb(y, int(comb_ms / 1000 * rate), comb_gain)
    y /= max(float(np.max(np.abs(y))), 1e-9)
    return _limit(np.round(y * levels) / levels)


def fx_core(x: np.ndarray, rate: int = config.SPEECH_SAMPLE_RATE) -> np.ndarray:
    return _limit(0.55 * fx_program(x, rate) + 0.45 * fx_grid(x, rate))


EFFECTS: Dict[str, Callable[..., np.ndarray]] = {
    "dry": fx_dry, "light": fx_light, "machine": fx_machine,
    "program": fx_program, "grid": fx_grid, "core": fx_core,
}


def speakable(text: str) -> str:
    """What may be said aloud from one piece of reply text: no addresses, no markup."""
    text = _MARKDOWN.sub("", _URL.sub(" ", text))
    text = " ".join(text.split())
    return text if re.search(r"[A-Za-z0-9]", text) else ""


class Sentences:
    """Splits a streamed reply into sentences to speak, skipping fenced code.

    An unterminated fence silences everything after it until it closes.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._in_fence = False

    def feed(self, fragment: str) -> List[str]:
        self._buffer += fragment
        ready: List[str] = []
        while True:
            fence = self._buffer.find("```")
            if self._in_fence:
                if fence < 0:
                    self._buffer = self._buffer[-2:]  # may be the start of the closing fence
                    return ready
                self._buffer = self._buffer[fence + 3:]
                self._in_fence = False
                continue
            if fence >= 0:
                head, rest = self._buffer[:fence], self._buffer[fence + 3:]
                ready += self._split(head, everything=True)
                self._buffer = rest
                self._in_fence = True
                continue
            ready += self._split(self._buffer, everything=False)
            return ready

    def flush(self) -> List[str]:
        rest = "" if self._in_fence else self._buffer
        self._buffer = ""
        self._in_fence = False
        return [s for s in [speakable(rest)] if s]

    def _split(self, text: str, *, everything: bool) -> List[str]:
        pieces = _SENTENCE_END.split(text)
        if everything:
            self._buffer = ""
        else:
            # The last piece may still be growing; a trailing backtick may start a fence.
            self._buffer = pieces.pop()
        return [s for s in map(speakable, pieces) if s]


class SoundDeviceSink:
    """One persistent output stream fed from a queue of small blocks."""

    def __init__(self) -> None:
        import sounddevice

        self._blocks: deque = deque()
        self._stream = sounddevice.OutputStream(
            samplerate=config.SPEECH_SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=BLOCK_FRAMES, callback=self._fill)
        self._stream.start()

    def _fill(self, outdata: Any, frames: int, time: Any, status: Any) -> None:
        outdata.fill(0)
        if self._blocks:
            block = self._blocks.popleft()
            outdata[: len(block), 0] = block

    def write(self, samples: np.ndarray) -> None:
        for start in range(0, len(samples), BLOCK_FRAMES):
            self._blocks.append(samples[start:start + BLOCK_FRAMES])

    @property
    def pending(self) -> int:
        return len(self._blocks)

    def clear(self) -> None:
        self._blocks.clear()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


def make_sink() -> Any:
    return SoundDeviceSink()


class Transmitter:
    """Speaks sentences in order: text -> PCM from the speech model -> effects -> sink."""

    def __init__(self, client: Any, sink: Any, effect: str) -> None:
        self.client = client
        self.sink = sink
        self.effect = effect
        self._queue: asyncio.Queue = asyncio.Queue()
        self._sentences = Sentences()
        self._generation = 0

    def feed(self, fragment: str) -> None:
        for sentence in self._sentences.feed(fragment):
            self._queue.put_nowait(sentence)

    def end_of_reply(self) -> None:
        for sentence in self._sentences.flush():
            self._queue.put_nowait(sentence)

    def cut(self) -> None:
        """Silence now: drop what is queued, what is rendered, and what is being rendered."""
        self._generation += 1
        self._sentences = Sentences()
        while not self._queue.empty():
            self._queue.get_nowait()
        self.sink.clear()

    @property
    def speaking(self) -> bool:
        return self.sink.pending > 0 or not self._queue.empty()

    async def run(self) -> None:
        while True:
            sentence = await self._queue.get()
            generation = self._generation
            pcm = await self.client.speech(sentence)
            if generation != self._generation:
                continue  # cut while this sentence was being synthesised
            samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            self.sink.write(EFFECTS[self.effect](samples))
