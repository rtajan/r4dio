"""Sound output: plays a real (mono) or IQ (stereo) signal on the sound card.

The sound card has its own clock, which never runs exactly at the rate of the radio: the
frames are queued, the card takes them at its pace, and the sink drops a frame when the
queue gets too long (the radio is faster) or plays silence when it is empty (the radio is
slower). This module is written in Python (`streampu.Stateful_core`) and uses the optional
dependency `sounddevice` (PortAudio): `pip install r4dio[audio]`.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional, Union

import numpy as np
import streampu as spu

from ._factory import n_frames, n_samples, register, resolve_iq, upstream_ran


class _Player:
    """Queue between the task (producer) and the callback of the sound card (consumer)."""

    def __init__(self, fs, channels, latency, max_latency, volume):
        self.fs, self.channels = fs, channels
        self.latency, self.max_latency, self.volume = latency, max_latency, volume
        self.lock = threading.Lock()
        self.q: deque = deque()
        self.queued = 0  # samples in the queue
        self.rest = np.zeros((0, channels), np.float32)
        self.filling = True
        self.underruns = self.dropped = self.samples = 0

    def push(self, block: np.ndarray, null: bool) -> None:
        with self.lock:
            self.samples += len(block)
            if null:  # no sound card: the samples are consumed at once
                return
            self.q.append(block)
            self.queued += len(block)
            while self.queued > self.max_latency * self.fs and len(self.q) > 1:
                self.queued -= len(self.q.popleft())
                self.dropped += 1

    def callback(self, out, frames, time, status) -> None:  # noqa: ARG002 (PortAudio's signature)
        with self.lock:
            if self.filling and self.queued < self.latency * self.fs:
                out[:] = 0
                return
            self.filling = False
            parts, have = [self.rest], len(self.rest)
            while have < frames and self.q:
                b = self.q.popleft()
                self.queued -= len(b)
                parts.append(b)
                have += len(b)
        if have < frames:  # empty: silence, then wait for the latency again
            with self.lock:
                self.underruns += 1
                self.filling = True
            self.rest = np.zeros((0, self.channels), np.float32)
            out[:] = 0
            return
        buf = np.concatenate(parts) if len(parts) > 1 else parts[0]
        np.clip(buf[:frames] * self.volume, -1.0, 1.0, out=out)
        self.rest = buf[frames:]


class AudioOut(spu.Stateful_core):
    """Module of [`audio_out`][r4dio.audio.audio_out]: task `play`, socket `in`."""

    def __init__(self, n, fs, iq, device=None, volume=1.0, latency=0.15, max_latency=None, dtype=spu.float32):
        super().__init__()
        self.n, self.fs, self.iq, self.device = n, fs, iq, device
        self.player = _Player(fs, 2 if iq else 1, latency, max_latency or 4 * latency, volume)
        self.stream = None
        self.name = "Audio_out"
        tsk = self.create_task("play")
        self.create_socket_in(tsk, "in", 2 * n if iq else n, dtype)
        self.create_codelet(tsk, AudioOut._play)
        tsk.replicable = False  # one sound card: the frames are played in order

    @staticmethod
    def _play(mdl, tsk, frame_id):  # noqa: ARG004
        x = np.asarray(tsk["in"].numpy, dtype=np.float32).reshape(-1, mdl.player.channels)
        null = mdl.device == "null"
        if mdl.stream is None and not null:
            mdl.open()
        mdl.player.push(x.copy(), null)
        return 0

    def clone(self):
        other = type(self).__new__(type(self))
        spu.Stateful_core.__init__(other)
        other.__dict__.update(self.__dict__)
        return other

    def open(self) -> None:
        """Opens the sound card (done by the first frame)."""
        import sounddevice as sd

        p = self.player
        self.stream = sd.OutputStream(samplerate=self.fs, channels=p.channels, dtype="float32", device=self.device,
                                      callback=p.callback)
        self.stream.start()

    def close(self) -> None:
        """Closes the sound card; the next frame opens it again."""
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    @property
    def volume(self) -> float:
        """Gain applied to the samples (they are clipped to [-1, 1]); can be changed while it plays."""
        return self.player.volume

    @volume.setter
    def volume(self, v: float) -> None:
        self.player.volume = float(v)

    @property
    def queued(self) -> float:
        """Duration waiting in the queue, in seconds."""
        return self.player.queued / self.fs

    @property
    def underruns(self) -> int:
        """Number of times the queue was empty (silence played)."""
        return self.player.underruns

    @property
    def dropped(self) -> int:
        """Number of frames dropped because the queue was longer than `max_latency`."""
        return self.player.dropped

    @property
    def samples(self) -> int:
        """Number of samples received."""
        return self.player.samples


def audio_out(
    x: spu.Socket,
    fs: float,
    device: Optional[Union[int, str]] = None,
    volume: float = 1.0,
    latency: float = 0.15,
    max_latency: Optional[float] = None,
    iq: Optional[bool] = None,
):
    """Plays a signal on the sound card: a real signal in mono, an IQ signal in stereo.

    The frames go to a queue that the sound card empties at its own rate. It starts playing
    once `latency` seconds are queued; when the queue is empty (the source is slower than
    the card) it plays silence and waits for `latency` again; when more than `max_latency`
    seconds are queued (the source is faster) the oldest frame is dropped.

    Args:
        x: input socket, real (mono) or IQ (stereo: I on the left, Q on the right),
            `float32` or `float64`, in $[-1, 1]$.
        fs: sampling rate of `x` in Hz, which the sound card has to accept (48000, 44100...).
        device: output device of `sounddevice` (index or part of its name), `None` for the
            default one, or `"null"` to play nothing (tests, a machine without sound).
        volume: gain applied before the clipping to $[-1, 1]$; `task.module.volume` can be
            changed while it plays.
        latency: duration queued before playing, in seconds.
        max_latency: longest queue, in seconds; by default `4 * latency`.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The task `play` of the sink, e.g. the last task of a `Sequence`. Its module tells
        `queued` (seconds), `underruns`, `dropped` and `samples`, and has `close()`.

    Raises:
        ValueError: `fs`, `volume` or `latency` not positive, `max_latency` below `latency`,
            or unknown real/IQ mode.

    Notes:
        Module `Audio_out` (Python), task `play`, socket `in`. The sound card is opened by
        the first frame (with the optional dependency `sounddevice`), not when the sink is
        built. Not replicable. A radio and the sound card drift by some parts per million:
        expect a dropped frame or a silence every few minutes.

    Examples:
        >>> t = np.arange(4800) / 48_000
        >>> x = r4.array(0.5 * np.sin(2 * np.pi * 440 * t))  # 100 ms of A4
        >>> play = r4.audio_out(x, 48_000, device="null")  # device=None: the sound card
        >>> print(play.module.samples)
        4800
    """
    iq = resolve_iq(x, iq)
    if not fs > 0 or not volume >= 0 or not latency > 0:
        raise ValueError("'fs' and 'latency' have to be positive, 'volume' >= 0.")
    if max_latency is not None and not max_latency >= latency:
        raise ValueError(f"'max_latency' ({max_latency}) has to be >= 'latency' ({latency}).")
    mdl = AudioOut(n_samples(x, iq), float(fs), iq, device, float(volume), float(latency), max_latency, x.dtype)
    mdl.n_frames = n_frames(x)
    register(mdl.play)
    mdl.play(x, auto_exec=upstream_ran(x))
    return mdl["play"]
