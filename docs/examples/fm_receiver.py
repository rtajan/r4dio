"""FM broadcast receiver: radio, channel selection, demodulation with de-emphasis, sound."""

import os

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:receiver]
spu.Task.call_auto_exec = False

fs, station = 1.92e6, 97.7e6  # sampling rate, frequency of the station
# a real radio, e.g. R4DIO_DEVICE="driver=uhd,type=b200" or "driver=rtlsdr"; else the simulator,
# whose tone is a station modulated by a 1 kHz sine with the deviation of FM broadcast (75 kHz)
sim = f"driver=sim,tone={station},fm_dev=75e3,fm_freq=1e3,noise=1e-4,realtime=1"
device = os.environ.get("R4DIO_DEVICE", sim)
speaker = None if device != sim else "null"  # the sound card; "null": silent (the simulator)

# tuned 300 kHz above the station, so that it is far from the DC offset of the radio
y = r4.radio_rx(device, 192_000, freq=station + 300e3, rate=fs, gain=40, max_frames=20)  # 2 s
s = r4.shift(y, 300e3, fs)  # the station brought to 0 Hz
b = r4.decimate(s, 8)  # 240 kHz: the channel only
d = r4.fm_demod(b, deviation=75e3, fs=240e3, tau=50e-6)  # +-1 at 75 kHz, de-emphasis of Europe
a = r4.decimate(d, 5, r4.design.lowpass(129, 15e3 / 240e3, "kaiser", 8.0))  # 48 kHz, up to 15 kHz
play = r4.audio_out(a, 48_000, device=speaker)
sink = r4.sink_file(a, "audio.f32")  # and a copy in a file

# stage 1: the radio alone, in its thread; stage 2: the processing and the sound
pipe = spu.Pipeline(
    [y.task], [play, sink],
    [([y.task], [y.task], []), ([s.task], [play, sink], [])],
    [1, 1], [8], [False], [False, False],
)  # fmt: skip
pipe.exec()
# --8<-- [end:receiver]

audio = np.fromfile("audio.f32", np.float32)
print(f"{audio.size / 48e3:.1f} s of audio, {y.task.module.n_overflows} overflow(s), "
      f"{play.module.underruns} silence(s)")  # fmt: skip
if device == sim:  # the 1 kHz sine at full deviation, through the de-emphasis
    x = audio[48_000:]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    peak = np.fft.rfftfreq(x.size, 1 / 48e3)[np.argmax(spectrum)]
    expected = 1 / np.hypot(1, 2 * np.pi * 1e3 * 50e-6)  # gain of the one-pole filter at 1 kHz
    print(f"audio: {peak:.0f} Hz, amplitude {np.sqrt(2) * x.std():.3f} ({expected:.3f} expected)")
    assert abs(peak - 1e3) < 2 and abs(np.sqrt(2) * x.std() - expected) < 0.02
