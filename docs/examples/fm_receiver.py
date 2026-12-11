"""FM broadcast receiver: radio, channel selection, discriminator, audio in a WAV file."""

import os
import wave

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

# tuned 300 kHz above the station, so that it is far from the DC offset of the radio
y = r4.radio_rx(device, 192_000, freq=station + 300e3, rate=fs, gain=40, max_frames=20)  # 2 s
s = r4.shift(y, 300e3, fs)  # the station brought to 0 Hz
b = r4.decimate(s, 8)  # 240 kHz: the channel only
d = r4.angle(r4.mul_conj(b, r4.delay(b, 1)))  # FM discriminator: phase step between samples
a = r4.decimate(d, 5)  # audio at 48 kHz
sink = r4.sink_file(a, "audio.f32")

# stage 1: the radio; stage 2: the processing, in parallel
pipe = spu.Pipeline(
    [y.task], [sink],
    [([y.task], [y.task], []), ([s.task], [sink], [])],
    [1, 1], [8], [False], [False, False],
)  # fmt: skip
pipe.exec()

audio = np.fromfile("audio.f32", np.float32)
audio = audio - audio.mean()  # no de-emphasis here
with wave.open("fm.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(48_000)
    w.writeframes((audio / np.abs(audio).max() * 0.9 * 32767).astype(np.int16).tobytes())
# --8<-- [end:receiver]

print(f"{audio.size / 48e3:.1f} s of audio, {y.task.module.n_overflows} overflow(s)")
if device == sim:  # the 1 kHz sine, with the peak phase step 2 pi 75e3 / 240e3
    x = audio[48_000:]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    peak = np.fft.rfftfreq(x.size, 1 / 48e3)[np.argmax(spectrum)]
    print(f"audio: {peak:.0f} Hz, amplitude {np.sqrt(2) * x.std():.3f} rad")
    assert abs(peak - 1e3) < 2 and abs(np.sqrt(2) * x.std() - 2 * np.pi * 75e3 / 240e3) < 0.02
