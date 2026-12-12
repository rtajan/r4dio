"""Radio devices: a receiver in a Pipeline, tuned while it runs, and a transmitter."""

import threading
import time

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:receive]
# simulated radio: a tone at 100.02 MHz in noise, delivered at the pace of the sampling rate
device = "driver=sim,tone=100.02e6,noise=1e-4,realtime=1"
with spu.pipeline(buffer_size=4) as pipe:  # described here, run later
    with spu.stage():  # stage 1: the radio alone, which waits for the samples
        y = r4.radio_rx(device, 10_000, freq=100e6, rate=1e6, gain=10, max_frames=40)
    with spu.stage():  # stage 2: the processing
        z = r4.decimate(y, 10)  # 1 MHz -> 100 kHz
        r4.sink_file(r4.abs2(z), "power.f32")

rx = y.task.module  # settings of the radio, changed while the pipeline runs
threading.Timer(0.2, lambda: setattr(rx, "gain", 0.0)).start()  # 10 dB less after 0.2 s
spu.Signal_handler.init()  # Ctrl+C stops the pipeline
pipe.exec()  # returns after max_frames frames, after rx.stop() (from any thread) or after Ctrl+C
# --8<-- [end:receive]

power = np.fromfile("power.f32", np.float32).reshape(40, -1).mean(axis=1)
print(f"{rx.n_received} samples, {rx.n_overflows} overflow(s)")
print(f"power: first frame {10 * np.log10(power[0]):.1f} dB, last {10 * np.log10(power[-1]):.1f} dB")
assert rx.n_received == 400_000 and rx.n_frames_done == 40
assert abs(10 * np.log10(power[0] / power[-1]) - 10) < 0.5

# --8<-- [start:transmit]
with spu.sequence() as seq:
    x = r4.nco(10_000, 25e3, fs=1e6, amplitude=0.5)  # a tone 25 kHz above the center frequency
    tx = r4.radio_tx(x, "driver=sim", freq=2.45e9, rate=1e6, gain=20, max_frames=10)
seq.exec()  # the NCO never ends: max_frames stops the sequence
# --8<-- [end:transmit]

print(f"sent {tx.module.n_sent} samples at {tx.module.freq / 1e9} GHz")
assert tx.module.n_sent == 100_000
