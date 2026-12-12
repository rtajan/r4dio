# Radio devices

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

[`radio_rx`](../reference/radio.md#r4dio.radio.radio_rx) receives IQ samples from a radio
device and [`radio_tx`](../reference/radio.md#r4dio.radio.radio_tx) sends them. A device is
named by a string of `key=value` pairs, as `"driver=sim,tone=100e3"`, whose key `driver`
chooses the driver. The examples use `sim`, a simulated radio that needs no hardware: its
tone follows the center frequency and the gain as a real signal would. With a real radio,
only the device string changes: `"driver=rtlsdr"`, `"driver=uhd,type=b200"`,
`"driver=plutosdr,hostname=192.168.2.1"`... See the [installation](../install.md#radio-drivers)
for the drivers.

## Receiving in a pipeline

A radio module has no thread of its own: the thread that runs its task waits for the
samples. In a `Pipeline`, put the radio alone in the first stage, so that it keeps reading
the device while the next stages process the previous frames. The settings (`freq`,
`rate`, `gain`, `bandwidth`, `antenna`, `agc`) can be changed from Python while the chain
runs: they are applied between two frames.

```python
--8<-- "devices.py:receive"
```

The socket `ovf` of the task counts, for each frame, the overflows of the device: samples
were lost because the chain did not keep up. The socket `time` gives the time of the first
sample of the frame, as the device counts it.

While `exec()` runs, the thread is in StreamPU and not in Python: the `KeyboardInterrupt`
of Python is only raised when `exec()` returns, which a radio without `max_frames` never
does. Call `spu.Signal_handler.init()` before `exec()`: StreamPU then catches Ctrl+C itself,
stops the sequence or the pipeline, and `exec()` returns, so that the script ends and the
device is released.

## An FM receiver

A broadcast FM receiver: the radio, the selection of the station, the FM demodulator with
the de-emphasis ([`fm_demod`](../reference/demod.md#r4dio.demod.fm_demod)), and the sound
on the sound card ([`audio_out`](../reference/audio.md#r4dio.audio.audio_out)). The radio
is alone in the first stage of the pipeline, in its own thread, so that it keeps reading
the device while the second stage computes. It runs with the simulator (silent); with a real
radio, set the device in the environment variable `R4DIO_DEVICE`, and the sound plays.

```python
--8<-- "fm_receiver.py:receiver"
```

On a USRP B200mini (native UHD driver), this chain receives a station without overflow, and
the output of the discriminator shows the stereo pilot at 19 kHz, 30 dB above the noise.

## Transmitting

```python
--8<-- "devices.py:transmit"
```

The task `send` waits until the device has taken the whole frame, so the transmitter sets
the pace of the chain.

## Stopping

`stop()`, called from any thread, ends the current frame (completed with zeros at
reception) and makes the module done: `exec()` returns. `max_frames` does the same after a
given number of frames. `reset()` makes the module ready again.
