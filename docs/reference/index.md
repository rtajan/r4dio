# API reference

Every function takes an input socket and returns an output socket; the module it builds is
reachable from the output, `y.task.module` (for `reset()`, for instance).

The examples of this reference run as written, with:

```python
import numpy as np
import streampu as spu
import r4dio as r4
```

- [Signals](signals.md): `array`, `as_iq`, `as_real`, `is_iq`
- [Filters](filters.md): `fir`, `delay`, `pad`, `convolve`, `farrow`
- [Fourier transforms](spectral.md): `fft`, `ifft`, `rfft`, `irfft`, `psd`
- [Filter design](design.md): `r4.design.lowpass`, `rrc`, `rc`
- [Sampling rate](multirate.md): `resample`, `decimate`, `interpolate`, `cic_decimate`, `cic_interpolate`, `r4.multirate.cic_response`
- [Oscillator and shift](mixing.md): `nco`, `shift`
- [Gain](gain.md): `normalize`, `agc`
- [Front-end corrections](frontend.md): `dc_block`, `iq_balance`, `squelch`
- [Demodulators](demod.md): `fm_demod`, `am_demod`, `fsk_demod`, `diff_demod`
- [Pulse-position modulation](modem.md): `ppm_mod`, `ppm_demod`
- [Binary sequences](sequence.md): `lfsr`, `gold`, `scramble`, `descramble`
- [OFDM](ofdm.md): `ofdm_mod`, `ofdm_demod`, `ofdm_sync`, `r4.ofdm.preamble`, `r4.ofdm.channel_estimate`, `r4.ofdm.equalize`
- [Channels](channels.md): `channel`, `snr_m2m4`, `evm`
- [Test signals](sources.md): `noise`, `chirp`
- [Statistics](monitor.md): `stats`, `r4.monitor.Monitor`, `Summary`, `crb_frequency`
- [Synchronization](sync.md): `detect`, `gardner`, `coarse_freq`, `pilot_sync`, `costas`
- [Operations](operations.md): `abs`, `abs2`, `angle`, `real`, `imag`, `conj`, `to_iq`, `add`, `sub`, `mul`, `div`, `mul_conj`, `select`
- [Files](io.md): `source_file`, `sink_file`
- [SigMF recordings](sigmf.md): `r4.sigmf.source_sigmf`, `sink_sigmf`, `read_meta`
- [Sound](audio.md): `audio_out`
- [Radio devices](radio.md): `radio_rx`, `radio_tx`, `r4.radio.drivers`
