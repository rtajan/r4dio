# Authors

R4DIO is written by Romain Tajan. Several modules are rewritten from the signal processing
modules of earlier projects; their authors are credited here and, in the git history, as
co-authors of the commits that brought each module.

| R4DIO | Rewritten from | Authors of the original code |
|-------|----------------|------------------------------|
| `fir` | `Filter_FIR` of dvbs2 (and its copies in dvbrcs2, adsb, qpsk) | Mathieu Léonardon, Adrien Cassagne, Yacine Idouar, Romain Tajan |
| `source_file`, `sink_file` | `Radio_user` of dvbs2 | Adrien Cassagne, Mathieu Léonardon, Romain Tajan |
| `resample`, `decimate`, `interpolate` | `Filter_UPFIR` of dvbs2 | Mathieu Léonardon, Adrien Cassagne, Romain Tajan |
| `farrow` | `Filter_Farrow` of dvbs2 | Mathieu Léonardon, Adrien Cassagne, Romain Tajan |
| `delay(..., max_delay=)` | `Variable_delay` of dvbs2 | Mathieu Léonardon, Adrien Cassagne, Romain Tajan |
| `design.rrc` | `Filter_RRC` of dvbs2 and qpsk | Mathieu Léonardon, Romain Tajan |
| `shift`, `nco` | `Multiplier_sine` of dvbs2 | Adrien Cassagne, Mathieu Léonardon, Romain Tajan |
| `gardner` (and its `hold`, from `Synchronizer_Gardner_ultra_osf2`) | `Synchronizer_timing` and `Synchronizer_Gardner` of dvbs2 and dvbrcs2 | Romain Tajan, Adrien Cassagne, Mathieu Léonardon |
| `radio_rx`, `radio_tx` | `Radio` and `Radio_USRP` of dvbs2 | Adrien Cassagne, Mathieu Léonardon, Romain Tajan |
| `pilot_sync` | `Synchronizer_Luise_Reggiannini` of dvbs2 and dvbrcs2 | Adrien Cassagne, Romain Tajan, Mathieu Léonardon |
| `pilot_sync(method="mm" or "rb")` | `Synchronizer_Frequency_MM` and `_RB` of dvbrcs2 | Romain Tajan |
| `ofdm_mod`, `ofdm_demod` | `OFDM_Modulater` of pyaf (5G chain) | Joachim Rosseel, Afaf Alaoui Mrani |
| `ofdm_sync`, `channel_estimate`, `equalize` | `OFDM_Synchronizer` and `OFDM_Equalizer` of pyaf | Joachim Rosseel |
| `detect(method="dncc")` | `Synchronizer_Burst_DNCC` of dvbrcs2 | Romain Tajan |
| `detect(method="chiani" or "jda")`, known fields | `Synchronizer_Frame_Chiani` and `_JDA` of dvbrcs2 | Romain Tajan |
| `pilot_sync(method="fine" or "phase")`, known fields | `Synchronizer_Frequency_Fine` and `_Phase` of dvbrcs2 | Romain Tajan |
| `channel` | `Channel_SDR` of dvbrcs2 | Romain Tajan |
| `snr_m2m4` | `SNR_Estimator_M2M4` of dvbrcs2 | Romain Tajan |
| `psd` | `Spectrum` of pyaf | Romain Tajan |
| `ppm_mod`, `ppm_demod` | `Modulator_PPM` of adsb | Romain Tajan |
| `lfsr` | `Source_LFSR` of qpsk | Romain Tajan |
| `scramble`, `descramble` | `Scrambler_BB` of dvbs2 (and its copy in dvbrcs2) | Mathieu Léonardon, Adrien Cassagne, Camille Leroux |
| `gold`, `scramble(..., soft=True)` | `Scrambler_Gold` of pyaf (5G chain) | Joachim Rosseel |
| `delay`, `pad`, `abs2`, element-wise operations, `normalize`, `agc`, `detect` | adsb, qpsk, dvbrcs2, dvbs2 | Romain Tajan |

The other modules (`fft`, `convolve`, `coarse_freq`, `costas`, `design.lowpass`,
`design.rc`, `select`, `ofdm.preamble`) are new. Third-party code compiled in R4DIO is listed in
`THIRD_PARTY_NOTICES.md`.
