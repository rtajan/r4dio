"""
R4DIO modules implemented in C++ (internal: use the factories of the r4dio package).
"""
from __future__ import annotations
import collections.abc
import streampu._ext.interfaces
import streampu._ext.sfl
import typing
__all__: list[str] = ['AGC_float32_iq', 'AGC_float32_real', 'AGC_float64_iq', 'AGC_float64_real', 'AM_demod_float32_iq', 'AM_demod_float64_iq', 'Abs2_float32_iq', 'Abs2_float32_real', 'Abs2_float64_iq', 'Abs2_float64_real', 'Abs_float32_iq', 'Abs_float32_real', 'Abs_float64_iq', 'Abs_float64_real', 'Add_const_float32_iq_iq', 'Add_const_float32_real_iq', 'Add_const_float32_real_real', 'Add_const_float64_iq_iq', 'Add_const_float64_real_iq', 'Add_const_float64_real_real', 'Add_float32_iq_iq', 'Add_float32_iq_real', 'Add_float32_real_iq', 'Add_float32_real_real', 'Add_float64_iq_iq', 'Add_float64_iq_real', 'Add_float64_real_iq', 'Add_float64_real_real', 'Angle_float32_iq', 'Angle_float32_real', 'Angle_float64_iq', 'Angle_float64_real', 'CIC_float32_iq', 'CIC_float32_real', 'CIC_float64_iq', 'CIC_float64_real', 'Channel_est_float32', 'Channel_est_float64', 'Channel_float32_iq', 'Channel_float32_real', 'Channel_float64_iq', 'Channel_float64_real', 'Chirp_float32', 'Chirp_float64', 'Conj_float32_iq', 'Conj_float32_real', 'Conj_float64_iq', 'Conj_float64_real', 'Convolve_float32_iq_iq', 'Convolve_float32_iq_real', 'Convolve_float32_real_iq', 'Convolve_float32_real_real', 'Convolve_float64_iq_iq', 'Convolve_float64_iq_real', 'Convolve_float64_real_iq', 'Convolve_float64_real_real', 'Costas_float32', 'Costas_float64', 'DC_block_float32_iq', 'DC_block_float32_real', 'DC_block_float64_iq', 'DC_block_float64_real', 'Delay_float32_iq', 'Delay_float32_real', 'Delay_float64_iq', 'Delay_float64_real', 'Detector_float32_iq', 'Detector_float32_real', 'Detector_float64_iq', 'Detector_float64_real', 'Diff_demod_float32_iq', 'Diff_demod_float64_iq', 'Div_float32_iq_iq', 'Div_float32_iq_real', 'Div_float32_real_iq', 'Div_float32_real_real', 'Div_float64_iq_iq', 'Div_float64_iq_real', 'Div_float64_real_iq', 'Div_float64_real_real', 'EVM_float32', 'EVM_float64', 'Equalizer_float32', 'Equalizer_float64', 'FFT_float32_iq', 'FFT_float32_real', 'FFT_float64_iq', 'FFT_float64_real', 'FIR_float32_iq', 'FIR_float32_real', 'FIR_float64_iq', 'FIR_float64_real', 'FM_demod_float32_iq', 'FM_demod_float64_iq', 'FSK_demod_float32_iq', 'FSK_demod_float64_iq', 'FSK_mod_float32_real', 'FSK_mod_float64_real', 'Farrow_cubic_float32_iq', 'Farrow_cubic_float32_real', 'Farrow_cubic_float64_iq', 'Farrow_cubic_float64_real', 'Farrow_float32_iq', 'Farrow_float32_real', 'Farrow_float64_iq', 'Farrow_float64_real', 'Freq_power_float32', 'Freq_power_float64', 'Gardner_float32', 'Gardner_float64', 'IQ_balance_float32_iq', 'IQ_balance_float64_iq', 'IRFFT_float32', 'IRFFT_float64', 'Imag_float32_iq', 'Imag_float32_real', 'Imag_float64_iq', 'Imag_float64_real', 'LFSR_source_float32', 'LFSR_source_float64', 'LFSR_source_int32', 'LFSR_source_int8', 'Mixer_float32_iq', 'Mixer_float32_real', 'Mixer_float64_iq', 'Mixer_float64_real', 'Mul_conj_float32_iq_iq', 'Mul_conj_float32_iq_real', 'Mul_conj_float32_real_iq', 'Mul_conj_float32_real_real', 'Mul_conj_float64_iq_iq', 'Mul_conj_float64_iq_real', 'Mul_conj_float64_real_iq', 'Mul_conj_float64_real_real', 'Mul_const_float32_iq_iq', 'Mul_const_float32_real_iq', 'Mul_const_float32_real_real', 'Mul_const_float64_iq_iq', 'Mul_const_float64_real_iq', 'Mul_const_float64_real_real', 'Mul_float32_iq_iq', 'Mul_float32_iq_real', 'Mul_float32_real_iq', 'Mul_float32_real_real', 'Mul_float64_iq_iq', 'Mul_float64_iq_real', 'Mul_float64_real_iq', 'Mul_float64_real_real', 'NCO_float32', 'NCO_float64', 'Noise_float32_iq', 'Noise_float32_real', 'Noise_float64_iq', 'Noise_float64_real', 'Normalize_float32_iq', 'Normalize_float32_real', 'Normalize_float64_iq', 'Normalize_float64_real', 'OFDM_demod_float32', 'OFDM_demod_float64', 'OFDM_mod_float32', 'OFDM_mod_float64', 'OFDM_sync_float32', 'OFDM_sync_float64', 'PPM_demod_float32_iq', 'PPM_demod_float32_real', 'PPM_demod_float64_iq', 'PPM_demod_float64_real', 'PPM_mod_float32_real', 'PPM_mod_float64_real', 'PSD_float32_iq', 'PSD_float32_real', 'PSD_float64_iq', 'PSD_float64_real', 'Padding_float32_iq', 'Padding_float32_real', 'Padding_float64_iq', 'Padding_float64_real', 'Pilots_float32', 'Pilots_float64', 'RFFT_float32', 'RFFT_float64', 'Radio_rx_float32', 'Radio_rx_float64', 'Radio_tx_float32', 'Radio_tx_float64', 'Real_float32_iq', 'Real_float32_real', 'Real_float64_iq', 'Real_float64_real', 'Resampler_float32_iq', 'Resampler_float32_real', 'Resampler_float64_iq', 'Resampler_float64_real', 'SNR_M2M4_float32', 'SNR_M2M4_float64', 'Sample_format', 'Scrambler_float32', 'Scrambler_float64', 'Scrambler_int32', 'Scrambler_int8', 'Select_float32_iq', 'Select_float32_real', 'Select_float64_iq', 'Select_float64_real', 'Self_scrambler_float32', 'Self_scrambler_float64', 'Self_scrambler_int32', 'Self_scrambler_int8', 'Sink_File_float32_iq', 'Sink_File_float32_real', 'Sink_File_float64_iq', 'Sink_File_float64_real', 'Source_File_float32_iq', 'Source_File_float32_real', 'Source_File_float64_iq', 'Source_File_float64_real', 'Squelch_float32_iq', 'Squelch_float32_real', 'Squelch_float64_iq', 'Squelch_float64_real', 'Stats_float32', 'Stats_float64', 'Sub_float32_iq_iq', 'Sub_float32_iq_real', 'Sub_float32_real_iq', 'Sub_float32_real_real', 'Sub_float64_iq_iq', 'Sub_float64_iq_real', 'Sub_float64_real_iq', 'Sub_float64_real_real', 'To_iq_float32_real_real', 'To_iq_float64_real_real', 'Variable_delay_float32_iq', 'Variable_delay_float32_real', 'Variable_delay_float64_iq', 'Variable_delay_float64_real', 'radio_drivers']
class AGC_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Automatic gain control, sample by sample.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, max_gain: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain(self) -> float:
        """
        Gain applied to the last sample.
        """
    @property
    def max_gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class AGC_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Automatic gain control, sample by sample.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, max_gain: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain(self) -> float:
        """
        Gain applied to the last sample.
        """
    @property
    def max_gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class AGC_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Automatic gain control, sample by sample.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, max_gain: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain(self) -> float:
        """
        Gain applied to the last sample.
        """
    @property
    def max_gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class AGC_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Automatic gain control, sample by sample.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, max_gain: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain(self) -> float:
        """
        Gain applied to the last sample.
        """
    @property
    def max_gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class AM_demod_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Envelope detector.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def carrier(self) -> float:
        """
        Mean envelope (amplitude of the carrier).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class AM_demod_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Envelope detector.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def carrier(self) -> float:
        """
        Mean envelope (amplitude of the carrier).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs2_float32_iq(streampu._ext.sfl.Stateful):
    """
    Squared magnitude |x|^2 (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs2_float32_real(streampu._ext.sfl.Stateful):
    """
    Squared magnitude |x|^2 (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs2_float64_iq(streampu._ext.sfl.Stateful):
    """
    Squared magnitude |x|^2 (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs2_float64_real(streampu._ext.sfl.Stateful):
    """
    Squared magnitude |x|^2 (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs_float32_iq(streampu._ext.sfl.Stateful):
    """
    Magnitude |x| (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs_float32_real(streampu._ext.sfl.Stateful):
    """
    Magnitude |x| (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs_float64_iq(streampu._ext.sfl.Stateful):
    """
    Magnitude |x| (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Abs_float64_real(streampu._ext.sfl.Stateful):
    """
    Magnitude |x| (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_const_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Add_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Add_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Sum in0 + in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Angle_float32_iq(streampu._ext.sfl.Stateful):
    """
    Argument of x in radians, in [-pi, pi] (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Angle_float32_real(streampu._ext.sfl.Stateful):
    """
    Argument of x in radians, in [-pi, pi] (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Angle_float64_iq(streampu._ext.sfl.Stateful):
    """
    Argument of x in radians, in [-pi, pi] (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Angle_float64_real(streampu._ext.sfl.Stateful):
    """
    Argument of x in radians, in [-pi, pi] (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class CIC_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Cascaded integrator-comb decimator or interpolator.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, factor: typing.SupportsInt | typing.SupportsIndex, stages: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, interpolate: bool) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def factor(self) -> int:
        ...
    @property
    def interpolate(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def stages(self) -> int:
        ...
class CIC_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Cascaded integrator-comb decimator or interpolator.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, factor: typing.SupportsInt | typing.SupportsIndex, stages: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, interpolate: bool) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def factor(self) -> int:
        ...
    @property
    def interpolate(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def stages(self) -> int:
        ...
class CIC_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Cascaded integrator-comb decimator or interpolator.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, factor: typing.SupportsInt | typing.SupportsIndex, stages: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, interpolate: bool) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def factor(self) -> int:
        ...
    @property
    def interpolate(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def stages(self) -> int:
        ...
class CIC_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Cascaded integrator-comb decimator or interpolator.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, factor: typing.SupportsInt | typing.SupportsIndex, stages: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, interpolate: bool) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def factor(self) -> int:
        ...
    @property
    def interpolate(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def stages(self) -> int:
        ...
class Channel_est_float32(streampu._ext.sfl.Stateful):
    """
    Channel estimation on pilots.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, K: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], pilots: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], freqs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def n_carriers(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class Channel_est_float64(streampu._ext.sfl.Stateful):
    """
    Channel estimation on pilots.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, K: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], pilots: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], freqs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def n_carriers(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class Channel_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Test channel: gain, phase, frequency, phase noise, AWGN.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, doppler: typing.SupportsFloat | typing.SupportsIndex, k_factor: typing.SupportsFloat | typing.SupportsIndex, n_sinusoids: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def doppler(self) -> float:
        """
        Maximal Doppler of the fading, cycles per sample.
        """
    @property
    def faded(self) -> bool:
        """
        With a flat fading.
        """
    @property
    def gain(self) -> float:
        """
        Gain; a change applies from the next frame.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def k_factor(self) -> float:
        """
        Rice factor of the fading (0: Rayleigh).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_sinusoids(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power; a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency offset in cycles per sample; from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
    @property
    def phase_noise(self) -> float:
        ...
    @property
    def seed(self) -> int:
        ...
class Channel_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Test channel: gain, phase, frequency, phase noise, AWGN.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, doppler: typing.SupportsFloat | typing.SupportsIndex, k_factor: typing.SupportsFloat | typing.SupportsIndex, n_sinusoids: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def doppler(self) -> float:
        """
        Maximal Doppler of the fading, cycles per sample.
        """
    @property
    def faded(self) -> bool:
        """
        With a flat fading.
        """
    @property
    def gain(self) -> float:
        """
        Gain; a change applies from the next frame.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def k_factor(self) -> float:
        """
        Rice factor of the fading (0: Rayleigh).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_sinusoids(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power; a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency offset in cycles per sample; from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
    @property
    def phase_noise(self) -> float:
        ...
    @property
    def seed(self) -> int:
        ...
class Channel_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Test channel: gain, phase, frequency, phase noise, AWGN.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, doppler: typing.SupportsFloat | typing.SupportsIndex, k_factor: typing.SupportsFloat | typing.SupportsIndex, n_sinusoids: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def doppler(self) -> float:
        """
        Maximal Doppler of the fading, cycles per sample.
        """
    @property
    def faded(self) -> bool:
        """
        With a flat fading.
        """
    @property
    def gain(self) -> float:
        """
        Gain; a change applies from the next frame.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def k_factor(self) -> float:
        """
        Rice factor of the fading (0: Rayleigh).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_sinusoids(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power; a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency offset in cycles per sample; from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
    @property
    def phase_noise(self) -> float:
        ...
    @property
    def seed(self) -> int:
        ...
class Channel_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Test channel: gain, phase, frequency, phase noise, AWGN.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, phase: typing.SupportsFloat | typing.SupportsIndex, phase_noise: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, doppler: typing.SupportsFloat | typing.SupportsIndex, k_factor: typing.SupportsFloat | typing.SupportsIndex, n_sinusoids: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def doppler(self) -> float:
        """
        Maximal Doppler of the fading, cycles per sample.
        """
    @property
    def faded(self) -> bool:
        """
        With a flat fading.
        """
    @property
    def gain(self) -> float:
        """
        Gain; a change applies from the next frame.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def k_factor(self) -> float:
        """
        Rice factor of the fading (0: Rayleigh).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_sinusoids(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power; a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency offset in cycles per sample; from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
    @property
    def phase_noise(self) -> float:
        ...
    @property
    def seed(self) -> int:
        ...
class Chirp_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of a linear chirp.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu0: typing.SupportsFloat | typing.SupportsIndex, nu1: typing.SupportsFloat | typing.SupportsIndex, period: typing.SupportsInt | typing.SupportsIndex, amplitude: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def amplitude(self) -> float:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def nu0(self) -> float:
        ...
    @property
    def nu1(self) -> float:
        ...
    @property
    def period(self) -> int:
        ...
class Chirp_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of a linear chirp.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu0: typing.SupportsFloat | typing.SupportsIndex, nu1: typing.SupportsFloat | typing.SupportsIndex, period: typing.SupportsInt | typing.SupportsIndex, amplitude: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def amplitude(self) -> float:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def nu0(self) -> float:
        ...
    @property
    def nu1(self) -> float:
        ...
    @property
    def period(self) -> int:
        ...
class Conj_float32_iq(streampu._ext.sfl.Stateful):
    """
    Complex conjugate of x.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Conj_float32_real(streampu._ext.sfl.Stateful):
    """
    Complex conjugate of x.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Conj_float64_iq(streampu._ext.sfl.Stateful):
    """
    Complex conjugate of x.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Conj_float64_real(streampu._ext.sfl.Stateful):
    """
    Complex conjugate of x.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Convolve_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Convolve_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Convolution of two signals, frame by frame.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n0: typing.SupportsInt | typing.SupportsIndex, n1: typing.SupportsInt | typing.SupportsIndex, start: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n0(self) -> int:
        ...
    @property
    def n1(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def start(self) -> int:
        ...
class Costas_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Phase loop for M-PSK signals.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, bandwidth: typing.SupportsFloat | typing.SupportsIndex, damping: typing.SupportsFloat | typing.SupportsIndex, offset: typing.SupportsFloat | typing.SupportsIndex, nu0: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def M(self) -> int:
        ...
    @property
    def bandwidth(self) -> float:
        ...
    @property
    def damping(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Residual frequency followed, in cycles per sample.
        """
    @property
    def nu0(self) -> float:
        """
        Initial frequency of the loop, in cycles per sample.
        """
    @property
    def offset(self) -> float:
        ...
    @property
    def phase(self) -> float:
        """
        Current phase correction, in radians.
        """
class Costas_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Phase loop for M-PSK signals.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, bandwidth: typing.SupportsFloat | typing.SupportsIndex, damping: typing.SupportsFloat | typing.SupportsIndex, offset: typing.SupportsFloat | typing.SupportsIndex, nu0: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def M(self) -> int:
        ...
    @property
    def bandwidth(self) -> float:
        ...
    @property
    def damping(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Residual frequency followed, in cycles per sample.
        """
    @property
    def nu0(self) -> float:
        """
        Initial frequency of the loop, in cycles per sample.
        """
    @property
    def offset(self) -> float:
        ...
    @property
    def phase(self) -> float:
        """
        Current phase correction, in radians.
        """
class DC_block_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Removes the mean (DC offset).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def dc(self) -> complex:
        """
        Current estimate of the DC offset.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class DC_block_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Removes the mean (DC offset).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def dc(self) -> complex:
        """
        Current estimate of the DC offset.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class DC_block_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Removes the mean (DC offset).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def dc(self) -> complex:
        """
        Current estimate of the DC offset.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class DC_block_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Removes the mean (DC offset).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def dc(self) -> complex:
        """
        Current estimate of the DC offset.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Delay_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Delay by an integer number of samples, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame; delay: in samples, may exceed n.
        """
    @property
    def n_delay(self) -> int:
        """
        Delay in samples.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Delay_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Delay by an integer number of samples, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame; delay: in samples, may exceed n.
        """
    @property
    def n_delay(self) -> int:
        """
        Delay in samples.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Delay_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Delay by an integer number of samples, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame; delay: in samples, may exceed n.
        """
    @property
    def n_delay(self) -> int:
        """
        Delay in samples.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Delay_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Delay by an integer number of samples, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        n: number of samples per frame; delay: in samples, may exceed n.
        """
    @property
    def n_delay(self) -> int:
        """
        Delay in samples.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Detector_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Detection of a known sequence and alignment of the frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, preamble: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, symbols: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], fields: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, nu_max: typing.SupportsFloat | typing.SupportsIndex, n_nu: typing.SupportsInt | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def fields(self) -> list[int]:
        """
        Field of each known symbol.
        """
    @property
    def method(self) -> int:
        """
        0: NCC (DNCC if n_lags > 0), 1: Chiani, 2: JDA.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        """
        0: NCC; K > 0: differential score (DNCC) on K lags.
        """
    @property
    def n_nu(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped (best score below the threshold).
        """
    @property
    def nu_max(self) -> float:
        ...
    @property
    def positions(self) -> list[int]:
        """
        Positions of the known symbols, in symbols.
        """
    @property
    def preamble(self) -> list[complex]:
        """
        The known symbols.
        """
    @property
    def sps(self) -> int:
        ...
    @property
    def threshold(self) -> float:
        ...
class Detector_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Detection of a known sequence and alignment of the frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, preamble: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, symbols: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], fields: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, nu_max: typing.SupportsFloat | typing.SupportsIndex, n_nu: typing.SupportsInt | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def fields(self) -> list[int]:
        """
        Field of each known symbol.
        """
    @property
    def method(self) -> int:
        """
        0: NCC (DNCC if n_lags > 0), 1: Chiani, 2: JDA.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        """
        0: NCC; K > 0: differential score (DNCC) on K lags.
        """
    @property
    def n_nu(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped (best score below the threshold).
        """
    @property
    def nu_max(self) -> float:
        ...
    @property
    def positions(self) -> list[int]:
        """
        Positions of the known symbols, in symbols.
        """
    @property
    def preamble(self) -> list[complex]:
        """
        The known symbols.
        """
    @property
    def sps(self) -> int:
        ...
    @property
    def threshold(self) -> float:
        ...
class Detector_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Detection of a known sequence and alignment of the frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, preamble: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, symbols: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], fields: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, nu_max: typing.SupportsFloat | typing.SupportsIndex, n_nu: typing.SupportsInt | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def fields(self) -> list[int]:
        """
        Field of each known symbol.
        """
    @property
    def method(self) -> int:
        """
        0: NCC (DNCC if n_lags > 0), 1: Chiani, 2: JDA.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        """
        0: NCC; K > 0: differential score (DNCC) on K lags.
        """
    @property
    def n_nu(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped (best score below the threshold).
        """
    @property
    def nu_max(self) -> float:
        ...
    @property
    def positions(self) -> list[int]:
        """
        Positions of the known symbols, in symbols.
        """
    @property
    def preamble(self) -> list[complex]:
        """
        The known symbols.
        """
    @property
    def sps(self) -> int:
        ...
    @property
    def threshold(self) -> float:
        ...
class Detector_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Detection of a known sequence and alignment of the frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, preamble: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, symbols: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], fields: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], sps: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, n_lags: typing.SupportsInt | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, nu_max: typing.SupportsFloat | typing.SupportsIndex, n_nu: typing.SupportsInt | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def fields(self) -> list[int]:
        """
        Field of each known symbol.
        """
    @property
    def method(self) -> int:
        """
        0: NCC (DNCC if n_lags > 0), 1: Chiani, 2: JDA.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        """
        0: NCC; K > 0: differential score (DNCC) on K lags.
        """
    @property
    def n_nu(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped (best score below the threshold).
        """
    @property
    def nu_max(self) -> float:
        ...
    @property
    def positions(self) -> list[int]:
        """
        Positions of the known symbols, in symbols.
        """
    @property
    def preamble(self) -> list[complex]:
        """
        The known symbols.
        """
    @property
    def sps(self) -> int:
        ...
    @property
    def threshold(self) -> float:
        ...
class Diff_demod_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Phase turned over a number of symbols.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, offset: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def offset(self) -> int:
        ...
    @property
    def sps(self) -> int:
        ...
class Diff_demod_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Phase turned over a number of symbols.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, offset: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def delay(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def offset(self) -> int:
        ...
    @property
    def sps(self) -> int:
        ...
class Div_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Div_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Quotient in0 / in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class EVM_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Error vector magnitude and MER against a constellation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, points: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def evm(self) -> float:
        """
        Last EVM (rms, relative to the constellation).
        """
    @property
    def mer(self) -> float:
        """
        Last MER, in dB.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def peak(self) -> float:
        """
        Peak EVM of the last frame.
        """
    @property
    def points(self) -> list[complex]:
        ...
class EVM_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Error vector magnitude and MER against a constellation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, points: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def evm(self) -> float:
        """
        Last EVM (rms, relative to the constellation).
        """
    @property
    def mer(self) -> float:
        """
        Last MER, in dB.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def peak(self) -> float:
        """
        Peak EVM of the last frame.
        """
    @property
    def points(self) -> list[complex]:
        ...
class Equalizer_float32(streampu._ext.sfl.Stateful):
    """
    Equalization.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power of the MMSE (0: zero forcing); a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Equalizer_float64(streampu._ext.sfl.Stateful):
    """
    Equalization.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, noise: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def noise(self) -> float:
        """
        Noise power of the MMSE (0: zero forcing); a change applies from the next frame.
        """
    @noise.setter
    def noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FFT_float32_iq(streampu._ext.sfl.Stateful):
    """
    FFT or inverse FFT of each frame.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, inverse: bool, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class FFT_float32_real(streampu._ext.sfl.Stateful):
    """
    FFT or inverse FFT of each frame.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, inverse: bool, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class FFT_float64_iq(streampu._ext.sfl.Stateful):
    """
    FFT or inverse FFT of each frame.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, inverse: bool, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class FFT_float64_real(streampu._ext.sfl.Stateful):
    """
    FFT or inverse FFT of each frame.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, inverse: bool, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class FIR_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    FIR filter with real coefficients, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        n: number of samples per frame; h: coefficients, h[0] applies to the current sample.
        """
    @property
    def h(self) -> list[float]:
        """
        Coefficients of the filter.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FIR_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    FIR filter with real coefficients, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        n: number of samples per frame; h: coefficients, h[0] applies to the current sample.
        """
    @property
    def h(self) -> list[float]:
        """
        Coefficients of the filter.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FIR_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    FIR filter with real coefficients, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        n: number of samples per frame; h: coefficients, h[0] applies to the current sample.
        """
    @property
    def h(self) -> list[float]:
        """
        Coefficients of the filter.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FIR_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    FIR filter with real coefficients, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        n: number of samples per frame; h: coefficients, h[0] applies to the current sample.
        """
    @property
    def h(self) -> list[float]:
        """
        Coefficients of the filter.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FM_demod_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency discriminator, with an optional de-emphasis.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, a: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def a(self) -> float:
        ...
    @property
    def gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FM_demod_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency discriminator, with an optional de-emphasis.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, gain: typing.SupportsFloat | typing.SupportsIndex, a: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def a(self) -> float:
        ...
    @property
    def gain(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class FSK_demod_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Mean frequency of each symbol.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, deviation: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def deviation(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class FSK_demod_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Mean frequency of each symbol.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, deviation: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def deviation(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class FSK_mod_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Continuous-phase FSK modulator.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, deviation: typing.SupportsFloat | typing.SupportsIndex, g: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def deviation(self) -> float:
        ...
    @property
    def g(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class FSK_mod_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Continuous-phase FSK modulator.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, deviation: typing.SupportsFloat | typing.SupportsIndex, g: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def deviation(self) -> float:
        ...
    @property
    def g(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class Farrow_cubic_float32_iq(Farrow_float32_iq):
    """
    Fractional delay of 1 + mu samples (cubic Lagrange).
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Farrow_cubic_float32_real(Farrow_float32_real):
    """
    Fractional delay of 1 + mu samples (cubic Lagrange).
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Farrow_cubic_float64_iq(Farrow_float64_iq):
    """
    Fractional delay of 1 + mu samples (cubic Lagrange).
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Farrow_cubic_float64_real(Farrow_float64_real):
    """
    Fractional delay of 1 + mu samples (cubic Lagrange).
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Farrow_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Fractional delay of 1 + mu samples (piecewise parabolic Farrow).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mu(self) -> float:
        """
        Fractional part of the delay; a change applies from the next frame.
        """
    @mu.setter
    def mu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Farrow_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Fractional delay of 1 + mu samples (piecewise parabolic Farrow).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mu(self) -> float:
        """
        Fractional part of the delay; a change applies from the next frame.
        """
    @mu.setter
    def mu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Farrow_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Fractional delay of 1 + mu samples (piecewise parabolic Farrow).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mu(self) -> float:
        """
        Fractional part of the delay; a change applies from the next frame.
        """
    @mu.setter
    def mu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Farrow_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Fractional delay of 1 + mu samples (piecewise parabolic Farrow).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mu(self) -> float:
        """
        Fractional part of the delay; a change applies from the next frame.
        """
    @mu.setter
    def mu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Freq_power_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Coarse frequency of an M-PSK signal.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def M(self) -> int:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Estimate of the frequency, in cycles per sample.
        """
class Freq_power_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Coarse frequency of an M-PSK signal.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, M: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def M(self) -> int:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Estimate of the frequency, in cycles per sample.
        """
class Gardner_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Symbol timing recovery (Gardner loop).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, bandwidth: typing.SupportsFloat | typing.SupportsIndex, damping: typing.SupportsFloat | typing.SupportsIndex, detector_gain: typing.SupportsFloat | typing.SupportsIndex, n_lead: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        ...
    @property
    def damping(self) -> float:
        ...
    @property
    def detector_gain(self) -> float:
        ...
    @property
    def hold(self) -> int:
        """
        Symbols over which the period is held (1: every symbol).
        """
    @hold.setter
    def hold(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lead(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped for lack of symbols.
        """
    @property
    def period(self) -> float:
        """
        Current symbol period, in samples.
        """
    @property
    def queue_size(self) -> int:
        """
        Symbols waiting in the queue.
        """
    @property
    def sps(self) -> int:
        ...
class Gardner_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Symbol timing recovery (Gardner loop).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex, bandwidth: typing.SupportsFloat | typing.SupportsIndex, damping: typing.SupportsFloat | typing.SupportsIndex, detector_gain: typing.SupportsFloat | typing.SupportsIndex, n_lead: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        ...
    @property
    def damping(self) -> float:
        ...
    @property
    def detector_gain(self) -> float:
        ...
    @property
    def hold(self) -> int:
        """
        Symbols over which the period is held (1: every symbol).
        """
    @hold.setter
    def hold(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lead(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        """
        Frames skipped for lack of symbols.
        """
    @property
    def period(self) -> float:
        """
        Current symbol period, in samples.
        """
    @property
    def queue_size(self) -> int:
        """
        Symbols waiting in the queue.
        """
    @property
    def sps(self) -> int:
        ...
class IQ_balance_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Blind correction of the IQ imbalance.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain_error(self) -> float:
        """
        Estimated amplitude ratio Q / I.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def phase_error(self) -> float:
        """
        Estimated phase error, in radians.
        """
class IQ_balance_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Blind correction of the IQ imbalance.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def gain_error(self) -> float:
        """
        Estimated amplitude ratio Q / I.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def phase_error(self) -> float:
        """
        Estimated phase error, in radians.
        """
class IRFFT_float32(streampu._ext.sfl.Stateful):
    """
    Inverse FFT to real frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class IRFFT_float64(streampu._ext.sfl.Stateful):
    """
    Inverse FFT to real frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class Imag_float32_iq(streampu._ext.sfl.Stateful):
    """
    Imaginary part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Imag_float32_real(streampu._ext.sfl.Stateful):
    """
    Imaginary part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Imag_float64_iq(streampu._ext.sfl.Stateful):
    """
    Imaginary part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Imag_float64_real(streampu._ext.sfl.Stateful):
    """
    Imaginary part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class LFSR_source_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of the bits of an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
class LFSR_source_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of the bits of an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
class LFSR_source_int32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of the bits of an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
class LFSR_source_int8(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of the bits of an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
class Mixer_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency shift by nu cycles per sample, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        """
        Phase of the next sample, in cycles.
        """
class Mixer_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency shift by nu cycles per sample, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        """
        Phase of the next sample, in cycles.
        """
class Mixer_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency shift by nu cycles per sample, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        """
        Phase of the next sample, in cycles.
        """
class Mixer_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency shift by nu cycles per sample, continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        """
        Phase of the next sample, in cycles.
        """
class Mul_conj_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_conj_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * conj(in1), sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_const_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_const_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_const_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_const_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_const_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_const_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Operation with a real or complex constant.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, c: typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def c(self) -> complex:
        """
        The constant.
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Mul_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Mul_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Product in0 * in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class NCO_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of a complex exponential.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, amplitude: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def amplitude(self) -> float:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
class NCO_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of a complex exponential.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, nu: typing.SupportsFloat | typing.SupportsIndex, amplitude: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def amplitude(self) -> float:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def nu(self) -> float:
        """
        Frequency in cycles per sample; a change applies from the next frame.
        """
    @nu.setter
    def nu(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def phase(self) -> float:
        ...
class Noise_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of white Gaussian noise.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def power(self) -> float:
        """
        Power; a change applies from the next frame.
        """
    @power.setter
    def power(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
class Noise_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of white Gaussian noise.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def power(self) -> float:
        """
        Power; a change applies from the next frame.
        """
    @power.setter
    def power(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
class Noise_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of white Gaussian noise.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def power(self) -> float:
        """
        Power; a change applies from the next frame.
        """
    @power.setter
    def power(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
class Noise_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Source of white Gaussian noise.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def power(self) -> float:
        """
        Power; a change applies from the next frame.
        """
    @power.setter
    def power(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
class Normalize_float32_iq(streampu._ext.sfl.Stateful):
    """
    Scales each frame to a mean power.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class Normalize_float32_real(streampu._ext.sfl.Stateful):
    """
    Scales each frame to a mean power.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class Normalize_float64_iq(streampu._ext.sfl.Stateful):
    """
    Scales each frame to a mean power.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class Normalize_float64_real(streampu._ext.sfl.Stateful):
    """
    Scales each frame to a mean power.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, power: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def power(self) -> float:
        ...
class OFDM_demod_float32(streampu._ext.sfl.Stateful):
    """
    OFDM demodulation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, carriers: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_symbols: typing.SupportsInt | typing.SupportsIndex, backoff: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def backoff(self) -> int:
        ...
    @property
    def carriers(self) -> list[int]:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class OFDM_demod_float64(streampu._ext.sfl.Stateful):
    """
    OFDM demodulation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, carriers: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_symbols: typing.SupportsInt | typing.SupportsIndex, backoff: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def backoff(self) -> int:
        ...
    @property
    def carriers(self) -> list[int]:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class OFDM_mod_float32(streampu._ext.sfl.Stateful):
    """
    OFDM modulation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, carriers: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_symbols: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def carriers(self) -> list[int]:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class OFDM_mod_float64(streampu._ext.sfl.Stateful):
    """
    OFDM modulation.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, carriers: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_symbols: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def carriers(self) -> list[int]:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_symbols(self) -> int:
        ...
class OFDM_sync_float32(streampu._ext.sfl.Stateful):
    """
    OFDM synchronization (Schmidl-Cox).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        ...
    @property
    def nu(self) -> float:
        ...
    @property
    def threshold(self) -> float:
        """
        Detection threshold; a change applies from the next frame.
        """
    @threshold.setter
    def threshold(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class OFDM_sync_float64(streampu._ext.sfl.Stateful):
    """
    OFDM synchronization (Schmidl-Cox).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, n_cp: typing.SupportsInt | typing.SupportsIndex, threshold: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, correct: bool) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def correct(self) -> bool:
        ...
    @property
    def n_cp(self) -> int:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def n_skipped(self) -> int:
        ...
    @property
    def nu(self) -> float:
        ...
    @property
    def threshold(self) -> float:
        """
        Detection threshold; a change applies from the next frame.
        """
    @threshold.setter
    def threshold(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class PPM_demod_float32_iq(streampu._ext.sfl.Stateful):
    """
    Binary PPM demodulator (soft values).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PPM_demod_float32_real(streampu._ext.sfl.Stateful):
    """
    Binary PPM demodulator (soft values).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PPM_demod_float64_iq(streampu._ext.sfl.Stateful):
    """
    Binary PPM demodulator (soft values).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PPM_demod_float64_real(streampu._ext.sfl.Stateful):
    """
    Binary PPM demodulator (soft values).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PPM_mod_float32_real(streampu._ext.sfl.Stateful):
    """
    Binary pulse-position modulation.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PPM_mod_float64_real(streampu._ext.sfl.Stateful):
    """
    Binary pulse-position modulation.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, sps: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def sps(self) -> int:
        ...
class PSD_float32_iq(streampu._ext.sfl.Stateful):
    """
    Power spectral density.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, window: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def reset(self) -> None:
        """
        Forgets the average: the next frame sets it.
        """
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def window(self) -> list[float]:
        ...
class PSD_float32_real(streampu._ext.sfl.Stateful):
    """
    Power spectral density.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, window: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def reset(self) -> None:
        """
        Forgets the average: the next frame sets it.
        """
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def window(self) -> list[float]:
        ...
class PSD_float64_iq(streampu._ext.sfl.Stateful):
    """
    Power spectral density.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, window: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def reset(self) -> None:
        """
        Forgets the average: the next frame sets it.
        """
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def window(self) -> list[float]:
        ...
class PSD_float64_real(streampu._ext.sfl.Stateful):
    """
    Power spectral density.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex, window: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def reset(self) -> None:
        """
        Forgets the average: the next frame sets it.
        """
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def window(self) -> list[float]:
        ...
class Padding_float32_iq(streampu._ext.sfl.Stateful):
    """
    Lengthens each frame to n_out samples with a constant value.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        n_in, n_out: number of samples per frame at the input and at the output (n_out >= n_in).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def value(self) -> float:
        """
        Value of the added reals.
        """
class Padding_float32_real(streampu._ext.sfl.Stateful):
    """
    Lengthens each frame to n_out samples with a constant value.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        n_in, n_out: number of samples per frame at the input and at the output (n_out >= n_in).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def value(self) -> float:
        """
        Value of the added reals.
        """
class Padding_float64_iq(streampu._ext.sfl.Stateful):
    """
    Lengthens each frame to n_out samples with a constant value.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        n_in, n_out: number of samples per frame at the input and at the output (n_out >= n_in).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def value(self) -> float:
        """
        Value of the added reals.
        """
class Padding_float64_real(streampu._ext.sfl.Stateful):
    """
    Lengthens each frame to n_out samples with a constant value.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, n_out: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        n_in, n_out: number of samples per frame at the input and at the output (n_out >= n_in).
        """
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def value(self) -> float:
        """
        Value of the added reals.
        """
class Pilots_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency and phase from pilots.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, pilots: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_lags: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex = 0, n_fft: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, blocks: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex]], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_lags: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def blocks(self) -> list[list[complex]]:
        ...
    @property
    def method(self) -> int:
        """
        0: Luise-Reggiannini, 1: Mengali-Morelli, 2: Rife-Boorstyn, 3: phase only, 4: fine (first and last blocks).
        """
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Estimate of the frequency, in cycles per sample.
        """
    @property
    def pilots(self) -> list[complex]:
        ...
    @property
    def positions(self) -> list[int]:
        ...
class Pilots_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Frequency and phase from pilots.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, pilots: collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_lags: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex = 0, n_fft: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @typing.overload
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, blocks: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsComplex | typing.SupportsFloat | typing.SupportsIndex]], positions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], n_lags: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex, method: typing.SupportsInt | typing.SupportsIndex, n_fft: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def blocks(self) -> list[list[complex]]:
        ...
    @property
    def method(self) -> int:
        """
        0: Luise-Reggiannini, 1: Mengali-Morelli, 2: Rife-Boorstyn, 3: phase only, 4: fine (first and last blocks).
        """
    @property
    def n_fft(self) -> int:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_lags(self) -> int:
        ...
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def nu(self) -> float:
        """
        Estimate of the frequency, in cycles per sample.
        """
    @property
    def pilots(self) -> list[complex]:
        ...
    @property
    def positions(self) -> list[int]:
        ...
class RFFT_float32(streampu._ext.sfl.Stateful):
    """
    FFT of real frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class RFFT_float64(streampu._ext.sfl.Stateful):
    """
    FFT of real frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def scale(self) -> float:
        ...
class Radio_rx_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    IQ samples received from a radio device.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, device: str, freq: typing.SupportsFloat | typing.SupportsIndex | None = None, rate: typing.SupportsFloat | typing.SupportsIndex | None = None, gain: typing.SupportsFloat | typing.SupportsIndex | None = None, bandwidth: typing.SupportsFloat | typing.SupportsIndex | None = None, antenna: str | None = None, agc: bool | None = None, timeout: typing.SupportsFloat | typing.SupportsIndex = 2.0, max_frames: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def stop(self) -> None:
        """
        Ends the current frame and makes the module done.
        """
    @property
    def agc(self) -> bool:
        """
        Automatic gain control.
        """
    @agc.setter
    def agc(self, arg1: bool) -> None:
        ...
    @property
    def antenna(self) -> str:
        """
        Antenna.
        """
    @antenna.setter
    def antenna(self, arg1: str) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        """
        Analog bandwidth, Hz.
        """
    @bandwidth.setter
    def bandwidth(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def device(self) -> str:
        ...
    @property
    def driver(self) -> str:
        ...
    @property
    def freq(self) -> float:
        """
        Center frequency, Hz.
        """
    @freq.setter
    def freq(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain(self) -> float:
        """
        Overall gain, dB.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_frames(self) -> int:
        ...
    @property
    def n(self) -> int:
        """
        Number of IQ samples per frame.
        """
    @property
    def n_frames_done(self) -> int:
        ...
    @property
    def n_overflows(self) -> int:
        ...
    @property
    def n_received(self) -> int:
        ...
    @property
    def rate(self) -> float:
        """
        Sampling rate, samples/s.
        """
    @rate.setter
    def rate(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timeout(self) -> float:
        ...
class Radio_rx_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    IQ samples received from a radio device.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, device: str, freq: typing.SupportsFloat | typing.SupportsIndex | None = None, rate: typing.SupportsFloat | typing.SupportsIndex | None = None, gain: typing.SupportsFloat | typing.SupportsIndex | None = None, bandwidth: typing.SupportsFloat | typing.SupportsIndex | None = None, antenna: str | None = None, agc: bool | None = None, timeout: typing.SupportsFloat | typing.SupportsIndex = 2.0, max_frames: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def stop(self) -> None:
        """
        Ends the current frame and makes the module done.
        """
    @property
    def agc(self) -> bool:
        """
        Automatic gain control.
        """
    @agc.setter
    def agc(self, arg1: bool) -> None:
        ...
    @property
    def antenna(self) -> str:
        """
        Antenna.
        """
    @antenna.setter
    def antenna(self, arg1: str) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        """
        Analog bandwidth, Hz.
        """
    @bandwidth.setter
    def bandwidth(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def device(self) -> str:
        ...
    @property
    def driver(self) -> str:
        ...
    @property
    def freq(self) -> float:
        """
        Center frequency, Hz.
        """
    @freq.setter
    def freq(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain(self) -> float:
        """
        Overall gain, dB.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_frames(self) -> int:
        ...
    @property
    def n(self) -> int:
        """
        Number of IQ samples per frame.
        """
    @property
    def n_frames_done(self) -> int:
        ...
    @property
    def n_overflows(self) -> int:
        ...
    @property
    def n_received(self) -> int:
        ...
    @property
    def rate(self) -> float:
        """
        Sampling rate, samples/s.
        """
    @rate.setter
    def rate(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timeout(self) -> float:
        ...
class Radio_tx_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    IQ samples sent to a radio device.
    """
    iq_in: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, device: str, freq: typing.SupportsFloat | typing.SupportsIndex | None = None, rate: typing.SupportsFloat | typing.SupportsIndex | None = None, gain: typing.SupportsFloat | typing.SupportsIndex | None = None, bandwidth: typing.SupportsFloat | typing.SupportsIndex | None = None, antenna: str | None = None, agc: bool | None = None, timeout: typing.SupportsFloat | typing.SupportsIndex = 2.0, max_frames: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def stop(self) -> None:
        """
        Ends the current frame and makes the module done.
        """
    @property
    def agc(self) -> bool:
        """
        Automatic gain control.
        """
    @agc.setter
    def agc(self, arg1: bool) -> None:
        ...
    @property
    def antenna(self) -> str:
        """
        Antenna.
        """
    @antenna.setter
    def antenna(self, arg1: str) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        """
        Analog bandwidth, Hz.
        """
    @bandwidth.setter
    def bandwidth(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def device(self) -> str:
        ...
    @property
    def driver(self) -> str:
        ...
    @property
    def freq(self) -> float:
        """
        Center frequency, Hz.
        """
    @freq.setter
    def freq(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain(self) -> float:
        """
        Overall gain, dB.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_frames(self) -> int:
        ...
    @property
    def n(self) -> int:
        """
        Number of IQ samples per frame.
        """
    @property
    def n_frames_done(self) -> int:
        ...
    @property
    def n_sent(self) -> int:
        ...
    @property
    def rate(self) -> float:
        """
        Sampling rate, samples/s.
        """
    @rate.setter
    def rate(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timeout(self) -> float:
        ...
class Radio_tx_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    IQ samples sent to a radio device.
    """
    iq_in: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, device: str, freq: typing.SupportsFloat | typing.SupportsIndex | None = None, rate: typing.SupportsFloat | typing.SupportsIndex | None = None, gain: typing.SupportsFloat | typing.SupportsIndex | None = None, bandwidth: typing.SupportsFloat | typing.SupportsIndex | None = None, antenna: str | None = None, agc: bool | None = None, timeout: typing.SupportsFloat | typing.SupportsIndex = 2.0, max_frames: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def stop(self) -> None:
        """
        Ends the current frame and makes the module done.
        """
    @property
    def agc(self) -> bool:
        """
        Automatic gain control.
        """
    @agc.setter
    def agc(self, arg1: bool) -> None:
        ...
    @property
    def antenna(self) -> str:
        """
        Antenna.
        """
    @antenna.setter
    def antenna(self, arg1: str) -> None:
        ...
    @property
    def bandwidth(self) -> float:
        """
        Analog bandwidth, Hz.
        """
    @bandwidth.setter
    def bandwidth(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def device(self) -> str:
        ...
    @property
    def driver(self) -> str:
        ...
    @property
    def freq(self) -> float:
        """
        Center frequency, Hz.
        """
    @freq.setter
    def freq(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain(self) -> float:
        """
        Overall gain, dB.
        """
    @gain.setter
    def gain(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_frames(self) -> int:
        ...
    @property
    def n(self) -> int:
        """
        Number of IQ samples per frame.
        """
    @property
    def n_frames_done(self) -> int:
        ...
    @property
    def n_sent(self) -> int:
        ...
    @property
    def rate(self) -> float:
        """
        Sampling rate, samples/s.
        """
    @rate.setter
    def rate(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def timeout(self) -> float:
        ...
class Real_float32_iq(streampu._ext.sfl.Stateful):
    """
    Real part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Real_float32_real(streampu._ext.sfl.Stateful):
    """
    Real part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Real_float64_iq(streampu._ext.sfl.Stateful):
    """
    Real part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Real_float64_real(streampu._ext.sfl.Stateful):
    """
    Real part of x (real output).
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Resampler_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Rational resampler (polyphase FIR), continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, up: typing.SupportsInt | typing.SupportsIndex, down: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def down(self) -> int:
        ...
    @property
    def h(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def up(self) -> int:
        ...
class Resampler_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Rational resampler (polyphase FIR), continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, up: typing.SupportsInt | typing.SupportsIndex, down: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def down(self) -> int:
        ...
    @property
    def h(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def up(self) -> int:
        ...
class Resampler_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Rational resampler (polyphase FIR), continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, up: typing.SupportsInt | typing.SupportsIndex, down: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def down(self) -> int:
        ...
    @property
    def h(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def up(self) -> int:
        ...
class Resampler_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Rational resampler (polyphase FIR), continuous across frames.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, up: typing.SupportsInt | typing.SupportsIndex, down: typing.SupportsInt | typing.SupportsIndex, h: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def down(self) -> int:
        ...
    @property
    def h(self) -> list[float]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def up(self) -> int:
        ...
class SNR_M2M4_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Signal-to-noise ratio of a constant-modulus signal (M2M4).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def noise(self) -> float:
        """
        Last estimate of the noise power.
        """
    @property
    def signal(self) -> float:
        """
        Last estimate of the signal power.
        """
    @property
    def snr(self) -> float:
        """
        Last estimate of S/N, in dB.
        """
class SNR_M2M4_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Signal-to-noise ratio of a constant-modulus signal (M2M4).
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def noise(self) -> float:
        """
        Last estimate of the noise power.
        """
    @property
    def signal(self) -> float:
        """
        Last estimate of the signal power.
        """
    @property
    def snr(self) -> float:
        """
        Last estimate of S/N, in dB.
        """
class Sample_format:
    """
    Type of one real in a file (little-endian).
    
    Members:
    
      f32
    
      f64
    
      i16
    
      i8
    
      u8
    """
    __members__: typing.ClassVar[dict[str, Sample_format]]  # value = {'f32': <Sample_format.f32: 0>, 'f64': <Sample_format.f64: 1>, 'i16': <Sample_format.i16: 2>, 'i8': <Sample_format.i8: 3>, 'u8': <Sample_format.u8: 4>}
    f32: typing.ClassVar[Sample_format]  # value = <Sample_format.f32: 0>
    f64: typing.ClassVar[Sample_format]  # value = <Sample_format.f64: 1>
    i16: typing.ClassVar[Sample_format]  # value = <Sample_format.i16: 2>
    i8: typing.ClassVar[Sample_format]  # value = <Sample_format.i8: 3>
    u8: typing.ClassVar[Sample_format]  # value = <Sample_format.u8: 4>
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Scrambler_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Additive scrambler by an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, soft: bool, task: str) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
    @property
    def soft(self) -> bool:
        ...
class Scrambler_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Additive scrambler by an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, soft: bool, task: str) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
    @property
    def soft(self) -> bool:
        ...
class Scrambler_int32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Additive scrambler by an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, soft: bool, task: str) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
    @property
    def soft(self) -> bool:
        ...
class Scrambler_int8(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Additive scrambler by an LFSR or Gold sequence.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, polynomials: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], seeds: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], skip: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, soft: bool, task: str) -> None:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
    @property
    def skip(self) -> int:
        ...
    @property
    def soft(self) -> bool:
        ...
class Select_float32_iq(streampu._ext.sfl.Stateful):
    """
    Samples chosen by index.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def indices(self) -> list[int]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Select_float32_real(streampu._ext.sfl.Stateful):
    """
    Samples chosen by index.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def indices(self) -> list[int]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Select_float64_iq(streampu._ext.sfl.Stateful):
    """
    Samples chosen by index.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def indices(self) -> list[int]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Select_float64_real(streampu._ext.sfl.Stateful):
    """
    Samples chosen by index.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n_in: typing.SupportsInt | typing.SupportsIndex, indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def indices(self) -> list[int]:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Self_scrambler_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Self-synchronizing (multiplicative) scrambler of hard bits.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, taps: typing.SupportsInt | typing.SupportsIndex, m: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, descramble: bool) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
class Self_scrambler_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Self-synchronizing (multiplicative) scrambler of hard bits.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, taps: typing.SupportsInt | typing.SupportsIndex, m: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, descramble: bool) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
class Self_scrambler_int32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Self-synchronizing (multiplicative) scrambler of hard bits.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, taps: typing.SupportsInt | typing.SupportsIndex, m: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, descramble: bool) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
class Self_scrambler_int8(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Self-synchronizing (multiplicative) scrambler of hard bits.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, taps: typing.SupportsInt | typing.SupportsIndex, m: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex, per_frame: bool, descramble: bool) -> None:
        ...
    @property
    def inverse(self) -> bool:
        ...
    @property
    def n(self) -> int:
        ...
    @property
    def per_frame(self) -> bool:
        ...
class Sink_File_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Samples written to a raw binary file.
    """
    iq_in: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
class Sink_File_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Samples written to a raw binary file.
    """
    iq_in: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
class Sink_File_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Samples written to a raw binary file.
    """
    iq_in: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
class Sink_File_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Samples written to a raw binary file.
    """
    iq_in: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
class Source_File_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    Samples read from a raw binary file.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format, repeat: typing.SupportsInt | typing.SupportsIndex = 1, offset: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def offset(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
    @property
    def repeat(self) -> int:
        ...
class Source_File_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    Samples read from a raw binary file.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format, repeat: typing.SupportsInt | typing.SupportsIndex = 1, offset: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def offset(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
    @property
    def repeat(self) -> int:
        ...
class Source_File_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    Samples read from a raw binary file.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format, repeat: typing.SupportsInt | typing.SupportsIndex = 1, offset: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def offset(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
    @property
    def repeat(self) -> int:
        ...
class Source_File_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_is_done, streampu._ext.interfaces.Interface_reset):
    """
    Samples read from a raw binary file.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, path: str, fmt: Sample_format, repeat: typing.SupportsInt | typing.SupportsIndex = 1, offset: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    @property
    def fmt(self) -> Sample_format:
        ...
    @property
    def n_out(self) -> int:
        ...
    @property
    def offset(self) -> int:
        ...
    @property
    def path(self) -> str:
        ...
    @property
    def repeat(self) -> int:
        ...
class Squelch_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Gate on the power, with a hysteresis.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, open_level: typing.SupportsFloat | typing.SupportsIndex, close_level: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def close_level(self) -> float:
        ...
    @property
    def is_open(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def open_level(self) -> float:
        ...
    @property
    def power(self) -> float:
        """
        Tracked power (linear).
        """
class Squelch_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Gate on the power, with a hysteresis.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, open_level: typing.SupportsFloat | typing.SupportsIndex, close_level: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def close_level(self) -> float:
        ...
    @property
    def is_open(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def open_level(self) -> float:
        ...
    @property
    def power(self) -> float:
        """
        Tracked power (linear).
        """
class Squelch_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Gate on the power, with a hysteresis.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, open_level: typing.SupportsFloat | typing.SupportsIndex, close_level: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def close_level(self) -> float:
        ...
    @property
    def is_open(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def open_level(self) -> float:
        ...
    @property
    def power(self) -> float:
        """
        Tracked power (linear).
        """
class Squelch_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Gate on the power, with a hysteresis.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, open_level: typing.SupportsFloat | typing.SupportsIndex, close_level: typing.SupportsFloat | typing.SupportsIndex, alpha: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def alpha(self) -> float:
        ...
    @property
    def close_level(self) -> float:
        ...
    @property
    def is_open(self) -> bool:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
    @property
    def open_level(self) -> float:
        ...
    @property
    def power(self) -> float:
        """
        Tracked power (linear).
        """
class Stats_float32(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Statistics of the values of a socket, accumulated over the frames.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, ref: typing.SupportsFloat | typing.SupportsIndex, bins: typing.SupportsInt | typing.SupportsIndex, lo: typing.SupportsFloat | typing.SupportsIndex, hi: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bins(self) -> int:
        ...
    @property
    def count(self) -> int:
        ...
    @property
    def hi(self) -> float:
        ...
    @property
    def hist(self) -> list[int]:
        """
        Counts: below lo, the bins, at or above hi.
        """
    @property
    def lo(self) -> float:
        ...
    @property
    def m2(self) -> float:
        """
        Sum of the squared deviations from the mean.
        """
    @property
    def max(self) -> float:
        ...
    @property
    def mean(self) -> float:
        ...
    @property
    def min(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def ref(self) -> float:
        ...
class Stats_float64(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Statistics of the values of a socket, accumulated over the frames.
    """
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, ref: typing.SupportsFloat | typing.SupportsIndex, bins: typing.SupportsInt | typing.SupportsIndex, lo: typing.SupportsFloat | typing.SupportsIndex, hi: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bins(self) -> int:
        ...
    @property
    def count(self) -> int:
        ...
    @property
    def hi(self) -> float:
        ...
    @property
    def hist(self) -> list[int]:
        """
        Counts: below lo, the bins, at or above hi.
        """
    @property
    def lo(self) -> float:
        ...
    @property
    def m2(self) -> float:
        """
        Sum of the squared deviations from the mean.
        """
    @property
    def max(self) -> float:
        ...
    @property
    def mean(self) -> float:
        ...
    @property
    def min(self) -> float:
        ...
    @property
    def n_in(self) -> int:
        ...
    @property
    def ref(self) -> float:
        ...
class Sub_float32_iq_iq(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float32_iq_real(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float32_real_iq(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float32_real_real(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float64_iq_iq(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float64_iq_real(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float64_real_iq(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Sub_float64_real_real(streampu._ext.sfl.Stateful):
    """
    Difference in0 - in1, sample by sample.
    """
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class To_iq_float32_real_real(streampu._ext.sfl.Stateful):
    """
    IQ signal in0 + j in1.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class To_iq_float64_real_real(streampu._ext.sfl.Stateful):
    """
    IQ signal in0 + j in1.
    """
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n(self) -> int:
        """
        Number of samples per frame.
        """
class Variable_delay_float32_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Integer delay that can change while running.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, max_delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_delay(self) -> int:
        ...
    @property
    def n_delay(self) -> int:
        """
        Delay in samples; a change applies from the next frame.
        """
    @n_delay.setter
    def n_delay(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Variable_delay_float32_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Integer delay that can change while running.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, max_delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_delay(self) -> int:
        ...
    @property
    def n_delay(self) -> int:
        """
        Delay in samples; a change applies from the next frame.
        """
    @n_delay.setter
    def n_delay(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Variable_delay_float64_iq(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Integer delay that can change while running.
    """
    iq_in: typing.ClassVar[bool] = True
    iq_out: typing.ClassVar[bool] = True
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, max_delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_delay(self) -> int:
        ...
    @property
    def n_delay(self) -> int:
        """
        Delay in samples; a change applies from the next frame.
        """
    @n_delay.setter
    def n_delay(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
class Variable_delay_float64_real(streampu._ext.sfl.Stateful, streampu._ext.interfaces.Interface_reset):
    """
    Integer delay that can change while running.
    """
    iq_in: typing.ClassVar[bool] = False
    iq_out: typing.ClassVar[bool] = False
    def __init__(self, n: typing.SupportsInt | typing.SupportsIndex, delay: typing.SupportsInt | typing.SupportsIndex, max_delay: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_delay(self) -> int:
        ...
    @property
    def n_delay(self) -> int:
        """
        Delay in samples; a change applies from the next frame.
        """
    @n_delay.setter
    def n_delay(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def n_in(self) -> int:
        """
        Number of input samples per frame.
        """
    @property
    def n_out(self) -> int:
        """
        Number of output samples per frame.
        """
def radio_drivers() -> list[str]:
    """
    Names of the radio drivers of this build.
    """
