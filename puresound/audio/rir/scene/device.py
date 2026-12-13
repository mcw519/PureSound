"""Independent receiver electronics settings in normalized full-scale units.

Sensitivity is a relative calibration offset in dB. Noise specifies RMS dBFS
before the relative sensitivity and user gain. Presets are illustrative device
classes rather than measured commercial hardware.
"""

from dataclasses import dataclass
import math


DEVICE_RANGES = {
    "low_cut_hz": (0, 20000),
    "high_cut_hz": (0, 20000),
    "self_noise_dbfs": (-160, 0),
    "sensitivity_db": (-60, 60),
    "gain_db": (-60, 60),
    "saturation_drive_db": (0, 40),
    "agc_target_dbfs": (-60, -3),
    "agc_attack_ms": (0.1, 1000),
    "agc_release_ms": (1, 10000),
    "agc_max_gain_db": (0, 60),
}


@dataclass(frozen=True)
class DeviceSettings:
    """Causal mono device chain. Zero cutoffs and None effects disable stages.

    Quantization uses a signed uniform grid with step 2**(1-bits), saturating
    to [-1, 1-step]. AGC can attenuate by up to 60 dB and amplifies by at most
    agc_max_gain_db. Saturation applies tanh with unity output at unit input.
    """

    low_cut_hz: float = 0
    high_cut_hz: float = 0
    self_noise_dbfs: float | None = None
    sensitivity_db: float = 0
    gain_db: float = 0
    saturation_drive_db: float | None = None
    clip_level: float | None = None
    agc: bool = False
    agc_target_dbfs: float = -20
    agc_attack_ms: float = 10
    agc_release_ms: float = 200
    agc_max_gain_db: float = 24
    quantization_bits: int | None = None

    def __post_init__(self):
        for name, (low, high) in DEVICE_RANGES.items():
            value = getattr(self, name)
            if value is None and name in ("self_noise_dbfs", "saturation_drive_db"):
                continue
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"{name} must be in [{low:g}, {high:g}]")
        if self.low_cut_hz and self.high_cut_hz and self.low_cut_hz >= self.high_cut_hz:
            raise ValueError("low cut must be below high cut")
        if self.clip_level is not None and (
            type(self.clip_level) not in (int, float)
            or not math.isfinite(self.clip_level)
            or not 0 < self.clip_level <= 1
        ):
            raise ValueError("clip level must be in (0, 1]")
        if type(self.agc) is not bool:
            raise ValueError("agc must be boolean")
        if self.quantization_bits is not None and (
            type(self.quantization_bits) is not int
            or not 2 <= self.quantization_bits <= 24
        ):
            raise ValueError("quantization bits must be an integer in [2, 24]")


DEVICE_PRESETS: dict[str, DeviceSettings] = {
    "ideal": DeviceSettings(),
    "smartphone": DeviceSettings(
        low_cut_hz=120,
        high_cut_hz=6500,
        self_noise_dbfs=-65,
        clip_level=0.95,
        quantization_bits=16,
    ),
    "laptop": DeviceSettings(
        low_cut_hz=100,
        high_cut_hz=7000,
        self_noise_dbfs=-60,
        clip_level=0.95,
        quantization_bits=16,
    ),
    "headset": DeviceSettings(
        low_cut_hz=80,
        high_cut_hz=7500,
        self_noise_dbfs=-75,
        clip_level=0.95,
        quantization_bits=16,
    ),
    "conference": DeviceSettings(
        low_cut_hz=60,
        high_cut_hz=7000,
        self_noise_dbfs=-70,
        clip_level=0.95,
        quantization_bits=16,
    ),
}
