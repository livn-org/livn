from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import numpy as _np

from livn.backend import backend
from livn.io.base import Component, Module, static_field
from livn.utils import class_path, import_instance, is_traced, with_fields

_USES_JAX = "ax" in backend()

if _USES_JAX:
    import jax
    import jax.numpy as np
    from jax.scipy.special import erf as _erf
else:
    import numpy as np
    from scipy.special import erf as _erf

_PI = 3.141592653589793
_DEFAULT = object()


def _induction_shape(distances, electrode_radius, culture_height):
    """1 at the electrode surface, falling as 1/sqrt(r^2 + h^2)."""
    xp = _np if not is_traced(distances, electrode_radius, culture_height) else np
    h_eff = (electrode_radius**2 + culture_height**2) ** 0.5
    return h_eff / xp.sqrt(distances**2 + h_eff**2)


def _source_shape(distances, min_distance):
    """1 at the electrode surface, falling as 1/r with a floor on r."""
    return min_distance / (distances + min_distance)


@runtime_checkable
class ElectricalMedium(Protocol):
    needs_dt: bool

    def potential_gain(self, distances):
        """uV per uA at each source-channel distance (recording)."""

    def field_gain(self, distances, electrode_radius):
        """mV per uA at each channel-cell distance (stimulation)."""

    def project(
        self, gain, distances, membrane_currents_uA, dt=None, output_radius=None
    ):
        """Channel potentials `[C, T]` from the masked `gain` `[C, N]`, the
        distances `[C, N]` and `membrane_currents_uA` `[N, T]`."""

    def serialize(self) -> dict: ...

    def set_params(self, params: dict): ...


@runtime_checkable
class OpticalMedium(Protocol):
    """How light spreads from a device to the cells."""

    def irradiance_gain(self, offsets, numerical_aperture, fiber_radius):
        """Irradiance per unit source power from fiber-to-cell offsets `[F, N, 3]`."""

    def serialize(self) -> dict: ...

    def set_params(self, params: dict): ...


class PointSource(Component):
    """Point current sources in a homogeneous conductor."""

    sigma_s_per_m: float = 0.3
    height: float = 50.0
    min_distance: float = 5.0
    stimulation_resistivity_ohm_m: float | None = 3.5

    needs_dt = False

    @property
    def recording_gain(self):
        sigma_per_mm = self.sigma_s_per_m / 1000.0
        return 1000.0 / (4.0 * _PI * sigma_per_mm * self.min_distance)

    def stimulation_gain(self, electrode_radius):
        """Field at the electrode, in mV per uA of stimulation current."""
        rho = self.stimulation_resistivity_ohm_m
        if rho is None:
            rho = 1.0 / self.sigma_s_per_m
        h_eff = (electrode_radius**2 + self.height**2) ** 0.5
        return 1000.0 * rho / (4.0 * _PI * h_eff)

    def potential_gain(self, distances):
        return self.recording_gain * _source_shape(distances, self.min_distance)

    def field_gain(self, distances, electrode_radius):
        return self.stimulation_gain(electrode_radius) * _induction_shape(
            distances, electrode_radius, self.height
        )

    projectable = True

    def project(
        self, gain, distances, membrane_currents_uA, dt=None, output_radius=None
    ):
        return self.finish(
            np.matmul(gain, membrane_currents_uA), distances, dt, output_radius
        )

    def finish(self, potential, distances, dt=None, output_radius=None):
        """The channel potentials from their sum `gain @ I` `[C, T]`."""
        return potential


class DispersivePointSource(PointSource):
    """A point source whose tissue also low-passes."""

    tissue_alpha: float = 0.001
    min_sigma: float = static_field(0.0)
    max_sigma: float = static_field(2.0)
    kernel_sigma_ratio: int = static_field(3)
    per_pair: bool = static_field(False)
    mean_distance: Any = None

    needs_dt = True

    def project(
        self, gain, distances, membrane_currents_uA, dt=None, output_radius=None
    ):
        if dt is None:
            raise ValueError(
                "DispersivePointSource filters in time, pass a dt to potential_recording"
            )
        gain = np.asarray(gain)
        currents = np.asarray(membrane_currents_uA)
        d = np.asarray(distances)
        if self.per_pair:
            return self._project_per_pair(gain, d, currents, dt)
        return self.finish(np.matmul(gain, currents), d, dt, output_radius)

    @property
    def projectable(self) -> bool:
        # a per-pair blur filters each source apart, so it needs every current
        return not self.per_pair

    @staticmethod
    def channel_distance(distances, output_radius=None):
        xp = np if is_traced(distances) else _np
        d = xp.asarray(distances)
        if output_radius is None:
            return d.mean(axis=1)
        inside = d <= output_radius
        counts = inside.sum(axis=1)
        sums = xp.where(inside, d, 0.0).sum(axis=1)
        return xp.where(counts > 0, sums / xp.maximum(counts, 1), float(output_radius))

    def frozen(self, distances, output_radius=None) -> DispersivePointSource:
        return with_fields(
            self, mean_distance=self.channel_distance(distances, output_radius)
        )

    def finish(self, potential, distances, dt=None, output_radius=None):
        if dt is None:
            raise ValueError(
                "DispersivePointSource filters in time, pass a dt to potential_recording"
            )
        if self.per_pair:
            raise ValueError(
                "a per-pair DispersivePointSource blurs each source apart and "
                "cannot finish a projected sum; record membrane currents"
            )
        v = np.asarray(potential)
        if self.mean_distance is not None:
            mean = np.asarray(self.mean_distance)
        else:
            mean = self.channel_distance(distances, output_radius)
        sigma = np.maximum(self.tissue_alpha * mean, self.min_sigma)
        half = int(self.kernel_sigma_ratio * (self.max_sigma / dt)) + 1
        x = np.arange(-half, half + 1, dtype=np.float32)

        def blur(v_ch, sigma):
            k = np.exp(-0.5 * (x / (sigma / dt + 1e-8)) ** 2)
            full = np.convolve(v_ch, k / np.sum(k), mode="full")
            return full[half : half + v_ch.shape[-1]]

        if _USES_JAX:
            return jax.vmap(blur)(v, sigma)
        return np.stack([blur(a, b) for a, b in zip(v, sigma, strict=True)])

    def _project_per_pair(self, gain, d, currents, dt):
        n_time = currents.shape[-1]
        n_fft = n_time + math.ceil(4.0 * self.max_sigma / dt) + 1
        spectrum = np.fft.rfft(currents, n=n_fft, axis=-1)
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        sigma = np.clip(self.tissue_alpha * d, self.min_sigma, self.max_sigma)

        def channel(args):
            g, s = args
            response = np.exp(-2.0 * _PI**2 * (freqs[None, :] * s[:, None]) ** 2)
            mixed = np.sum(g[:, None] * response * spectrum, axis=0)
            return np.fft.irfft(mixed, n=n_fft)[:n_time]

        if _USES_JAX:
            return jax.lax.map(channel, (gain, sigma))
        return np.stack([channel((g, s)) for g, s in zip(gain, sigma, strict=True)])


class KubelkaMunk(Component):
    """Light spreading from a fiber by cone divergence and scattering
    (Aravanis et al. 2007):

        I(r, z) = NA^2 / (n^2 (z + z0)^2) exp(-mu_s sqrt(r^2 + z^2)) / (4 pi)

    with `z0` the depth at which the cone's area equals the fiber's.
    """

    scattering_per_mm: float = 11.2
    refractive_index: float = 1.36

    def irradiance_gain(self, offsets, numerical_aperture, fiber_radius):
        NA = numerical_aperture
        n_tissue = self.refractive_index
        mu_s = self.scattering_per_mm
        fiber_r_mm = fiber_radius / 1000.0

        # z0: distance from fiber tip where cone area equals fiber area
        z0 = fiber_r_mm * n_tissue / NA

        diff_mm = offsets / 1000.0

        r = np.sqrt(diff_mm[..., 0] ** 2 + diff_mm[..., 1] ** 2)
        z = np.abs(diff_mm[..., 2])

        dist = np.sqrt(r**2 + z**2)
        denom = np.maximum((z + z0) ** 2, 1e-12)

        return (NA**2 / (n_tissue**2 * denom)) * np.exp(-mu_s * dist) / (4 * np.pi)


class GaussianBlur(Component):
    """Light projected onto the sample plane as discs with Gaussian-blurred edges."""

    width: float = 5.0

    def spot_gain(self, offsets, radius):
        r = np.sqrt(np.sum(offsets**2, axis=-1) + 1e-12)
        R = np.asarray(radius)[:, None]
        scale = 1.4142135623730951 * np.maximum(self.width, 1e-6)
        return 0.5 * (_erf((R - r) / scale) + _erf((R + r) / scale))


class GaussianProfile(Component):
    """Isotropic Gaussian spatial falloff ``exp(-r^2 / (2 * width^2))`` from each spot centre."""

    width: float = 200.0

    def spot_gain(self, offsets, radius):
        r2 = np.sum(offsets**2, axis=-1)
        w = np.maximum(self.width, 1e-6)
        return np.exp(-r2 / (2.0 * w * w))


class Medium(Module):
    electrical: ElectricalMedium | None
    optical: OpticalMedium | None

    def __init__(self, electrical=_DEFAULT, optical=_DEFAULT):
        self.electrical = (
            PointSource() if electrical is _DEFAULT else import_instance(electrical)
        )
        self.optical = (
            KubelkaMunk() if optical is _DEFAULT else import_instance(optical)
        )

    def require(self, modality: str):
        part = getattr(self, modality)
        if part is None:
            raise ValueError(
                f"this medium has no {modality} part, which a {modality} device "
                f"needs. Use Medium({modality}=...)"
            )
        return part

    def serialize(self) -> dict:
        return {
            "cls": class_path(self),
            "electrical": None
            if self.electrical is None
            else self.electrical.serialize(),
            "optical": None if self.optical is None else self.optical.serialize(),
        }

    def set_params(self, params: dict) -> Medium:
        nested: dict = {}
        for key, value in params.items():
            head, _, rest = key.partition("-")
            if not rest or head not in ("electrical", "optical"):
                raise KeyError(
                    f"{key!r} is not a parameter of Medium; address a part as "
                    "'electrical-<name>' or 'optical-<name>'"
                )
            if getattr(self, head) is None:
                raise KeyError(f"this medium has no {head} part to set {rest!r} on")
            nested.setdefault(head, {})[rest] = value
        return with_fields(
            self,
            **{head: getattr(self, head).set_params(v) for head, v in nested.items()},
        )

    def __repr__(self) -> str:
        return f"Medium(electrical={self.electrical!r}, optical={self.optical!r})"


__all__ = [
    "DispersivePointSource",
    "ElectricalMedium",
    "GaussianBlur",
    "GaussianProfile",
    "KubelkaMunk",
    "Medium",
    "OpticalMedium",
    "PointSource",
]
