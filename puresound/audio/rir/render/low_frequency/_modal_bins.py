"""Optional single-threaded accumulation of the modal FFT spectra."""

from functools import lru_cache

import numpy as np
from llvmlite import ir
from numba import config, float64, njit
from numba.core.errors import NumbaError
from numba.extending import intrinsic


@intrinsic
def _fma(_typing_context, _a, _b, _c):
    def codegen(_context, builder, _signature, args):
        scalar = ir.DoubleType()
        function = builder.module.declare_intrinsic(
            "llvm.fma", [scalar], fnty=ir.FunctionType(scalar, [scalar] * 3),
        )
        return builder.call(function, args)

    return float64(float64, float64, float64), codegen


@njit(cache=True)
def _accumulate(bins, updates, terms, spectra):
    channels, modes = terms.shape
    spectra.fill(0.0)
    for channel in range(channels):
        for mode in range(modes):
            spectra[channel, 0, bins[mode]] += terms[channel, mode]
        for order in range(updates.shape[0]):
            for mode in range(modes):
                term = terms[channel, mode]
                step = updates[order, mode]
                term = complex(
                    _fma(term.real, step.real, -term.imag * step.imag),
                    _fma(term.real, step.imag, term.imag * step.real),
                )
                terms[channel, mode] = term
                spectra[channel, order + 1, bins[mode]] += term


@lru_cache(maxsize=1)
def compatible_accumulator():
    """Require the runtime's NumPy complex multiply to use the same FMA."""
    if config.DISABLE_JIT:
        return None
    rng = np.random.default_rng(13)
    for modes in (1, 8, 17, 1031):
        terms = rng.standard_normal((3, modes)) + 1j * rng.standard_normal((3, modes))
        updates = rng.standard_normal((3, modes)) + 1j * rng.standard_normal((3, modes))
        bins = rng.integers(0, 29, size=modes, dtype=np.intp)
        updated = terms.copy()
        actual = np.empty((terms.shape[0], updates.shape[0] + 1, 29), dtype=np.complex128)
        try:
            _accumulate(bins, updates, updated, actual)
        except NumbaError:
            return None
        for order in range(4):
            for channel, term in enumerate(terms):
                result = actual[channel, order]
                if not (
                    np.array_equal(result.real, np.bincount(bins, term.real, minlength=29))
                    and np.array_equal(result.imag, np.bincount(bins, term.imag, minlength=29))
                ):
                    return None
            if order < 3:
                terms *= updates[order]
        if terms.tobytes() != updated.tobytes():
            return None
    return _accumulate
