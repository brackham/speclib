"""Foreground interstellar extinction on sampled wavelength axes."""

import copy
import warnings

import astropy.units as u
import dust_extinction
from dust_extinction.parameter_averages import CCM89, F99, G23, O94
import numpy as np

from ._coverage import _validate_on_invalid, clipped_intervals

__all__ = ["extinction_curve"]

_LAWS = {cls.name: cls for cls in (G23, F99, CCM89, O94)}
_CCM_JOINS = np.array([1.1, 3.3, 5.9, 8.])  # inverse microns, also used by O94


def _scalar(value, name, unit):
    if isinstance(value, u.Quantity):
        value = value.to_value(unit)
    value = np.asarray(value)
    if value.ndim or value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _model(law, rv):
    if not isinstance(law, str) or law.upper() not in _LAWS:
        raise ValueError(f"law must be one of {tuple(_LAWS)}")
    cls = _LAWS[law.upper()]
    rv = _scalar(rv, "rv", u.one)
    low, high = cls.Rv_range
    if not low <= rv <= high:
        raise ValueError(f"{cls.name} requires {low} <= rv <= {high}")
    return cls(Rv=rv, renorm=True) if cls is G23 else cls(Rv=rv)


def _dust_parameters(av, ebv, rv, law):
    if (av is None) == (ebv is None):
        raise ValueError("Supply exactly one of av or ebv in magnitudes")
    model = _model(law, rv)
    rv = float(model.Rv.value)
    if av is not None:
        av = _scalar(av, "av", u.mag)
        return model, av, av / rv
    ebv = _scalar(ebv, "ebv", u.mag)
    return model, _scalar(rv * ebv, "av", u.mag), ebv


def _domain(model):
    """Inclusive wavelength limits in microns, from inverse microns."""
    return 1 / model.x_range[1], 1 / model.x_range[0]


def _integration_knots(model, band, trans):
    """Resolve the dust curve even when both source and filter are coarse (Å)."""
    # Include the full linear wings down to the neighboring zero samples.
    active = np.flatnonzero((trans[:-1] > 0) | (trans[1:] > 0))
    low, high = band[active[0]], band[active[-1] + 1]
    _supported(model, u.AA.to(u.um, [low, high]))
    # Limit d(ln lambda) to 0.001 across broad UV and IR features.
    count = int(np.ceil(1000 * np.log(high / low))) + 1
    knots = np.geomspace(low, high, count)
    # Split at the piecewise CCM/O94 boundaries, the F99 spline/UV join
    # and the edges of G23's UV/optical and optical/IR blends. All four
    # laws introduce far-UV curvature at 5.9 inverse microns.
    if isinstance(model, (CCM89, O94)):
        joins = 1e4 / _CCM_JOINS
    elif isinstance(model, F99):
        joins = np.array([2700., 1e4 / 5.9])
    else:
        joins = np.array([1e4 / 5.9, 3000., 3300., 9000., 11000.])
    return np.union1d(knots, joins[(joins > low) & (joins < high)])


def _supported(model, wave, on_invalid="raise"):
    """Check wavelengths in microns, allowing unit-conversion roundoff."""
    low, high = _domain(model)
    eps = 8 * np.finfo(float).eps
    valid = (wave >= low * (1 - eps)) & (wave <= high * (1 + eps))
    missing = wave.size - np.count_nonzero(valid)
    if missing:
        message = (f"{missing} of {wave.size} wavelengths outside the {type(model).name} "
                   f"extinction range [{low:g}, {high:g}] um")
        if on_invalid == "raise" or missing == wave.size:
            raise ValueError(message)
        warnings.warn(message + ", returning NaN at those wavelengths", stacklevel=5)
    return valid


def _curve(model, wavelength, *, on_invalid="raise"):
    """Evaluate the backend only where it is defined."""
    if not isinstance(wavelength, u.Quantity):
        raise TypeError("wavelength must be an astropy Quantity with wavelength units")
    wave = np.asarray(wavelength.to_value(u.um))
    if (not wave.size or np.iscomplexobj(wave)
            or not np.all(np.isfinite(wave)) or np.any(wave <= 0)):
        raise ValueError("Wavelengths must be real, positive and finite")
    valid = _supported(model, wave, on_invalid)
    # Clip roundoff at the endpoints in the backend's native coordinate.
    # F99 expects a vector even when the requested wavelengths form a mesh.
    samples = wave.ravel() if valid.all() else wave[valid]
    x = 1. / np.asarray(samples, dtype=float)
    np.clip(x, *model.x_range, out=x)
    # At a discontinuity an ulp of unit-conversion error can select a
    # different branch. Use the backend's value at the exact inverse micron.
    if isinstance(model, (CCM89, O94)):
        for join in _CCM_JOINS:
            x[np.abs(x - join) <= 8 * np.spacing(join)] = join
    values = model(x / u.um)
    if values.size == wave.size:
        return values.reshape(wave.shape)
    curve = np.full(wave.shape, np.nan)
    curve[valid] = values
    return curve


def extinction_curve(wavelength, rv=3.1, law="G23"):
    r"""Return the extinction per magnitude of :math:`A_V` at each wavelength.

    Parameters
    ----------
    wavelength : astropy.units.Quantity
        Positive, finite wavelengths with length units, in any order.
    rv : float or dimensionless Quantity, optional
        Total-to-selective extinction ratio :math:`R_V`. Defaults to 3.1.
    law : {"G23", "F99", "CCM89", "O94"}, optional
        Milky Way extinction law from ``dust_extinction``. G23 uses the
        default renormalization (``renorm=True``).

    Returns
    -------
    astropy.units.Quantity
        Dimensionless :math:`A_\lambda/A_V` with the shape of the input.

    Raises
    ------
    ValueError
        If the law is unknown or a wavelength or :math:`R_V` lies outside
        its domain. G23 covers 0.0912–32 µm and :math:`2.3 \le R_V \le 5.6`.
        F99, CCM89 and O94 cover :math:`0.1` to :math:`1/0.3` µm and
        :math:`2 \le R_V \le 6`.
    """
    return _curve(_model(law, rv), wavelength) * u.one


def _apply_extinction(source, operation, av, ebv, rv, law, on_invalid):
    """Apply one foreground screen to a spectrum or a shared grid axis."""
    _validate_on_invalid(on_invalid)
    supplied = "av" if ebv is None else "ebv"
    model, av, ebv = _dust_parameters(av, ebv, rv, law)
    if av == 0:
        return copy.deepcopy(source)

    wave = source.wavelength
    curve = _curve(model, wave, on_invalid=on_invalid)
    try:
        with np.errstate(over="raise", divide="raise"):
            factor = np.power(10., -0.4 * av * curve)
            if np.any(factor == 0):
                raise ValueError("Extinction transmission underflowed to zero")
            if operation == "deredden":
                factor = 1 / factor
            result = source._with_scaled_flux(factor)
    except FloatingPointError as exc:
        raise ValueError("Extinction correction exceeds numerical range") from exc

    if np.any(np.isnan(curve)):
        low, high = _domain(model)
        intervals = source.valid_intervals
        # Keep the law's limits as the explicit constraint on an otherwise
        # unrestricted axis, even when a lone endpoint is supported.
        if intervals is None:
            intervals = [[low, high]] * u.um
        else:
            intervals = clipped_intervals(intervals, low * u.um, high * u.um, wave)
        result.meta["valid_intervals"] = intervals
    record = dict(
        operation=operation, law=type(model).name, rv=float(model.Rv.value),
        av=av, ebv=ebv, supplied=supplied, on_invalid=on_invalid,
        normalization="A(lambda)/A(V)", dust_extinction_version=dust_extinction.__version__,
    )
    if isinstance(model, G23):
        record["renorm"] = True
    # Retain any pre-existing catalog entry alongside the operation history.
    history = result.meta.get("extinction", [])
    if not isinstance(history, list):
        history = [history]
    result.meta["extinction"] = [*history, record]
    return result
