import copy
from itertools import product

import astropy.io.fits as fits
import astropy.units as u
from astropy.nddata import InverseVariance, StdDevUncertainty, VarianceUncertainty
from astropy.wcs import WCS
import numpy as np
import speclib.utils as utils
from scipy.interpolate import NearestNDInterpolator
from specutils import Spectrum as SpecutilsSpectrum

import warnings

import synphot as sp

from ._metallicity import (
    UNSET,
    METALLICITY_TYPES,
    LEGACY_METALLICITY_SELECTORS,
    MetallicityGridMetadata,
    resolve_metallicity,
    reject_grid_metallicity_keywords,
)
from ._sphinx_ii import select_slice
from .instruments import InstrumentProfile
from .extinction import _apply_extinction
from ._coverage import (
    intervals_from_meta, interval_membership, clipped_intervals,
    require_continuous_coverage, sample_coverage_mask, _validate_on_invalid,
)

__all__ = [
    "Spectrum",
    "BinnedSpectrum",
    "SpecificIntensitySpectrum",
    "BinnedSpecificIntensitySpectrum",
    "SpecificIntensityGrid",
    "SpectralGrid",
    "BinnedSpectralGrid",
]


_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
_SAMPLES_PER_FWHM = 10
_VARIABLE_GRID_DENSITIES = (80, 40, 20)  # Adaptive cells per local FWHM.
_MIN_SAMPLES_PER_FWHM = 2
# Limit the estimated peak working set for temporary coordinate/flux arrays.
# Eight float64-sized arrays per temporary point is deliberately conservative.
_MAX_TEMPORARY_WORKING_BYTES = 512 * 1024**2
_ESTIMATED_BYTES_PER_TEMPORARY_POINT = 8 * np.dtype(float).itemsize
_VARIABLE_KERNEL_RADIUS_SIGMA = 4.0
_ESTIMATED_BYTES_PER_SPARSE_NONZERO = 24
_MAX_VARIABLE_KERNEL_NONZEROS = 20_000_000


def _validate_model_options(model_grid, co_ratio, alpha):
    if co_ratio is not None and model_grid not in ("sphinx-i", "sphinx-ii"):
        raise ValueError("co_ratio applies only to the SPHINX grids")
    if alpha != 0.0 and not model_grid.startswith("newera-"):
        raise ValueError(f"{model_grid} has no selectable alpha-enhancement axis")


def _sphinx_grid_slice(co_ratio):
    """Return grid axes and exact combinations for one SPHINX C/O slice."""

    if co_ratio is None:
        raise ValueError(
            "co_ratio must be specified for the SPHINX I V4 model grid. "
            "Available values are 0.3, 0.5, 0.7, and 0.9."
        )

    model_list = utils.load_sphinx_model_list()
    available_co_ratios = model_list["grid_co_ratios"]
    matches = np.flatnonzero(np.isclose(available_co_ratios, co_ratio))
    if not matches.size:
        raise ValueError(
            f"C/O={co_ratio} is not available in SPHINX I V4. "
            f"Available values are {available_co_ratios.tolist()}."
        )
    canonical_co_ratio = float(available_co_ratios[matches[0]])
    combinations = model_list["combinations"]
    combinations = combinations[combinations[:, 3] == canonical_co_ratio]

    grid_points = {
        "grid_teffs": np.unique(combinations[:, 0]),
        "grid_loggs": np.unique(combinations[:, 1]),
        "grid_metallicities": np.unique(combinations[:, 2]),
        "grid_co_ratios": available_co_ratios,
    }
    return grid_points, combinations, canonical_co_ratio


def _interpolation_bounds(axes, query):
    """Return the distinct native nodes on each axis surrounding the query."""
    return tuple(utils.find_bounds(axis, value) for axis, value in zip(axes, query))


def _interpolate_model_spectra(bounds, query, load_spectrum, family):
    """Load each corner once and interpolate fluxes on their common axis."""
    fluxes = {}
    wavelength = None
    for t, g, m in product(*bounds):
        wave, flux = load_spectrum(t, g, m)
        wavelength = _common_axis(wavelength, wave, family)
        fluxes.setdefault(t, {}).setdefault(g, {})[m] = flux
    return wavelength, utils.trilinear_interpolate(fluxes, bounds, query)


def _select_newera_reduced_models(teff, logg, metallicity, alpha, grid_name, axes):
    """Select an exact native metallicity or validate all interpolation corners."""
    if not np.all(np.isfinite([teff, logg, metallicity, alpha])):
        raise ValueError("NewEra coordinates must be finite")

    native_metallicity = utils._newera_reduced_metallicity(metallicity)
    metallicities = axes[2]
    outside = metallicity < np.min(metallicities) or metallicity > np.max(metallicities)
    bounds = _interpolation_bounds(axes, (teff, logg, metallicity))
    required_points = {(tt, gg) for tt in bounds[0] for gg in bounds[1]}
    available = {}

    try:
        # A native storage label can name an exact special model. Search for it
        # while collecting corner availability, so an unsuccessful exact search
        # does not require reading the same plane's metadata twice.
        if native_metallicity in metallicities:
            available[native_metallicity] = utils._find_newera_reduced_native_points(
                native_metallicity,
                alpha,
                grid_name,
                required_points,
                exact_point=(teff, logg),
            )
            if (teff, logg) in available[native_metallicity]:
                return native_metallicity, None

        if outside:
            # Main fails unavailable out-of-range metallicity lookups with this
            # exception type. Only an exact rounded native lookup may succeed.
            raise FileNotFoundError(
                f"No native {grid_name} model for metallicity={metallicity}: "
                f"outside the interpolation range "
                f"[{np.min(metallicities)}, {np.max(metallicities)}]"
            )

        _require_bracket((teff, logg, metallicity), axes, grid_name)
        for ff in bounds[2]:
            if ff not in available:
                available[ff] = utils._find_newera_reduced_native_points(
                    ff, alpha, grid_name, required_points
                )
            for tt in bounds[0]:
                for gg in bounds[1]:
                    if (tt, gg) not in available[ff]:
                        raise utils._UnavailableModel(
                            f"Cannot interpolate {grid_name}: missing native "
                            f"corner Teff={tt}, logg={gg}, "
                            f"metallicity={ff}, alpha={alpha}"
                        )
    except (OSError, ValueError):
        # Successful requests warn in the wavelength loader. Metadata failures
        # occur before that loader, but must retain the same alpha diagnostic.
        utils._warn_newera_reduced_alpha(alpha, grid_name)
        raise

    return None, bounds


def _require_bracket(query, axes, family):
    for name, value, axis in zip(("teff", "logg", "metallicity"), query, axes):
        if not axis.min() <= value <= axis.max():
            raise ValueError(f"Cannot interpolate {family}: {name}={value} outside "
                             f"[{axis.min()}, {axis.max()}]")


def _common_axis(previous, current, family):
    if previous is not None and not np.array_equal(previous, current):
        raise ValueError(f"{family} spectra do not share a wavelength axis")
    return current


def _grid_distances(points, requested):
    """Squared distances in typical grid-step units."""

    scales = []
    for axis in range(3):
        values = np.unique(points[:, axis])
        scales.append(np.median(np.diff(values)) if len(values) > 1 else 1.0)
    distances = np.sum(
        ((points - np.asarray(requested, dtype=float)) / np.asarray(scales)) ** 2,
        axis=1,
    )
    return distances


def _nearest_available_index(points, requested):
    return int(np.argmin(_grid_distances(points, requested)))


def _warn_nearest_model(model_grid, requested, returned, stacklevel, note=""):
    """Warn if nearest selection returned other coordinates, and report whether it did."""
    # Plain comparisons keep exact retrieval cheap inside sampling loops.
    if all(abs(a - b) <= 1e-8 for a, b in zip(requested, returned)):
        return False
    # Adding 0.0 prints the negative zero of the PHOENIX filenames as 0.0.
    requested, returned = (
        "Teff={}, logg={}, metallicity={}".format(*(float(value) + 0.0 for value in point))
        for point in (requested, returned)
    )
    warnings.warn(
        f"No {model_grid} model available at {requested}. "
        f"Returning the nearest available model: {returned}.{note}",
        UserWarning, stacklevel=stacklevel + 1,
    )
    return True


def _select_grid_axis(bounds, grid_values, param_name):
    """Align bounds outward to native nodes and return the enclosed axis."""
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{param_name} must contain exactly two bounds with finite values.")

    lower = float(values[0])
    upper = float(values[1])
    if lower > upper:
        raise ValueError(
            f"{param_name} lower bound {lower} exceeds upper bound {upper}."
        )

    grid_min = float(np.min(grid_values))
    grid_max = float(np.max(grid_values))

    clipped_lower = float(np.clip(lower, grid_min, grid_max))
    clipped_upper = float(np.clip(upper, grid_min, grid_max))

    aligned_lower = float(grid_values[grid_values <= clipped_lower].max())
    aligned_upper = float(grid_values[grid_values >= clipped_upper].min())
    clipped_bounds = (aligned_lower, aligned_upper)

    if clipped_lower != lower or clipped_upper != upper:
        warnings.warn(
            f"{param_name} {(lower, upper)} truncated to valid range {clipped_bounds}",
            UserWarning,
        )

    inside = (grid_values >= aligned_lower) & (grid_values <= aligned_upper)
    return clipped_bounds, grid_values[inside]


def _retrieve_grid_flux(grid, query, interpolate):
    """Resolve a loaded point or all necessary corners and detach its flux."""
    for name, value in zip(("teff", "logg", "metallicity"), query):
        lower, upper = getattr(grid, name + "_bds")
        if not lower <= value <= upper:
            raise ValueError(f"Input {name}={value} is out of grid range [{lower}, {upper}]")

    if not grid.points.size:
        raise ValueError(f"{grid.model_grid} grid contains no spectra")
    if not interpolate:
        requested = query
        query = tuple(grid.points[_nearest_available_index(grid.points, query)])
        # Samplers may retrieve millions of fluxes, so each grid warns only once.
        # Python's own filter cannot do this: every message names other parameters.
        if not getattr(grid, "_nearest_warned", False):
            grid._nearest_warned = _warn_nearest_model(
                grid.model_grid, requested, query, stacklevel=3,
                note=" Further substitutions by this grid will not be reported.",
            )
        teff, logg, metallicity = query
        flux = grid.fluxes[teff][logg][metallicity]
    else:
        axes = grid.teffs, grid.loggs, grid.metallicities
        try:
            flux = utils.trilinear_interpolate(grid.fluxes, axes, query)
        except KeyError as exc:
            corners = product(*_interpolation_bounds(axes, query))
            missing = next((t, g, m) for t, g, m in corners
                           if m not in grid.fluxes.get(t, {}).get(g, {}))
            raise ValueError(f"{grid.model_grid} selected set lacks a required corner "
                             f"{missing} for interpolation at {query}") from exc
    return query, flux.copy()


def _bounded_models(points, teff_bds, logg_bds, metallicity_bds):
    bounds = np.asarray([teff_bds, logg_bds, metallicity_bds])
    coords = points[:, :3]
    return coords[np.all((coords >= bounds[:, 0]) & (coords <= bounds[:, 1]), axis=1)]


def _sphinx_ii_nodes(query, axes, points, interpolate):
    """Select a native point or all distinct trilinear corners in this slice."""
    if not np.all(np.isfinite(query)):
        raise ValueError("SPHINX II coordinates must be finite")
    for name, axis, value in zip(("Teff", "log g", "[M/H]"), axes, query):
        if not axis[0] <= value <= axis[-1]:
            raise ValueError(f"SPHINX II {name}={value} outside slice range [{axis[0]}, {axis[-1]}]")
    if not interpolate:
        nearest = tuple(points[_nearest_available_index(points, query)])
        return nearest, [nearest]
    return query, list(product(*_interpolation_bounds(axes, query)))


def _mps_atlas_grid_slice(model_set):
    """Return grid axes and exact combinations for one MPS-ATLAS set."""

    model_list = utils.load_mps_atlas_model_list(model_set)
    grid_points = {
        "grid_teffs": model_list["grid_teffs"],
        "grid_loggs": model_list["grid_loggs"],
        "grid_metallicities": model_list["grid_metallicities"],
    }
    return grid_points, model_list["combinations"]


def _validate_mps_atlas_ranges(teff, logg, metallicity, grid_points, model_set):
    """Reject coordinates outside one MPS-ATLAS set's available axes."""

    coordinates = (teff, logg, metallicity)
    axis_names = ("Teff", "logg", "[M/H]")
    axes = (
        grid_points["grid_teffs"],
        grid_points["grid_loggs"],
        grid_points["grid_metallicities"],
    )
    for name, value, axis in zip(axis_names, coordinates, axes):
        if value < np.min(axis) or value > np.max(axis):
            raise ValueError(
                f"MPS-ATLAS {model_set} {name}={value} is outside the "
                f"available range [{np.min(axis)}, {np.max(axis)}]."
            )


def _validate_delta_lambda(delta_lambda):
    """Return a positive scalar wavelength FWHM in Angstrom."""
    if not isinstance(delta_lambda, u.Quantity):
        raise TypeError(
            "delta_lambda must be an astropy Quantity with wavelength units"
        )
    if not delta_lambda.unit.is_equivalent(u.AA):
        raise u.UnitsError("delta_lambda must have wavelength units")

    value = np.asarray(delta_lambda.to_value(u.AA))
    if value.ndim != 0:
        raise ValueError("delta_lambda must be a scalar")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("delta_lambda must be finite and positive")
    return value


def _validate_resolving_power(resolving_power):
    """Return a positive scalar dimensionless resolving power."""
    if isinstance(resolving_power, u.Quantity):
        if not resolving_power.unit.is_equivalent(u.dimensionless_unscaled):
            raise u.UnitsError("resolving_power must be dimensionless")
        value = np.asarray(resolving_power.to_value(u.dimensionless_unscaled))
    else:
        if isinstance(resolving_power, (bool, np.bool_)):
            raise TypeError("resolving_power must be a real scalar")
        value = np.asarray(resolving_power)

    if value.ndim != 0:
        raise ValueError("resolving_power must be a scalar")
    if np.iscomplexobj(value):
        raise TypeError("resolving_power must be a real scalar")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("resolving_power must be a real scalar") from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError("resolving_power must be finite and positive")
    return value


def _validate_resolving_power_curve(
    wavelength,
    resolving_power,
    spectrum_wavelength,
):
    """Return ascending wavelength and resolving-power profile arrays."""
    if not isinstance(wavelength, u.Quantity):
        raise TypeError(
            "wavelength must be an astropy Quantity with wavelength units"
        )
    if not wavelength.unit.is_equivalent(u.AA):
        raise u.UnitsError("wavelength must have wavelength units")

    curve_wavelength = np.asarray(wavelength.to_value(u.AA))
    if curve_wavelength.ndim != 1 or curve_wavelength.size < 2:
        raise ValueError("wavelength must be a one-dimensional array")
    if np.issubdtype(curve_wavelength.dtype, np.bool_) or np.iscomplexobj(
        curve_wavelength
    ):
        raise TypeError("wavelength must contain real values")
    try:
        curve_wavelength = curve_wavelength.astype(float)
    except (TypeError, ValueError) as exc:
        raise TypeError("wavelength must contain real values") from exc
    if not np.all(np.isfinite(curve_wavelength)):
        raise ValueError("wavelength must contain only finite values")
    if np.any(curve_wavelength <= 0):
        raise ValueError("wavelength must contain only positive values")

    differences = np.diff(curve_wavelength)
    if np.all(differences > 0):
        pass
    elif np.all(differences < 0):
        curve_wavelength = curve_wavelength[::-1]
    else:
        raise ValueError("wavelength must be strictly monotonic")

    if isinstance(resolving_power, u.Quantity):
        if not resolving_power.unit.is_equivalent(u.dimensionless_unscaled):
            raise u.UnitsError("resolving_power must be dimensionless")
        curve_resolving_power = np.asarray(
            resolving_power.to_value(u.dimensionless_unscaled)
        )
    else:
        curve_resolving_power = np.asarray(resolving_power)

    if curve_resolving_power.ndim != 1:
        raise ValueError("resolving_power must be a one-dimensional array")
    if curve_resolving_power.shape != curve_wavelength.shape:
        raise ValueError("wavelength and resolving_power must have matching shapes")
    if np.issubdtype(curve_resolving_power.dtype, np.bool_):
        raise TypeError("resolving_power must contain real values")
    if np.iscomplexobj(curve_resolving_power):
        raise TypeError("resolving_power must contain real values")
    try:
        curve_resolving_power = curve_resolving_power.astype(float)
    except (TypeError, ValueError) as exc:
        raise TypeError("resolving_power must contain real values") from exc
    if not np.all(np.isfinite(curve_resolving_power)):
        raise ValueError("resolving_power must contain only finite values")
    if np.any(curve_resolving_power <= 0):
        raise ValueError("resolving_power must contain only positive values")

    if differences[0] < 0:
        curve_resolving_power = curve_resolving_power[::-1]

    spectrum_values = np.asarray(spectrum_wavelength.to_value(u.AA), dtype=float)
    spectrum_minimum = np.min(spectrum_values)
    spectrum_maximum = np.max(spectrum_values)
    spectrum_ascending = np.sort(spectrum_values)
    blue_tolerance = 1e-6 * (
        spectrum_ascending[1] - spectrum_ascending[0]
    )
    red_tolerance = 1e-6 * (
        spectrum_ascending[-1] - spectrum_ascending[-2]
    )
    blue_gap = curve_wavelength[0] - spectrum_minimum
    red_gap = spectrum_maximum - curve_wavelength[-1]
    if 0.0 < blue_gap <= blue_tolerance:
        curve_wavelength[0] = spectrum_minimum
        blue_gap = 0.0
    if 0.0 < red_gap <= red_tolerance:
        curve_wavelength[-1] = spectrum_maximum
        red_gap = 0.0
    misses_blue_edge = blue_gap > 0.0
    misses_red_edge = red_gap > 0.0
    if misses_blue_edge or misses_red_edge:
        raise ValueError(
            "The resolving-power curve must cover the full wavelength range "
            "of the input spectrum; extrapolation is not supported"
        )

    return curve_wavelength, curve_resolving_power


def _build_gaussian_convolution_plan(
    wavelength,
    *,
    delta_lambda=None,
    resolving_power=None,
    validate_sampling=True,
):
    """Build reusable coordinate and kernel information for Gaussian smoothing."""
    if (delta_lambda is None) == (resolving_power is None):
        raise ValueError("Specify exactly one resolution mode")

    wave = np.asarray(wavelength.to_value(u.AA), dtype=float)
    if wave.ndim != 1 or wave.size < 2:
        raise ValueError("The wavelength axis must contain at least two points")
    if not np.all(np.isfinite(wave)):
        raise ValueError("The wavelength axis must contain only finite values")

    differences = np.diff(wave)
    if np.all(differences > 0):
        order = np.arange(wave.size)
    elif np.all(differences < 0):
        order = np.arange(wave.size - 1, -1, -1)
    else:
        raise ValueError("The wavelength axis must be strictly monotonic")

    wave_ascending = wave[order]
    if resolving_power is None:
        coordinate = wave_ascending
        coordinate_fwhm = delta_lambda
        logarithmic = False
    else:
        if np.any(wave_ascending <= 0):
            raise ValueError(
                "Wavelengths must be positive for resolving-power convolution"
            )
        coordinate = np.log(wave_ascending)
        coordinate_fwhm = 2.0 * np.arcsinh(1.0 / (2.0 * resolving_power))
        logarithmic = True

    coordinate_differences = np.diff(coordinate)
    maximum_spacing = np.max(coordinate_differences)
    required_fwhm = _MIN_SAMPLES_PER_FWHM * maximum_spacing
    if validate_sampling and coordinate_fwhm < required_fwhm:
        resolution_name = (
            "resolving power" if logarithmic else "wavelength resolution"
        )
        raise ValueError(
            f"Requested {resolution_name} is under-sampled by the input grid: "
            f"the target FWHM in the convolution coordinate is "
            f"{coordinate_fwhm:.6g}, but at least {required_fwhm:.6g} is "
            f"required for {_MIN_SAMPLES_PER_FWHM} samples per FWHM."
        )

    span = coordinate[-1] - coordinate[0]
    target_spacing = min(
        coordinate_fwhm / _SAMPLES_PER_FWHM,
        np.min(coordinate_differences),
    )
    interval_count_float = span / target_spacing
    maximum_temporary_points = (
        _MAX_TEMPORARY_WORKING_BYTES
        // _ESTIMATED_BYTES_PER_TEMPORARY_POINT
    )
    if (
        not np.isfinite(interval_count_float)
        or interval_count_float + 1 > maximum_temporary_points
    ):
        estimated_mib = (
            (interval_count_float + 1)
            * _ESTIMATED_BYTES_PER_TEMPORARY_POINT
            / 1024**2
        )
        raise ValueError(
            "Temporary convolution grid is impractical: the estimated "
            f"working set is {estimated_mib:.1f} MiB, exceeding the "
            f"{_MAX_TEMPORARY_WORKING_BYTES / 1024**2:.0f} MiB safety limit."
        )

    interval_count = max(1, int(np.ceil(interval_count_float)))
    uniform_coordinate = np.linspace(
        coordinate[0], coordinate[-1], interval_count + 1
    )
    uniform_spacing = uniform_coordinate[1] - uniform_coordinate[0]
    sigma_pixels = coordinate_fwhm * _FWHM_TO_SIGMA / uniform_spacing
    kernel_points = int(np.ceil(8.0 * sigma_pixels)) + 1
    estimated_bytes = (
        uniform_coordinate.size * _ESTIMATED_BYTES_PER_TEMPORARY_POINT
        + kernel_points * np.dtype(float).itemsize
    )
    if estimated_bytes > _MAX_TEMPORARY_WORKING_BYTES:
        raise ValueError(
            "Temporary convolution grid is impractical: the estimated "
            f"working set is {estimated_bytes / 1024**2:.1f} MiB, exceeding "
            f"the {_MAX_TEMPORARY_WORKING_BYTES / 1024**2:.0f} MiB safety limit."
        )

    return {
        "coordinate": coordinate,
        "logarithmic": logarithmic,
        "order": order,
        "uniform_coordinate": uniform_coordinate,
        "sigma_pixels": sigma_pixels,
        "wave_ascending": wave_ascending,
    }


def _build_variable_resolving_power_plan(
    wavelength,
    curve_wavelength,
    curve_resolving_power,
):
    """Build a Gaussian convolution plan for sampled resolving power."""
    if np.all(curve_resolving_power == curve_resolving_power[0]):
        return _build_gaussian_convolution_plan(
            wavelength,
            resolving_power=curve_resolving_power[0],
        )

    wave = np.asarray(wavelength.to_value(u.AA), dtype=float)
    if wave.ndim != 1 or wave.size < 2:
        raise ValueError("The wavelength axis must contain at least two points")
    if not np.all(np.isfinite(wave)):
        raise ValueError("The wavelength axis must contain only finite values")

    differences = np.diff(wave)
    if np.all(differences > 0):
        order = np.arange(wave.size)
    elif np.all(differences < 0):
        order = np.arange(wave.size - 1, -1, -1)
    else:
        raise ValueError("The wavelength axis must be strictly monotonic")

    wave_ascending = wave[order]
    if np.any(wave_ascending <= 0):
        raise ValueError(
            "Wavelengths must be positive for resolving-power convolution"
        )
    coordinate = np.log(wave_ascending)
    coordinate_differences = np.diff(coordinate)

    resolving_power_at_samples = np.interp(
        wave_ascending,
        curve_wavelength,
        curve_resolving_power,
    )
    maximum_interval_resolving_power = np.maximum(
        resolving_power_at_samples[:-1],
        resolving_power_at_samples[1:],
    )
    interior_curve = (
        (curve_wavelength > wave_ascending[0])
        & (curve_wavelength < wave_ascending[-1])
    )
    interior_indices = np.searchsorted(
        wave_ascending,
        curve_wavelength[interior_curve],
        side="right",
    ) - 1
    valid_indices = interior_indices < maximum_interval_resolving_power.size
    np.maximum.at(
        maximum_interval_resolving_power,
        interior_indices[valid_indices],
        curve_resolving_power[interior_curve][valid_indices],
    )

    interval_fwhm = 2.0 * np.arcsinh(
        1.0 / (2.0 * maximum_interval_resolving_power)
    )
    under_sampled = interval_fwhm < (
        _MIN_SAMPLES_PER_FWHM * coordinate_differences
    )
    if np.any(under_sampled):
        index = np.flatnonzero(under_sampled)[0]
        raise ValueError(
            "Requested resolving power is under-sampled by the input grid "
            f"near {wave_ascending[index]:.6g} Angstrom: the target FWHM "
            f"in log wavelength is {interval_fwhm[index]:.6g}, but at least "
            f"{_MIN_SAMPLES_PER_FWHM * coordinate_differences[index]:.6g} "
            f"is required for {_MIN_SAMPLES_PER_FWHM} samples per FWHM."
        )

    curve_in_range = (
        (curve_wavelength > wave_ascending[0])
        & (curve_wavelength < wave_ascending[-1])
    )
    metric_wavelength = np.unique(
        np.concatenate(
            (wave_ascending, curve_wavelength[curve_in_range])
        )
    )
    metric_coordinate = np.log(metric_wavelength)
    metric_resolving_power = np.interp(
        metric_wavelength,
        curve_wavelength,
        curve_resolving_power,
    )
    metric_fwhm = 2.0 * np.arcsinh(
        1.0 / (2.0 * metric_resolving_power)
    )
    resolution_coordinate = np.zeros(metric_coordinate.size)
    resolution_coordinate[1:] = np.cumsum(
        0.5
        * (1.0 / metric_fwhm[:-1] + 1.0 / metric_fwhm[1:])
        * np.diff(metric_coordinate)
    )
    sigma = 2.0 * np.arcsinh(0.5 / resolving_power_at_samples) * _FWHM_TO_SIGMA
    support = _VARIABLE_KERNEL_RADIUS_SIGMA * sigma
    # The adaptive edges are uniform in resolution_coordinate. Count the
    # intersected cells there, before allocating a potentially very large grid.
    left = np.interp(coordinate - support, metric_coordinate, resolution_coordinate)
    right = np.interp(coordinate + support, metric_coordinate, resolution_coordinate)
    total = resolution_coordinate[-1]
    maximum_points = _MAX_TEMPORARY_WORKING_BYTES // _ESTIMATED_BYTES_PER_TEMPORARY_POINT
    # Prefer the refined grid. At the resource limits retain the coarser
    # plans supported by earlier releases, using the same guards at each level.
    for samples_per_fwhm in _VARIABLE_GRID_DENSITIES:
        requested = np.ceil(samples_per_fwhm * total)
        if not np.isfinite(requested) or requested + 1 > maximum_points:
            continue
        interval_count = max(1, int(requested))
        starts = np.floor((left / total) * interval_count).astype(int)
        starts = np.minimum(starts, interval_count - 1)
        stops = np.ceil((right / total) * interval_count).astype(int)
        stops = np.maximum(stops, starts + 1)
        counts = stops - starts
        kernel_nonzeros = int(np.sum(counts, dtype=np.int64))
        estimated_bytes = (
            (kernel_nonzeros + 2 * wave_ascending.size) * _ESTIMATED_BYTES_PER_SPARSE_NONZERO
            + (wave_ascending.size + interval_count + 1 + metric_coordinate.size)
            * _ESTIMATED_BYTES_PER_TEMPORARY_POINT
        )
        if (
            kernel_nonzeros <= _MAX_VARIABLE_KERNEL_NONZEROS
            and estimated_bytes <= _MAX_TEMPORARY_WORKING_BYTES
        ):
            break
    else:
        raise ValueError(
            "Variable resolving-power convolution exceeds the work or memory safety limit. "
            "Supply a more compact spectrum or a more smoothly varying resolving-power curve."
        )

    if samples_per_fwhm < _VARIABLE_GRID_DENSITIES[0]:
        warnings.warn(
            f"Using {samples_per_fwhm} adaptive cells per FWHM to keep the "
            "convolution within its work and memory limits. A smaller padded "
            "wavelength interval can allow finer sampling.",
            UserWarning,
            stacklevel=3,
        )

    adaptive_edges = np.interp(
        np.linspace(0.0, total, interval_count + 1),
        resolution_coordinate,
        metric_coordinate,
    )
    adaptive_centers = 0.5 * (adaptive_edges[:-1] + adaptive_edges[1:])

    from scipy.sparse import csc_matrix
    from scipy.special import ndtr

    indptr = np.empty(wave_ascending.size + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(kernel_nonzeros, dtype=np.int32)
    weights = np.empty(kernel_nonzeros, dtype=float)
    for source_index, (start, stop) in enumerate(zip(starts, stops)):
        destination_indices = np.arange(start, stop, dtype=np.int32)
        data_start = indptr[source_index]
        data_stop = indptr[source_index + 1]
        indices[data_start:data_stop] = destination_indices
        edge_offsets = (
            adaptive_edges[start : stop + 1] - coordinate[source_index]
        ) / sigma[source_index]
        source_weights = np.diff(ndtr(edge_offsets))
        source_weights /= np.sum(source_weights)
        weights[data_start:data_stop] = source_weights

    kernel_matrix = csc_matrix(
        (weights, indices, indptr),
        shape=(adaptive_centers.size, wave_ascending.size),
    )

    input_edges = np.empty(wave_ascending.size + 1)
    input_edges[0] = coordinate[0]
    input_edges[-1] = coordinate[-1]
    input_edges[1:-1] = 0.5 * (coordinate[:-1] + coordinate[1:])
    input_widths = np.diff(input_edges)
    adaptive_widths = np.diff(adaptive_edges)
    output_matrix = _build_density_interpolation_matrix(
        adaptive_centers,
        adaptive_widths,
        coordinate,
        input_widths,
    )
    adaptive_coverage = np.asarray(output_matrix.sum(axis=0)).reshape(-1)
    source_coverage = np.asarray(adaptive_coverage @ kernel_matrix).reshape(-1)
    source_normalization = 1.0 / source_coverage

    return {
        "coordinate": coordinate,
        "input_widths": input_widths,
        "kernel_matrix": kernel_matrix,
        "logarithmic": True,
        "order": order,
        "output_matrix": output_matrix,
        "source_normalization": source_normalization,
        "variable": True,
        "wave_ascending": wave_ascending,
    }


def _build_density_interpolation_matrix(
    source_coordinate,
    source_widths,
    destination_coordinate,
    destination_widths,
):
    """Return a sparse linear interpolation from source to destination mass."""
    from scipy.sparse import csr_matrix

    upper_indices = np.searchsorted(
        source_coordinate,
        destination_coordinate,
        side="right",
    )
    interior = (upper_indices > 0) & (
        upper_indices < source_coordinate.size
    )
    row_counts = np.where(interior, 2, 1)
    indptr = np.empty(destination_coordinate.size + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_counts, out=indptr[1:])
    indices = np.empty(indptr[-1], dtype=np.int32)
    weights = np.empty(indptr[-1], dtype=float)

    row_starts = indptr[:-1]
    blue = upper_indices == 0
    red = upper_indices == source_coordinate.size
    indices[row_starts[blue]] = 0
    weights[row_starts[blue]] = (
        destination_widths[blue] / source_widths[0]
    )
    indices[row_starts[red]] = source_coordinate.size - 1
    weights[row_starts[red]] = (
        destination_widths[red] / source_widths[-1]
    )

    upper = upper_indices[interior]
    lower = upper - 1
    fractions = (
        destination_coordinate[interior] - source_coordinate[lower]
    ) / (source_coordinate[upper] - source_coordinate[lower])
    starts = row_starts[interior]
    indices[starts] = lower
    indices[starts + 1] = upper
    weights[starts] = (
        destination_widths[interior]
        * (1.0 - fractions)
        / source_widths[lower]
    )
    weights[starts + 1] = (
        destination_widths[interior]
        * fractions
        / source_widths[upper]
    )

    return csr_matrix(
        (weights, indices, indptr),
        shape=(destination_coordinate.size, source_coordinate.size),
    )


def _apply_gaussian_convolution_plan(flux, plan):
    """Apply a prepared Gaussian convolution plan to one spectral-density vector."""
    from astropy.convolution import Gaussian1DKernel, convolve

    values = np.asarray(flux, dtype=float)
    if values.ndim != 1 or values.size != plan["order"].size:
        raise ValueError(
            "Spectral values must be one-dimensional and match the wavelength axis"
        )

    values_ascending = values[plan["order"]]
    if plan.get("variable", False):
        density = plan["wave_ascending"] * values_ascending
        source_mass = (
            density
            * plan["input_widths"]
            * plan["source_normalization"]
        )
        adaptive_mass = plan["kernel_matrix"] @ source_mass
        output_mass = plan["output_matrix"] @ adaptive_mass
        output_density = output_mass / plan["input_widths"]
        output_ascending = output_density / plan["wave_ascending"]
        output = np.empty_like(output_ascending)
        output[plan["order"]] = output_ascending
        return output

    if plan["logarithmic"]:
        # d(lambda) = lambda d(ln(lambda)), so lambda times a per-wavelength
        # density (F_lambda or I_lambda) is the appropriate density to convolve
        # when preserving its wavelength integral in the continuous,
        # unbounded-domain limit.
        density = plan["wave_ascending"] * values_ascending
    else:
        density = values_ascending

    uniform_density = np.interp(
        plan["uniform_coordinate"],
        plan["coordinate"],
        density,
    )

    kernel = Gaussian1DKernel(plan["sigma_pixels"])
    convolved_density = convolve(uniform_density, kernel, boundary="extend")
    output_density = np.interp(
        plan["coordinate"],
        plan["uniform_coordinate"],
        convolved_density,
        left=convolved_density[0],
        right=convolved_density[-1],
    )

    if plan["logarithmic"]:
        output_ascending = output_density / plan["wave_ascending"]
    else:
        output_ascending = output_density

    output = np.empty_like(output_ascending)
    output[plan["order"]] = output_ascending
    return output


def _has_user_mask(spectrum):
    """True for a genuine mask; specutils' automatic mask of NaN flux is ignored.

    Unsupported ``observed_by(..., on_invalid="nan")`` bins are NaN outside
    ``valid_intervals``, so specutils masks exactly those samples
    automatically. That mask only repeats the coverage metadata, which the
    coverage-aware methods already use. Any other mask is a real mask.
    """
    mask = spectrum.mask
    if mask is None:
        return False
    covered = sample_coverage_mask(spectrum)
    mask = np.asarray(mask, dtype=bool)
    unsupported = ~covered
    return not (
        np.any(unsupported) and mask.shape == unsupported.shape
        and np.array_equal(mask, unsupported)
    )


def _validate_spectrum_convolution_state(spectrum):
    """Reject ancillary state that cannot be propagated scientifically."""
    require_continuous_coverage(spectrum)
    if _has_user_mask(spectrum):
        raise NotImplementedError(
            "Spectral convolution does not yet support masked spectra"
        )
    if spectrum.uncertainty is not None:
        raise NotImplementedError(
            "Spectral convolution does not yet propagate uncertainties"
        )


def _instrument_sampling(profile, wavelength, samples_per_resolution_element):
    """Validate sampling and split requested centers at detector boundaries."""
    from .instruments import _wavelength_values
    from synphot.binning import calculate_bin_edges

    if wavelength is not None and samples_per_resolution_element is not None:
        raise ValueError(
            "wavelength and samples_per_resolution_element are mutually exclusive"
        )
    # Explicit centers may use the profile's extended coverage; default and
    # generated sampling always use the recommended valid intervals.
    coverage_intervals = (
        profile.valid_intervals if wavelength is None else profile.explicit_intervals
    )
    intervals = coverage_intervals.to_value(u.um)
    if wavelength is not None:
        values = _wavelength_values(wavelength)
        if values.ndim != 1 or values.size < 2:
            raise ValueError(
                "wavelength must be a one-dimensional array with at least two samples"
            )
        if not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)):
            raise ValueError("wavelength must be strictly monotonic")
        if np.any(interval_membership(coverage_intervals, wavelength) < 0):
            raise ValueError(
                "Requested wavelength outside valid coverage or in a detector gap"
            )
    elif samples_per_resolution_element is not None:
        n = _validate_resolving_power(samples_per_resolution_element)
        estimated_points = n * np.max(profile.resolving_power) * np.sum(
            np.log(intervals[:, 1] / intervals[:, 0])
        )
        if (
            not np.isfinite(estimated_points)
            or estimated_points > _MAX_TEMPORARY_WORKING_BYTES // 64
        ):
            raise ValueError("Requested instrument sampling exceeds the memory safety limit")
    else:
        return [None] * len(intervals)

    targets = []
    for lower, upper in intervals:
        if wavelength is not None:
            selected = (values >= lower) & (values <= upper)
            if not np.any(selected):
                targets.append(None)
                continue
            target = wavelength[selected].copy()
        else:
            # Centers spaced by approximately lambda/(N R); leave half a
            # resolution-sampling step at each end for synphot's implicit bins.
            centers = []
            center = lower + lower / (
                2 * n * profile.resolving_power_at(lower * u.um)
            )
            while center < upper:
                step = center / (n * profile.resolving_power_at(center * u.um))
                if center + step / 2 > upper:
                    break
                centers.append(center)
                if len(centers) > _MAX_TEMPORARY_WORKING_BYTES // 64:
                    raise ValueError("Requested instrument sampling exceeds the memory safety limit")
                next_center = center + step
                if next_center <= center:
                    raise ValueError(
                        "Requested instrument sampling cannot be represented numerically"
                    )
                center = next_center
            target = np.array(centers) * u.um
        if len(target) < 2:
            raise ValueError("Resampling requires at least two centers in each requested interval")
        edges = calculate_bin_edges(np.sort(target)).to_value(u.um)
        if wavelength is None:
            # A varying R can move extrapolated half-bin edges slightly beyond
            # the nominal limits. Drop the affected generated end centers.
            while edges[0] < lower or edges[-1] > upper:
                start = int(edges[0] < lower)
                stop = len(target) - int(edges[-1] > upper)
                target = target[start:stop]
                if len(target) < 2:
                    raise ValueError(
                        "Resampling requires at least two centers in each requested interval"
                    )
                edges = calculate_bin_edges(target).to_value(u.um)
        if edges[0] < lower or edges[-1] > upper:
            raise ValueError(
                "Implicit resampling bin edges extend outside valid coverage; "
                "move centers inward"
            )
        targets.append(target)
    return targets


def _convolution_padding(profile, interval):
    """Bound contributing source kernels and their full normalization support.

    R is linear in wavelength in each calibration cell, so its minimum is at
    an endpoint. That minimum bounds the largest log-Gaussian radius throughout
    the cell, even for steep/nonmonotonic curves. First find all possible source
    centers whose four-sigma support reaches the output. Then retain their full
    support, so domain-edge source normalization cannot distort the output.
    This is conservative without assuming monotonic kernel reach or using a
    global minimum R. No flux or calibration is extrapolated.

    Returns ``None`` when the calibration does not cover the required padding.
    """
    coordinate = np.log(profile.wavelength.to_value(u.um))
    minimum_r = np.minimum(profile.resolving_power[:-1], profile.resolving_power[1:])
    radius = (
        _VARIABLE_KERNEL_RADIUS_SIGMA * _FWHM_TO_SIGMA
        * 2 * np.arcsinh(1 / (2 * minimum_r))
    )
    lower, upper = np.log(interval)
    source_lower = np.maximum(coordinate[:-1], lower - radius)
    source_upper = np.minimum(coordinate[1:], upper + radius)
    contributes = source_lower <= source_upper
    if not np.any(contributes):
        return None
    padded_lower = np.min(source_lower[contributes] - radius[contributes])
    padded_upper = np.max(source_upper[contributes] + radius[contributes])
    if padded_lower < coordinate[0] or padded_upper > coordinate[-1]:
        return None
    return np.exp(padded_lower), np.exp(padded_upper)


def _instrument_convolution_bounds(profile, interval):
    """Return padded source bounds, or raise if the calibration cannot cover them."""
    bounds = _convolution_padding(profile, interval)
    if bounds is None:
        raise ValueError(
            "Calibration does not cover the required convolution padding; "
            "extrapolation is not supported"
        )
    return bounds


class _BinSupport:
    """Per-bin instrument support for explicit wavelengths (``on_invalid="nan"``)."""

    def __init__(self, mode, wavelength, valid, n_center, n_edge, n_calibration,
                 intervals, targets, bin_edges):
        self.mode = mode
        self.wavelength = wavelength
        self.valid = valid
        self.n_center = n_center
        self.n_edge = n_edge
        self.n_calibration = n_calibration
        self.intervals = intervals
        self.targets = targets
        self.bin_edges = bin_edges

    @property
    def n_requested(self):
        return int(self.valid.size)

    @property
    def n_valid(self):
        return int(np.count_nonzero(self.valid))

    def _description(self):
        ranges = " and ".join(f"{a:.4g}\u2013{b:.4g}" for a, b in self.intervals)
        reasons = []
        if self.n_center:
            reasons.append(
                f"{self.n_center} with centers outside the supported intervals "
                "or in a detector gap"
            )
        if self.n_edge:
            reasons.append(
                f"{self.n_edge} with supported centers whose implicit bin edges "
                "extend beyond an interval or across a detector gap"
            )
        if self.n_calibration:
            reasons.append(
                f"{self.n_calibration} lacking resolving-power calibration for "
                "the required convolution padding"
            )
        return ranges, "; ".join(reasons)

    def warn(self):
        n_invalid = self.n_requested - self.n_valid
        if not n_invalid:
            return
        ranges, reasons = self._description()
        warnings.warn(
            f"{n_invalid} of {self.n_requested} requested wavelength bins are "
            f"outside supported coverage for {self.mode!r} ({ranges} \u00b5m): "
            f"{reasons}. Model fluxes at these bins have been set to NaN; use "
            "the result's valid_mask to select supported bins.",
            UserWarning, stacklevel=3,
        )

    def require_any(self):
        if not self.n_valid:
            ranges, reasons = self._description()
            raise ValueError(
                f"None of the {self.n_requested} requested wavelength bins are "
                f"supported for {self.mode!r} ({ranges} \u00b5m): {reasons}"
            )


def _classify_requested_bins(profile, wavelength):
    """Classify explicit centers using their complete original implicit bins.

    Edges are computed from the whole requested array before any exclusion,
    so excluding a bin never changes a neighbor's geometry. A bin is supported
    only if both edges lie in one explicit interval (no detector gap) and the
    calibration covers its convolution padding. Nothing is extrapolated.
    """
    from .instruments import _wavelength_values
    from synphot.binning import calculate_bin_edges

    values = _wavelength_values(wavelength)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(
            "wavelength must be a one-dimensional array with at least two samples"
        )
    if not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)):
        raise ValueError("wavelength must be strictly monotonic")
    descending = values[0] > values[-1]
    order = np.argsort(values)
    centers = values[order]
    edges = calculate_bin_edges(centers * u.um).to_value(u.um)
    lower, upper = edges[:-1], edges[1:]
    intervals = profile.explicit_intervals
    owner = interval_membership(intervals, lower * u.um, upper * u.um)
    center_owner = interval_membership(intervals, centers * u.um)
    calibrated = np.ones(centers.size, dtype=bool)
    for k in np.flatnonzero(owner >= 0):
        calibrated[k] = (
            _convolution_padding(profile, np.array([lower[k], upper[k]])) is not None
        )
    supported = (owner >= 0) & calibrated

    targets, bin_edges = [], []
    for index in range(len(intervals)):
        chosen = np.flatnonzero(supported & (owner == index))
        if not chosen.size:
            targets.append(None)
            bin_edges.append(None)
            continue
        if np.any(np.diff(chosen) != 1):
            raise ValueError(
                "Supported bins within a profile interval are not contiguous; "
                "the request cannot be processed without extrapolation"
            )
        target = wavelength[order[chosen]]
        targets.append(target[::-1] if descending else target)
        bin_edges.append(np.array([lower[chosen[0]], upper[chosen[-1]]]))

    valid = np.empty(centers.size, dtype=bool)
    valid[order] = supported
    return _BinSupport(
        profile.mode, wavelength, valid,
        int(np.count_nonzero(center_owner < 0)),
        int(np.count_nonzero((center_owner >= 0) & (owner < 0))),
        int(np.count_nonzero((owner >= 0) & ~calibrated)),
        intervals.to_value(u.um), targets, bin_edges,
    )


def _prepare_instrument_observation(
    axis, mode, wavelength, samples_per_resolution_element, on_invalid="raise"
):
    """Build shared convolution plans using real, calibration-covered padding.

    Returns ``(profile, operations, support)``; ``support`` is ``None`` unless
    ``on_invalid="nan"`` was requested with explicit wavelengths.
    """
    from .instruments import get_profile, _wavelength_values
    from synphot.binning import calculate_bin_edges

    _validate_on_invalid(on_invalid)
    profile = get_profile(mode)
    support = None
    if on_invalid == "nan" and wavelength is not None:
        if samples_per_resolution_element is not None:
            raise ValueError(
                "wavelength and samples_per_resolution_element are mutually exclusive"
            )
        support = _classify_requested_bins(profile, wavelength)
        support.require_any()
        targets = support.targets
    else:
        targets = _instrument_sampling(
            profile, wavelength, samples_per_resolution_element
        )
    wave = _wavelength_values(axis)
    if wave.ndim != 1 or wave.size < 2:
        raise ValueError("Input wavelength must have at least two samples")
    differences = np.diff(wave)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError("Input wavelength must be strictly monotonic")
    order = np.argsort(wave)
    ascending = wave[order]
    operations = []
    coverage_intervals = (
        profile.valid_intervals if wavelength is None else profile.explicit_intervals
    )
    for position, (interval, target) in enumerate(
        zip(coverage_intervals.to_value(u.um), targets)
    ):
        if wavelength is not None and target is None:
            continue
        lower, upper = interval
        # Explicit centers need only the kernels reaching their outermost
        # implicit bin edges; otherwise the whole nominal interval is produced.
        coverage = interval
        bin_edges = None
        if target is not None and wavelength is not None:
            if support is not None:
                # Edges of the complete requested array, not of the subset.
                bin_edges = coverage = support.bin_edges[position]
            else:
                edges = calculate_bin_edges(np.sort(target)).to_value(u.um)
                coverage = np.array([edges[0], edges[-1]])
        padded_lower, padded_upper = _instrument_convolution_bounds(profile, coverage)
        start = np.searchsorted(ascending, padded_lower, side="right") - 1
        stop = np.searchsorted(ascending, padded_upper, side="left") + 1
        if start < 0 or stop > len(wave):
            hint = (
                "; this is a source-model limitation, not an unsupported "
                "instrument bin, so on_invalid='nan' does not mask it: supply "
                "a source covering this range or request fewer edge bins"
                if support is not None else ""
            )
            raise ValueError(
                "Input spectrum must cover the requested output coverage plus convolution padding "
                f"({padded_lower:.8g}–{padded_upper:.8g} um, including bracketing samples)"
                + hint
            )
        indices = order[start:stop]
        # Use the input's orientation when preserving its sampling.
        if differences[0] < 0:
            indices = indices[::-1]
        working_axis = axis[indices]
        curve_aa, curve_r = _validate_resolving_power_curve(
            profile.wavelength, profile.resolving_power, working_axis
        )
        plan = _build_variable_resolving_power_plan(working_axis, curve_aa, curve_r)
        # Inclusive coverage must not lose an endpoint to roundoff when an
        # equivalent input axis has been converted between AA, nm, and um.
        tolerance = 8 * np.finfo(float).eps * upper
        selected = (
            (wave[indices] >= lower - tolerance)
            & (wave[indices] <= upper + tolerance)
        )
        if target is None and np.count_nonzero(selected) < 2:
            raise ValueError(
                "Valid interval contains fewer than two input wavelength samples"
            )
        operations.append(
            (indices, plan, selected, target, interval, bin_edges, coverage)
        )
    return profile, operations, support


def _check_instrument_source_resolution(metadata, profile, model_grid=None, explicit=False):
    """Use known metadata without inferring physical resolution from sampling."""
    if "instrument_profile" in metadata:
        warnings.warn(
            "Input already has instrument broadening; intrinsic widths are not removed",
            UserWarning, stacklevel=3,
        )
    native_r = metadata.get("native_resolving_power")
    if (
        native_r is None
        and (model_grid or metadata.get("source_library")) in ("sphinx-i", "sphinx")
    ):
        warnings.warn(
            "SPHINX is a low-resolution source; instrument broadening cannot "
            "recover missing resolution", UserWarning, stacklevel=3,
        )
    if native_r is not None:
        if isinstance(native_r, str):
            warnings.warn(
                f"Input native resolving power is {native_r}; verify it is much "
                "higher than the instrument R", UserWarning, stacklevel=3,
            )
        else:
            native_r = _validate_resolving_power(native_r)
            intervals = profile.explicit_intervals if explicit else profile.valid_intervals
            maximum_r = np.max(profile.resolving_power_at(intervals))
            for lower, upper in intervals:
                inside = (
                    (profile.wavelength >= lower) & (profile.wavelength <= upper)
                )
                if np.any(inside):
                    maximum_r = max(maximum_r, np.max(profile.resolving_power[inside]))
            if native_r <= maximum_r:
                raise ValueError(
                    "Known native resolving power is insufficient for this "
                    "instrument; deconvolution is not supported"
                )
            warnings.warn(
                "Finite native resolution is not corrected; input widths must "
                "be negligible", UserWarning, stacklevel=3,
            )


def _resampled_density(spectrum, wavelength):
    """Apply the validated synphot quadrature on ascending bin centers."""
    wave = spectrum.wavelength.to(u.AA)
    source = sp.spectrum.SourceSpectrum(
        sp.models.Empirical1D, points=wave, lookup_table=spectrum.flux.value, keep_neg=True
    )
    band = sp.spectrum.SpectralElement(
        sp.models.Empirical1D, points=wave, lookup_table=np.ones(wave.size) * u.one
    )
    obs = sp.observation.Observation(source, band, binset=wavelength.to(u.AA))
    return obs.binflux.value * spectrum.flux.unit


def _resample_to_bin_edges(spectrum, centers, edges):
    """Resample onto ``centers`` whose outer bin edges are exactly ``edges``.

    synphot derives implicit edges from the supplied centers, so the outer
    edges of a supported subset would otherwise be recomputed. Two virtual end
    centers, placed so the outer implicit edges equal ``edges`` and then
    discarded, preserve the geometry of the original requested array. Interior
    edges are midpoints of adjacent requested centers, as in the full array.
    """
    values = centers.to_value(u.um)
    padded = np.concatenate(
        [[2 * edges[0] - values[0]], values, [2 * edges[1] - values[-1]]]
    )
    if padded[0] <= 0:
        raise ValueError("Requested bin geometry cannot be represented")
    intervals = spectrum.valid_intervals
    if intervals is not None and np.any(
        interval_membership(intervals, edges[:1] * u.um, edges[1:] * u.um) < 0
    ):
        raise ValueError(
            "Bin edges exceed the source valid_intervals; extrapolation is not supported"
        )
    # Numerical spectrum without coverage metadata: virtual centers are not data.
    resampled = _resampled_density(spectrum, padded * u.um)
    return type(spectrum)(
        spectral_axis=centers.copy(), flux=resampled[1:-1].copy(),
        meta=copy.deepcopy(spectrum.meta),
    )


def _apply_instrument_operation(spectrum, profile, operation):
    indices, plan, selected, target = operation[:4]
    bin_edges = operation[5]
    if spectrum.flux.ndim != 1:
        raise ValueError("Instrument matching requires one-dimensional spectral flux")
    if not np.all(np.isfinite(spectrum.flux.value[indices])):
        raise ValueError(
            "Instrument matching requires finite source flux throughout the padded interval"
        )
    broadened = type(spectrum)(
        spectral_axis=spectrum.spectral_axis[indices].copy(),
        flux=(
            _apply_gaussian_convolution_plan(spectrum.flux.value[indices], plan)
            * spectrum.flux.unit
        ),
        meta=copy.deepcopy(spectrum.meta),
    )
    if target is None:
        result = type(spectrum)(
            spectral_axis=broadened.spectral_axis[selected].copy(),
            flux=broadened.flux[selected].copy(), meta=copy.deepcopy(broadened.meta),
        )
    else:
        # synphot integrates implicit bins. Keep all padded model samples until
        # after resampling, and normalize orientation explicitly.
        ascending_target = np.sort(target)
        if bin_edges is None:
            result = broadened.resample(ascending_target)
        else:
            result = _resample_to_bin_edges(broadened, ascending_target, bin_edges)
        if target[0] > target[-1]:
            result = type(spectrum)(
                spectral_axis=target.copy(), flux=result.flux[::-1].copy(),
                meta=copy.deepcopy(result.meta),
            )
    result.meta["instrument_profile"] = {
        "mode": profile.mode, "configuration": profile.configuration,
        "calibration_version": profile.calibration_version,
        "source_url": profile.source_url, "quality": profile.quality,
    }
    return result


def _bin_spectral_density(wavelength, values, center, width):
    """Return mean spectral density in explicit wavelength bins."""

    binned_values = []
    for cen, wid in zip(center, width):
        lower = cen - wid / 2.0
        upper = cen + wid / 2.0
        idx = np.where((wavelength >= lower) & (wavelength <= upper))
        if idx[0].size < 2:
            raise ValueError("Each bin needs at least two source samples")
        # Adjust for bins that are slightly wider than the sampled wavelength
        # range because of discretization of the wavelength grid.
        scale_factor = (upper - lower) / (
            wavelength[idx][-1] - wavelength[idx][0]
        )
        binned_value = (
            scale_factor
            * np.trapezoid(values[idx], wavelength[idx])
            / (upper - lower)
        )
        binned_values.append(binned_value)
    return u.Quantity(binned_values)


def _join_spectral_intervals(parts, metadata, descending=False):
    """Join valid samples, retaining explicit coverage rather than gap fillers."""
    unit = parts[0].spectral_axis.unit
    flux_unit = parts[0].flux.unit
    wave = np.concatenate([s.spectral_axis.to_value(unit) for s in parts])
    flux = np.concatenate([s.flux.to_value(flux_unit) for s in parts])
    order = np.argsort(wave)
    if descending:
        order = order[::-1]
    return type(parts[0])(
        spectral_axis=wave[order] * unit, flux=flux[order] * flux_unit,
        meta=metadata,
    )


def _finish_instrument_observation(
    parts, operations, descending, profile, support=None
):
    # Parts are private temporaries; the final Spectrum constructor copies
    # metadata with explicit coverage, so no intermediate deep copy is needed.
    metadata = parts[0].meta
    # ``valid_intervals`` is the coverage actually returned (the outer implicit
    # bin edges for explicit wavelengths); the profile keeps nominal bounds.
    metadata["valid_intervals"] = np.array([op[-1] for op in operations]) * u.um
    metadata["instrument_profile"]["valid_intervals_um"] = (
        profile.valid_intervals.to_value(u.um).tolist()
    )
    if profile.extended_intervals is not None:
        metadata["instrument_profile"]["extended_intervals_um"] = (
            profile.extended_intervals.to_value(u.um).tolist()
        )
    if support is not None:
        metadata["instrument_profile"]["requested_bins"] = support.n_requested
        metadata["instrument_profile"]["valid_bins"] = support.n_valid
    joined = _join_spectral_intervals(parts, metadata, descending)
    if support is None:
        return joined
    # Restore the complete requested axis: supported samples are a subsequence
    # of it in the same order; unsupported bins are NaN, never interpolated.
    flux = np.full(support.n_requested, np.nan, dtype=float)
    flux[support.valid] = joined.flux.value
    return type(joined)(
        spectral_axis=support.wavelength.copy(), flux=flux * joined.flux.unit,
        meta=joined.meta,
    )


def _require_sampled_density(spectrum, operation):
    if spectrum.flux.ndim != 1:
        raise ValueError(f"{operation} requires one-dimensional spectral flux")
    if _has_user_mask(spectrum) or spectrum.uncertainty is not None:
        raise NotImplementedError(f"{operation} does not propagate masks or uncertainties")


def _resample_with_coverage(spectrum, wavelength, taper):
    """Integrate each interval separately using the existing synphot method."""
    from synphot.binning import calculate_bin_edges

    intervals = spectrum.valid_intervals
    wave = np.asarray(wavelength.to_value(u.um))
    if (wave.ndim != 1 or wave.size < 2 or not np.all(np.isfinite(wave))
            or np.any(wave <= 0)
            or not (np.all(np.diff(wave) > 0) or np.all(np.diff(wave) < 0))):
        raise ValueError("wavelength must contain at least two finite positive, strictly monotonic centers")
    owners = interval_membership(intervals, wavelength)
    if np.any(owners < 0):
        raise ValueError("Requested wavelength outside valid coverage or in a detector gap")
    source_wave = spectrum.wavelength
    source_owners = interval_membership(intervals, source_wave)
    parts, coverage = [], []
    for index in range(len(intervals)):
        target = np.sort(wavelength[owners == index])
        if not len(target):
            continue
        if len(target) < 2:
            raise ValueError("Resampling requires at least two centers in each requested interval")
        edges = calculate_bin_edges(target)
        if np.any(interval_membership(intervals[index:index+1], edges[:-1], edges[1:]) < 0):
            raise ValueError("Implicit resampling bin edges extend outside valid coverage or across a detector gap")
        selected = source_owners == index
        axis = source_wave[selected]
        if axis.size < 2 or edges[0] < axis.min() or edges[-1] > axis.max():
            raise ValueError("Resampling bin edges exceed the sampled wavelength coverage; extrapolation is not supported")
        # Temporary numerical spectra need no observation metadata; restore
        # the original metadata once, on the joined result. Boolean selections
        # already own independent arrays.
        continuous = type(spectrum)(spectral_axis=axis, flux=spectrum.flux[selected])
        parts.append(continuous.resample(target, taper=taper))
        coverage.append([edges[0].to_value(u.um), edges[-1].to_value(u.um)])
    meta = copy.deepcopy(spectrum.meta)
    meta["valid_intervals"] = np.array(coverage) * u.um
    return _join_spectral_intervals(parts, meta, descending=wave[0] > wave[-1])


def _validate_bins(center, width):
    """Require a finite center and positive width for every wavelength bin."""
    if not isinstance(center, u.Quantity) or not isinstance(width, u.Quantity):
        raise TypeError("Bin centers and widths require wavelength quantities")
    centers = np.asarray(center.to_value(u.um))
    widths = np.asarray(width.to_value(u.um))
    if (centers.ndim != 1 or widths.shape != centers.shape or not centers.size
            or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)):
        raise ValueError("Bin centers and positive widths must be finite matching one-dimensional arrays")


def _bin_with_coverage(spectrum, center, width):
    """Validate explicit bin extents before invoking the existing integrator."""
    intervals = spectrum.valid_intervals
    _require_sampled_density(spectrum, "Binning")
    _validate_bins(center, width)
    if intervals is not None:
        lower, upper = center - width/2, center + width/2
        owners = interval_membership(intervals, lower, upper)
        if np.any(owners < 0):
            raise ValueError("Bin edges extend outside valid coverage or across a detector gap")
        source_owners = interval_membership(intervals, spectrum.wavelength)
        axes = [spectrum.wavelength[source_owners == i] for i in range(len(intervals))]
        for low, high, owner in zip(lower, upper, owners):
            axis = axes[owner]
            if axis.size < 2 or low < axis.min() or high > axis.max():
                raise ValueError("Bin edges exceed the sampled wavelength coverage; extrapolation is not supported")
            if np.count_nonzero((axis >= low) & (axis <= high)) < 2:
                raise ValueError("Each bin needs at least two source samples within its valid interval")
    return _bin_spectral_density(spectrum.wavelength, spectrum.flux, center, width)


def _binned_metadata(spectrum, center, width):
    """Record actual explicit-bin coverage, merging overlapping/touching bins."""
    # Both binned-result constructors deep-copy metadata on entry.
    meta = dict(spectrum.meta)
    if spectrum.valid_intervals is not None:
        bounds = np.column_stack(((center-width/2).to_value(u.um), (center+width/2).to_value(u.um)))
        merged = []
        for lower, upper in bounds[np.argsort(bounds[:, 0])]:
            if merged and lower <= merged[-1][1]:
                merged[-1][1] = max(upper, merged[-1][1])
            else:
                merged.append([lower, upper])
        meta["valid_intervals"] = np.array(merged)*u.um
    return meta


class Spectrum(SpecutilsSpectrum):
    """A stellar spectrum with units, based on ``specutils.Spectrum``.

    Create one from arrays or load a model with :meth:`from_grid` or
    :meth:`from_smitha2025`. For example, construct a small spectrum
    from three measured flux densities.

    >>> import astropy.units as u
    >>> from speclib import Spectrum
    >>> spec = Spectrum(spectral_axis=[500, 501, 502] * u.nm,
    ...                 flux=[1.0, 0.9, 1.0] * u.erg / (u.s * u.cm**2 * u.AA))

    Parameters
    ----------
    spectral_axis : astropy.units.Quantity
        Monotonic spectral coordinates. Use wavelengths for spectral processing.
    flux : astropy.units.Quantity
        Flux density at each sample. Resampling, binning and convolution
        assume a one-dimensional density per unit wavelength.
    meta : dict, optional
        Source and observation metadata. To declare coverage, supply
        ``valid_intervals`` as an ordered, disjoint (n, 2) wavelength quantity.
    **kwargs : dict
        Other ``specutils.Spectrum`` options. With an explicit axis the spectral
        dimension defaults to last. FITS WCS inputs move it last by default.
        Use ``spectral_axis_index`` or ``move_spectral_axis`` to override.

    Attributes
    ----------
    spectral_axis : astropy.units.Quantity
        Spectral coordinates in the supplied units.
    wavelength : astropy.units.Quantity
        Spectral axis expressed as wavelengths.
    flux : astropy.units.Quantity
        Sampled densities with units.
    meta : dict
        Metadata including source parameters for library spectra and
        ``instrument_profile`` for matched spectra.
    model_grid : str
        Library selector when source metadata identify a library.
    grid_points : dict
        Library axes on :meth:`from_grid` results.
    grid_teffs : numpy.ndarray
        Library temperatures in kelvin.
    grid_loggs : numpy.ndarray
        Library log g values in cgs.
    grid_metallicities : numpy.ndarray
        Library metallicities in dex.
    model_set : str
        Selected set on MPS-ATLAS models returned by :meth:`from_grid`.
    """

    def __init__(self, **kwargs):
        if kwargs.get("spectral_axis") is not None:
            kwargs.setdefault("spectral_axis_index", -1)
        if isinstance(kwargs.get("wcs"), WCS):
            kwargs.setdefault("move_spectral_axis", "last")
        super().__init__(**kwargs)
        # Derived spectra carry their library identity in the copied metadata.
        source = self.meta.get("source_library")
        if isinstance(source, str):
            self.model_grid = utils._normalize_model_grid(source, historical=True)
            if self.model_grid != source:
                self.meta = copy.deepcopy(self.meta)
                self.meta["source_library"] = self.model_grid
        intervals = intervals_from_meta(self.meta)
        if intervals is not None:
            outside = interval_membership(intervals, self.wavelength) < 0
            # Unsupported ``observed_by(..., on_invalid="nan")`` bins keep their
            # requested wavelength but must carry NaN, never a physical flux.
            if np.any(outside) and not np.all(
                np.isnan(np.asarray(self.flux.value, dtype=float)[..., outside])
            ):
                raise ValueError("Spectrum samples lie outside explicit valid_intervals")
            self.meta = copy.deepcopy(self.meta)
            self.meta["valid_intervals"] = intervals

    @property
    def valid_mask(self):
        """Boolean mask of samples with valid predictions.

        ``True`` where the wavelength lies inside ``valid_intervals``; always
        all ``True`` without explicit coverage. Bins left unsupported by
        ``observed_by(..., on_invalid="nan")`` are ``False`` and hold NaN flux.
        Use it to select the model and aligned observations together, for
        example ``flux[valid_mask]``. The mask is derived from coverage, not
        from the flux values.
        """
        return sample_coverage_mask(self)

    @property
    def valid_intervals(self):
        """Explicit wavelength coverage as a detached Quantity, or ``None``.

        Stored in ``meta['valid_intervals']``. Gaps are never inferred from
        wavelength spacing. The ``speclib`` methods preserve these limits, but
        arbitrary inherited specutils operations are not coverage-aware.
        """
        intervals = intervals_from_meta(self.meta)
        return None if intervals is None else intervals.copy()

    @classmethod
    def from_smitha2025(cls, stellar_type, component="quiet"):
        """Load a discrete Smitha et al. (2025) surface-component spectrum.

        Parameters
        ----------
        stellar_type : {"G2V", "K0V", "M0V"}
            Stellar simulation to select. Selection is case-insensitive.
        component : {"quiet", "photosphere", "spot", "penumbra", "umbra"}, optional
            Exact released surface component. ``"photosphere"`` is an alias
            for ``"quiet"``.

        Returns
        -------
        Spectrum
            The selected source product in ascending Angstrom and
            ``erg / (s cm2 Angstrom)`` units.

        Notes
        -----
        These spectra are discrete products of separate 3D MHD simulations.
        Select an exact stellar type and surface component. Published component
        effective temperatures are stored in ``meta`` to describe the models.
        """

        wavelength, flux, metadata = utils.load_smitha2025_spectrum(
            stellar_type, component
        )
        return cls(spectral_axis=wavelength, flux=flux, meta=metadata)

    @classmethod
    def from_grid(
        cls,
        teff,
        logg,
        metallicity=UNSET,
        alpha=0.0,
        wavelength=None,
        wl_min=None,
        wl_max=None,
        model_grid="phoenix-aces",
        interpolate=False,
        verbose=False,
        *,
        co_ratio=None,
        cloud_model=None,
        mixing_length=None,
        cloud_opacity=None,
        feh=UNSET,
        mh=UNSET,
    ):
        """
        Load a model spectrum from a library.

        Parameters
        ----------
        teff : float
            Effective temperature in kelvin.

        logg : float
            Base-10 logarithm of the surface gravity in cm s⁻².

        metallicity : float, optional
            Native metallicity coordinate (default 0): [Fe/H] for PHOENIX-ACES,
            [M/H] for NewEra, SPHINX, and MPS-ATLAS. SPHINX filenames label
            [M/H] as ``logZ``. ``speclib`` does not convert between [Fe/H] and [M/H].

        feh, mh : float, optional
            Explicit native aliases: ``feh`` for PHOENIX-ACES, ``mh`` for [M/H]
            grids. Using the wrong native alias raises ``ValueError``.
            Supply only one coordinate form; no abundance conversion is made.

        alpha : float, optional
            NewEra [alpha/Fe] in dex (default 0). This selects a fixed model
            slice and is not an interpolation dimension.

        co_ratio : float, optional
            Elemental C/O number ratio, required for both SPHINX libraries.

        cloud_model : str, optional
            Required for SPHINX II. Select 'condensate' or 'gray'.

        mixing_length : float, optional
            Gray SPHINX II mixing length in pressure scale heights (0.5 or
            1.0). Omit for the condensate product.

        cloud_opacity : float, optional
            Gray SPHINX II log10 opacity in cm²/g. Omit for condensates.
            Available values depend on mixing length and C/O.

        wavelength : `~astropy.units.Quantity`, optional
            Target bin centers for resampling after any wavelength cut.

        wl_min : `~astropy.units.Quantity`, optional
            Inclusive lower wavelength limit.

        wl_max : `~astropy.units.Quantity`, optional
            Inclusive upper wavelength limit.

        model_grid : str, optional
            Model-library selector (default: ``"phoenix-aces"``).

        verbose : bool, optional
            Show download information where available.

        interpolate : bool, optional
            Interpolate linearly along each stellar axis when ``True``. The
            default ``False`` selects the nearest available model in the fixed
            slice. A ``UserWarning`` names the requested and returned
            parameters when they differ.

        Returns
        -------
        spec : `~speclib.Spectrum`
            Surface flux density in erg s⁻¹ cm⁻² Å⁻¹. Native samples are
            returned in ascending Å unless ``wavelength`` sets the output axis.

        Raises
        ------
        ValueError
            Invalid coordinates, incompatible selections or missing
            interpolation corners.
        FileNotFoundError
            A required library file or native combination is unavailable.
        NotImplementedError
            Unrecognized model selector.

        Notes
        -----
        See the :doc:`library reference </models/index>` for selectors,
        download sizes and wavelength conventions. SPHINX I needs a prior
        :func:`~speclib.download_sphinx_grid` call. Other archive-backed
        libraries fetch missing data on demand.
        """
        model_grid = utils._normalize_model_grid(model_grid, validate=True)
        mps_atlas_set = utils.MPS_ATLAS_SELECTORS.get(model_grid)

        metallicity = resolve_metallicity(
            metallicity, model_grid, feh=feh, mh=mh, default=0.0
        )
        if not np.all(np.isfinite([teff, logg, metallicity, alpha])):
            raise ValueError("Model coordinates must be finite")
        requested_model = teff, logg, metallicity
        selected_metallicity = None

        # Define grid points. SPHINX is sparse, so derive the selected C/O slice
        # from the exact filenames in the extracted V4 archive.
        sphinx_combinations = None
        mps_atlas_combinations = None
        _validate_model_options(model_grid, co_ratio, alpha)
        selection = select_slice(model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity)
        if model_grid == "sphinx-i":
            grid_points, sphinx_combinations, co_ratio = _sphinx_grid_slice(
                co_ratio
            )
        elif mps_atlas_set is not None:
            _validate_mps_atlas_ranges(
                teff,
                logg,
                metallicity,
                utils.GRID_POINTS[model_grid],
                mps_atlas_set,
            )
            grid_points, mps_atlas_combinations = _mps_atlas_grid_slice(
                mps_atlas_set
            )
            _validate_mps_atlas_ranges(
                teff, logg, metallicity, grid_points, mps_atlas_set
            )
        elif selection is None:
            grid_points = utils.GRID_POINTS[model_grid]
        if selection is None:
            grid_teffs = grid_points["grid_teffs"]
            grid_loggs = grid_points["grid_loggs"]
            grid_metallicities = grid_points["grid_metallicities"]
            axes = grid_teffs, grid_loggs, grid_metallicities
            query = teff, logg, metallicity
            if interpolate and not model_grid.startswith("newera-"):
                _require_bracket(query, axes, model_grid)

        if model_grid == "phoenix-aces":
            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg/(s * cm^3)")
            cache_dir = utils.get_library_root() / "phoenix"
            cache_dir.mkdir(parents=True, exist_ok=True)

            # The convention of the PHOENIX model grids is that
            # [Fe/H] = 0.0 is written as a negative number.
            if metallicity == 0:
                metallicity = -0.0

            # Load the wavelength array
            wave_local_path = cache_dir / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
            try:
                wave_lib = fits.getdata(wave_local_path)
            except FileNotFoundError:
                wave_remote_path = f"{utils._PHOENIX_FTP}/HiResFITS/{wave_local_path.name}"
                utils.download_file(wave_remote_path, wave_local_path, verbose)
                wave_lib = fits.getdata(wave_local_path)

            model_in_grid = all(value in axis for value, axis in zip(query, axes))
            if not interpolate:
                points = np.array(list(product(*axes)))
                for index in np.argsort(_grid_distances(points, query), kind="stable"):
                    teff, logg, metallicity = points[index]
                    fname = utils._PHOENIX_FILENAME.format(teff, logg, metallicity)
                    flux = utils.load_flux_array(fname, cache_dir, utils._PHOENIX_FTP)
                    if flux is not None:
                        break
                else:
                    raise ValueError("No available PHOENIX-ACES models")
            elif not model_in_grid:
                bounds = _interpolation_bounds(axes, query)
                flux_dict = {}
                for tt, gg, ff in product(*bounds):
                    fname = utils._PHOENIX_FILENAME.format(tt, gg, ff)
                    corner = utils.load_flux_array(fname, cache_dir, utils._PHOENIX_FTP)
                    if corner is None:
                        raise utils._UnavailableModel(f"Missing PHOENIX-ACES interpolation corner {fname}")
                    flux_dict.setdefault(tt, {}).setdefault(gg, {})[ff] = corner
                flux = utils.trilinear_interpolate(flux_dict, bounds, query)

            else:
                # Load the flux array
                fname = utils._PHOENIX_FILENAME.format(teff, logg, metallicity)
                flux = utils.load_flux_array(fname, cache_dir, utils._PHOENIX_FTP)
                if flux is None:
                    raise utils._UnavailableModel(f"Missing PHOENIX-ACES model {fname}")

        elif model_grid == "newera-hsr":
            import h5py

            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg / (s * cm^3)")
            cache_dir = utils.get_library_root() / "newera"
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Ensure metallicity is float-compatible with naming convention
            if metallicity == 0:
                metallicity = -0.0

            on_backbone = all(value in axis for value, axis in zip(query, axes))
            native_entries = utils.load_newera_model_list(cache_dir=cache_dir)["entries"]
            native_key = utils._normalize_newera_key(teff, logg, metallicity, alpha)
            model_in_grid = native_key in native_entries

            def load_flux_from_h5(teff_, logg_, metallicity_):
                local_path = utils.download_newera_file(
                    teff_, logg_, metallicity_, alpha, cache_dir=cache_dir
                )
                with h5py.File(local_path, "r") as h5:
                    # Wavelengths in vacuum Ångströms
                    wl = h5["PHOENIX_SPECTRUM/wl"][:]

                    # Flux is log10(F_lambda) in erg / (s cm² cm)
                    log_flux = h5["PHOENIX_SPECTRUM/flux"][:]
                    flux_per_cm = 10**log_flux

                return wl, flux_per_cm

            if not model_in_grid and not interpolate:
                points = np.array(sorted(k[:3] for k in native_entries if k[3] == alpha))
                if not points.size:
                    raise ValueError(f"No native NewEra models with alpha={alpha}")
                teff, logg, metallicity = points[_nearest_available_index(points, query)]
                native_key = (teff, logg, metallicity, alpha)
                model_in_grid = True

            if not model_in_grid and on_backbone:
                raise FileNotFoundError(f"No native NewEra model for {native_key}")

            if not model_in_grid:
                _require_bracket(query, axes, model_grid)
                wave_lib, flux = _interpolate_model_spectra(
                    _interpolation_bounds(axes, query), query, load_flux_from_h5, model_grid
                )
            else:
                teff, logg, metallicity, alpha = native_key
                wave_lib, flux = load_flux_from_h5(teff, logg, metallicity)
                selected_metallicity = native_key[2]

        elif model_grid in utils.NEWERA_TARBALLS:
            grid_name = model_grid
            lib_wave_unit = u.nm
            lib_flux_unit = u.W / (u.m**2 * u.nm)

            def load_flux(teff_, logg_, metallicity_, alpha_=0.0):
                return utils.load_newera_flux_array(
                    teff_, logg_, metallicity_, alpha_, grid_name
                )

            def load_wave(teff_, logg_, metallicity_, alpha_=0.0):
                return utils.load_newera_wavelength_array(
                    teff_, logg_, metallicity_, alpha_, grid_name
                )

            if interpolate:
                selected_metallicity, bounds = _select_newera_reduced_models(
                    teff, logg, metallicity, alpha, grid_name,
                    (grid_teffs, grid_loggs, grid_metallicities),
                )
                model_in_grid = selected_metallicity is not None
                if model_in_grid:
                    wave_lib = load_wave(teff, logg, selected_metallicity, alpha)
                else:
                    teff_bds, logg_bds, metallicity_bds = bounds
            else:
                try:
                    wave_lib = load_wave(teff, logg, metallicity, alpha)
                except (utils._UnavailableModel, FileNotFoundError):
                    teff, logg, metallicity = utils._nearest_reduced_model(grid_name, alpha, query, axes)
                    wave_lib = load_wave(teff, logg, metallicity, alpha)
                model_in_grid = True

            if model_in_grid and not interpolate:
                selected_metallicity = utils._newera_reduced_metallicity(metallicity)

            if not model_in_grid:
                flux_dict = {}
                wave_lib = None
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            wave_lib = _common_axis(wave_lib, load_wave(tt, gg, ff, alpha), model_grid)
                            flux_dict[tt][gg][ff] = load_flux(tt, gg, ff, alpha)

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            else:
                flux = load_flux(teff, logg, selected_metallicity, alpha)

        elif model_grid in ("drift-phoenix", "nextgen-solar"):
            lib_wave_unit = u.AA
            lib_flux_unit = u.erg / (u.s * u.cm**2 * u.AA)
            cache_dir = utils.get_library_root() / model_grid

            def native_path(t, g, m):
                if model_grid == "drift-phoenix":
                    m = -0.0 if m == 0 else m
                    return cache_dir / f"lte_{t:4.0f}_{g:0.1f}{m:+0.1f}.7.dat.txt"
                return cache_dir / f"lte{t:05.0f}_{g:+0.1f}_{m:+.1f}_NextGen-solar.dat"

            if not interpolate:
                points = np.array([point for point in product(*axes) if native_path(*point).is_file()])
                if not points.size:
                    raise FileNotFoundError(f"No cached {model_grid} models under {cache_dir}")
                teff, logg, metallicity = points[_nearest_available_index(points, query)]
            query = teff, logg, metallicity

            def load_spectrum(t, g, m):
                return np.loadtxt(native_path(t, g, m), unpack=True)

            wave_lib, flux = _interpolate_model_spectra(
                _interpolation_bounds(axes, query), query, load_spectrum, model_grid
            )

        elif selection is not None:
            lib_wave_unit = u.micron
            lib_flux_unit = u.W / u.m**3
            axes = tuple(selection.axes.values())
            query, nodes = _sphinx_ii_nodes(
                (teff, logg, metallicity), axes, selection.points, interpolate
            )
            teff, logg, metallicity = query
            fluxes = {}
            wave_lib = None
            for tt, gg, mm in nodes:
                wave, flux = selection.read((tt, gg, mm))
                if wave_lib is None:
                    wave_lib = wave
                elif not np.array_equal(wave, wave_lib):
                    raise ValueError("SPHINX II interpolation corners have different wavelength grids.")
                fluxes.setdefault(tt, {}).setdefault(gg, {})[mm] = flux
            if len(nodes) > 1:
                flux = utils.trilinear_interpolate(fluxes, axes, query)

        elif model_grid == "sphinx-i":
            lib_wave_unit = u.micron
            lib_flux_unit = u.Unit("W/(m^2 * m)")

            def load_wave_flux(teff_, logg_, metallicity_):
                wavelength_, flux_ = utils.load_sphinx_spectrum(
                    teff_, logg_, metallicity_, co_ratio
                )
                return (
                    wavelength_.to_value(lib_wave_unit),
                    flux_.to_value(lib_flux_unit),
                )

            model_in_grid = all(value in axis for value, axis in zip(query, axes))
            requested = np.array([teff, logg, metallicity], dtype=float)
            exact_combinations = sphinx_combinations[:, :3]
            model_in_grid = model_in_grid and np.any(
                np.all(np.isclose(exact_combinations, requested), axis=1)
            )
            if not model_in_grid and not interpolate:
                nearest_index = _nearest_available_index(
                    exact_combinations, requested
                )
                teff, logg, metallicity = exact_combinations[nearest_index]
                model_in_grid = True
            if model_in_grid:
                wave_lib, flux = load_wave_flux(teff, logg, metallicity)
            else:
                wave_lib, flux = _interpolate_model_spectra(
                    _interpolation_bounds(axes, query), query, load_wave_flux, "SPHINX"
                )

        elif mps_atlas_set is not None:
            lib_wave_unit = u.AA
            lib_flux_unit = u.erg / (u.s * u.cm**2 * u.AA)

            def load_wave_flux(teff_, logg_, metallicity_):
                wavelength_, flux_ = utils.load_mps_atlas_spectrum(
                    teff_, logg_, metallicity_, mps_atlas_set
                )
                return (
                    wavelength_.to_value(lib_wave_unit),
                    flux_.to_value(lib_flux_unit),
                )

            requested = np.array([teff, logg, metallicity], dtype=float)
            exact_combinations = mps_atlas_combinations[:, :3]
            model_in_grid = np.any(
                np.all(
                    np.isclose(
                        exact_combinations, requested, rtol=0.0, atol=1e-8
                    ),
                    axis=1,
                )
            )
            if not model_in_grid and not interpolate:
                nearest_index = _nearest_available_index(
                    exact_combinations, requested
                )
                teff, logg, metallicity = exact_combinations[nearest_index]
                model_in_grid = True

            if model_in_grid:
                wave_lib, flux = load_wave_flux(teff, logg, metallicity)
            else:
                try:
                    wave_lib, flux = _interpolate_model_spectra(
                        _interpolation_bounds(axes, query), query, load_wave_flux, "MPS-ATLAS"
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot interpolate this MPS-ATLAS {mps_atlas_set} "
                        "point because the selected set lacks a required "
                        f"corner model: {exc}"
                    ) from exc

        # Load `~speclib.Spectrum` object
        spec = cls(
            spectral_axis=wave_lib * lib_wave_unit,
            flux=flux * lib_flux_unit,
        )
        # Ensure spectra are ordered correctly.
        idx_order = np.argsort(spec.wavelength)
        spec = cls(
            spectral_axis=spec.wavelength[idx_order], flux=spec.flux[idx_order]
        )
        # Change to default units
        default_wave_unit = u.AA
        default_flux_unit = u.Unit("erg/(s * cm^2 * angstrom)")
        spec = cls(
            spectral_axis=spec.spectral_axis.to(default_wave_unit),
            flux=spec.flux.to(default_flux_unit),
        )

        # Crop to wavelength min and max, if given
        if not all(v is None for v in [wl_min, wl_max]):
            spec = spec.select_wavelength(wl_min, wl_max)

        # Resample the spectrum to the desired wavelength array
        if wavelength is not None:
            spec = spec.resample(wavelength)

        spec.model_grid = model_grid
        spec.meta.update(
            source_library=model_grid, teff=float(teff), logg=float(logg),
            metallicity=float(metallicity if selected_metallicity is None else selected_metallicity),
        )
        if not interpolate:
            returned_model = tuple(spec.meta[key] for key in ("teff", "logg", "metallicity"))
            _warn_nearest_model(model_grid, requested_model, returned_model, stacklevel=2)
        if model_grid in METALLICITY_TYPES:
            spec.meta["metallicity_type"] = METALLICITY_TYPES[model_grid]
        axes = selection.axes if selection is not None else grid_points
        spec.grid_points = {name: axis.copy() for name, axis in axes.items()}
        spec.grid_teffs = spec.grid_points["grid_teffs"]
        spec.grid_loggs = spec.grid_points["grid_loggs"]
        spec.grid_metallicities = spec.grid_points["grid_metallicities"]
        if selection is not None:
            spec.meta.update(
                selection.meta, source_files=tuple(selection.members[node] for node in nodes)
            )
        if model_grid.startswith("newera-"):
            spec.meta["alpha"] = float(alpha)
        if model_grid == "sphinx-i":
            spec.meta["co_ratio"] = float(co_ratio)
        if mps_atlas_set is not None:
            spec.model_set = mps_atlas_set
            spec.meta["model_set"] = mps_atlas_set

        return spec

    def redden(self, *, av=None, ebv=None, rv=3.1, law="G23", on_invalid="raise"):
        r"""Apply foreground extinction to a sampled spectrum.

        Parameters
        ----------
        av, ebv : float or magnitude Quantity, optional
            Supply exactly one nonnegative value in magnitudes. Speclib uses
            :math:`A_V = R_V E(B-V)`.
        rv : float or dimensionless Quantity, optional
            Total-to-selective extinction ratio. Defaults to 3.1.
        law : {"G23", "F99", "CCM89", "O94"}, optional
            Extinction law. See :func:`~speclib.extinction_curve` for the
            wavelength and :math:`R_V` limits.
        on_invalid : {"raise", "nan"}, optional
            Raise by default for wavelengths outside the law's domain.
            ``"nan"`` warns, masks those samples and sets their flux and
            uncertainty to NaN. The law's limits intersect any explicit
            :attr:`valid_intervals`. At least one supported sample is required.

        Returns
        -------
        Spectrum
            An independent spectrum of the same type, scaled by
            :math:`10^{-0.4 A_\lambda}`. Standard deviations, variances and
            inverse variances scale for fixed dust parameters. Other uncertainty
            types raise ``NotImplementedError``. Zero extinction returns an
            unchanged copy on the full axis.

        Notes
        -----
        Apply extinction before convolution or binning. Each nonzero operation
        appends its parameters and software version to ``meta["extinction"]``.
        A prior catalog value is retained as the first item in the list.
        """
        return _apply_extinction(self, "redden", av, ebv, rv, law, on_invalid)

    def deredden(self, *, av=None, ebv=None, rv=3.1, law="G23", on_invalid="raise"):
        r"""Remove foreground extinction by dividing by :math:`10^{-0.4 A_\lambda}`.

        Supply the same dust parameters as for :meth:`redden`. The returned
        spectrum follows the same coverage and uncertainty conventions.
        Small transmissions amplify measurement errors.
        """
        return _apply_extinction(self, "deredden", av, ebv, rv, law, on_invalid)

    def _with_scaled_flux(self, factor):
        """Scale along the spectral dimension, preserving the WCS and subclass."""
        shape = [1] * self.data.ndim
        shape[self.spectral_axis_index] = factor.size
        factor = factor.reshape(shape)
        result = copy.deepcopy(self)
        # NDData.data is read-only. Replace its backing array so float32
        # models gain precision and aliases in metadata retain their values.
        result._data = self.data * factor
        if np.any(np.isnan(factor)):
            invalid = np.broadcast_to(np.isnan(factor), self.shape)
            result.mask = invalid.copy() if self.mask is None else self.mask | invalid
        uncertainty = result.uncertainty
        if uncertainty is not None:
            # Scale in two steps to avoid squaring very small transmissions.
            if isinstance(uncertainty, StdDevUncertainty):
                uncertainty.array = uncertainty.array * factor
            elif isinstance(uncertainty, VarianceUncertainty):
                uncertainty.array = uncertainty.array * factor * factor
            elif isinstance(uncertainty, InverseVariance):
                uncertainty.array = uncertainty.array / factor / factor
            else:
                raise NotImplementedError(f"Cannot scale {type(uncertainty).__name__}")
        return result

    @u.quantity_input(wavelength=u.AA)
    def resample(self, wavelength, taper=False):
        """
        Resample a per-wavelength spectral density.

        Parameters
        ----------
        wavelength : `~astropy.units.Quantity`
            At least two positive, strictly monotonic wavelength-bin centers.
        taper : bool, optional
            Use zero flux beyond the sampled range in the full-bin mean.
            By default bins must be supported. A center at a source endpoint
            uses the mean over the available part of its bin.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
             Bin means on the requested axis, preserving the input class.

        Notes
        -----
        Explicit ``valid_intervals`` are processed independently. Centers and
        implicit bin edges must stay inside valid, sampled coverage, even with
        ``taper=True``. At least two centers per requested interval are needed.
        """
        _require_sampled_density(self, "Resampling")
        if self.valid_intervals is not None:
            return _resample_with_coverage(self, wavelength, taper)
        from synphot.binning import calculate_bin_edges

        values = wavelength.to_value(self.wavelength.unit)
        if (values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values))
                or np.any(values <= 0) or not (
                    np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0))):
            raise ValueError("wavelength requires at least two positive, monotonic centers")
        order = slice(None) if values[0] < values[-1] else slice(None, None, -1)
        centers = values[order]
        edges = calculate_bin_edges(centers * self.wavelength.unit).value
        source = self.wavelength.value
        if source.size < 2:
            raise ValueError("Resampling requires at least two source samples")
        ascending = slice(None) if source[0] < source[-1] else slice(None, None, -1)
        source = source[ascending]
        low, high = source[0], source[-1]
        eps = 4 * np.finfo(float).eps
        partial = ((edges[:-1] < low * (1 - eps)) | (edges[1:] > high * (1 + eps)))
        at_end = np.isclose(centers, low, rtol=eps, atol=0) | np.isclose(centers, high, rtol=eps, atol=0)
        # Centers at native endpoints represent the available half-bin.
        if not taper and np.any(partial & ~at_end):
            raise ValueError("Resampling bin edges exceed sampled wavelength coverage")
        flux = _resampled_density(self, wavelength[order])
        for i in np.flatnonzero(partial):
            left, right = max(edges[i], low), min(edges[i + 1], high)
            if right <= left:
                flux[i] = 0 * flux.unit
                continue
            knots = np.r_[left, source[(source > left) & (source < right)], right]
            density = np.interp(knots, source, self.flux.value[ascending])
            width = edges[i + 1] - edges[i] if taper else right - left
            flux[i] = np.trapezoid(density, knots) / width * flux.unit
        return type(self)(spectral_axis=wavelength.copy(), flux=flux[order],
                          meta=copy.deepcopy(self.meta))

    @u.quantity_input(wl_min=u.AA, wl_max=u.AA)
    def select_wavelength(self, wl_min=None, wl_max=None):
        """Return the samples within an inclusive wavelength interval.

        Parameters
        ----------
        wl_min, wl_max : `~astropy.units.Quantity`, optional
            Inclusive lower and upper wavelength limits. An omitted limit uses
            the corresponding edge of the spectrum.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A new spectrum of the input class with the corresponding mask,
            uncertainty and coverage, when present.
        """
        if wl_min is None:
            wl_min = self.wavelength.min()
        if wl_max is None:
            wl_max = self.wavelength.max()
        if wl_min > wl_max:
            raise ValueError("wl_min must not exceed wl_max")
        if self.flux.ndim != 1:
            raise ValueError("Wavelength selection requires a one-dimensional spectrum")
        selected = (self.wavelength >= wl_min) & (self.wavelength <= wl_max)
        if not np.any(selected):
            raise ValueError("The requested interval contains no wavelength samples")
        metadata = copy.deepcopy(self.meta)
        if self.valid_intervals is not None:
            metadata["valid_intervals"] = clipped_intervals(
                self.valid_intervals, wl_min, wl_max, self.wavelength[selected]
            )
        mask = None if self.mask is None else self.mask[selected].copy()
        # Once cropped to supported samples, a coverage-only mask flags nothing.
        if mask is not None and not np.any(mask) and not _has_user_mask(self):
            mask = None
        return type(self)(
            spectral_axis=self.wavelength[selected],
            flux=self.flux[selected],
            mask=mask,
            uncertainty=None if self.uncertainty is None else copy.deepcopy(self.uncertainty[selected]),
            meta=metadata,
        )

    @u.quantity_input(delta_lambda=u.AA)
    def regularize(self, delta_lambda=None):
        """
        Resample a spectrum to a regularly spaced wavelength grid.

        Parameters
        ----------
        delta_lambda : `~astropy.units.Quantity`, optional
            Target spacing of the new wavelength grid. Defaults to the smallest
            spacing in the original grid. Without explicit coverage, the output
            includes both endpoints with floor(span / spacing) samples.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A new spectrum in the original wavelength order. With
            explicit coverage, only complete bins fit inside the samples.

        Raises
        ------
        ValueError
            Discontinuous coverage, invalid spacing or fewer than two centers.
        """
        require_continuous_coverage(self)
        wave = self.wavelength
        if wave.size < 2:
            raise ValueError("Regularization requires at least two samples")
        if delta_lambda is None:
            delta_lambda = np.min(np.abs(np.diff(wave)))
        step = _validate_delta_lambda(delta_lambda)
        wave_aa = wave.to_value(u.AA)
        ratio = np.ptp(wave_aa) / step
        # Round only unit-conversion noise at an integer number of steps.
        nearest = np.rint(ratio)
        if abs(ratio - nearest) <= 4 * np.spacing(ratio):
            ratio = nearest
        count = int(np.floor(ratio))
        if count < 2:
            raise ValueError("Regularization requires at least two output centers")
        if self.valid_intervals is not None:
            centers = (wave_aa.min() + (np.arange(count) + 0.5) * step) * u.AA
            if wave[0] > wave[-1]:
                centers = centers[::-1]
            return self.resample(centers)
        regular_grid = np.linspace(wave[0].value, wave[-1].value, count) * wave.unit
        return self.resample(regular_grid)

    def set_spectral_resolution(self, delta_lambda):
        """
        Return a spectrum with constant Gaussian wavelength resolution.

        Parameters
        ----------
        delta_lambda : `~astropy.units.Quantity`
            Positive scalar Gaussian FWHM with wavelength units.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A new spectrum on the original spectral axis. The input spectrum is
            not modified.

        Notes
        -----
        The intrinsic input line width is assumed to be negligible relative to
        ``delta_lambda``. No deconvolution or correction for finite input
        resolution is performed. The input must provide at least two samples
        per requested FWHM across every wavelength interval. Internally, the
        temporary grid has at least ten samples per FWHM and is no coarser than
        the finest input interval.

        The endpoint density extends beyond each boundary. Features within
        four Gaussian standard deviations of an endpoint can lose flux.
        Masks and uncertainties raise ``NotImplementedError``.
        """
        _validate_spectrum_convolution_state(self)
        delta_lambda_value = _validate_delta_lambda(delta_lambda)
        plan = _build_gaussian_convolution_plan(
            self.wavelength,
            delta_lambda=delta_lambda_value,
        )
        convolved_flux = _apply_gaussian_convolution_plan(self.flux.value, plan)
        return type(self)(
            spectral_axis=self.spectral_axis.copy(),
            flux=convolved_flux * self.flux.unit,
            meta=copy.deepcopy(self.meta),
        )

    def set_spectral_resolving_power(self, resolving_power):
        """Return a spectrum broadened to constant resolving power.

        Parameters
        ----------
        resolving_power : float or `~astropy.units.Quantity`
            Positive scalar resolving power, :math:`R = \\lambda/\\Delta\\lambda`.
            A quantity must be dimensionless.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A new spectrum on the original spectral axis. The input spectrum is
            not modified.

        Notes
        -----
        Convolution is evaluated on a uniform log-wavelength grid. To use the
        physical wavelength-density measure, ``lambda * X_lambda`` is
        convolved, where ``X_lambda`` is either flux or specific intensity,
        and the result is divided by wavelength afterward. This preserves the
        wavelength integral in the continuous, unbounded-domain limit; finite
        boundaries and numerical remapping limit exact conservation.

        The stationary Gaussian therefore applies to the density per
        logarithmic wavelength interval. Expressed per unit wavelength, an
        isolated feature has a log-normal-like profile with slight asymmetry
        in linear wavelength. This distinction is small at ordinary
        astronomical resolving powers. The input must provide at least two
        samples per requested log-wavelength FWHM across every interval.

        The intrinsic input line width is assumed to be negligible relative to
        the requested broadening. Use :meth:`set_variable_resolving_power`
        for a varying curve. Endpoint extension affects features within
        four Gaussian standard deviations of a boundary. Masks and
        uncertainties raise ``NotImplementedError``.
        """
        _validate_spectrum_convolution_state(self)
        resolving_power_value = _validate_resolving_power(resolving_power)
        plan = _build_gaussian_convolution_plan(
            self.wavelength,
            resolving_power=resolving_power_value,
        )
        convolved_flux = _apply_gaussian_convolution_plan(self.flux.value, plan)
        return type(self)(
            spectral_axis=self.spectral_axis.copy(),
            flux=convolved_flux * self.flux.unit,
            meta=copy.deepcopy(self.meta),
        )

    def set_variable_resolving_power(self, wavelength, resolving_power):
        """Return a spectrum broadened to wavelength-dependent resolving power.

        Parameters
        ----------
        wavelength : `~astropy.units.Quantity`
            Strictly monotonic wavelengths sampling the resolving-power curve.
            The curve must cover the full wavelength range of the spectrum.
        resolving_power : array-like or `~astropy.units.Quantity`
            Positive dimensionless resolving power values corresponding to
            ``wavelength``.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A new spectrum on the original spectral axis. The input spectrum is
            not modified.

        Notes
        -----
        Resolving power is linearly interpolated between the supplied samples;
        extrapolation is not supported. The curve is intended to vary smoothly
        relative to the local resolution element. Each input wavelength is
        broadened by a source-centered Gaussian using the wavelength-coordinate
        and spectral-density conventions of
        :meth:`set_spectral_resolving_power`. The intrinsic input line width is
        assumed negligible, and the output wavelength sampling is unchanged.
        Each interval needs at least two samples per target FWHM.
        A ``UserWarning`` reports a reduction from 80 to 40 or 20 adaptive
        cells per FWHM. If the coarsest calculation still exceeds the
        resource limits, the call raises ``ValueError``. See the
        :doc:`accuracy and sampling discussion </user_guide/resolution>`.
        """
        _validate_spectrum_convolution_state(self)
        curve_wavelength, curve_resolving_power = (
            _validate_resolving_power_curve(
                wavelength,
                resolving_power,
                self.wavelength,
            )
        )
        plan = _build_variable_resolving_power_plan(
            self.wavelength,
            curve_wavelength,
            curve_resolving_power,
        )
        convolved_flux = _apply_gaussian_convolution_plan(self.flux.value, plan)
        return type(self)(
            spectral_axis=self.spectral_axis.copy(),
            flux=convolved_flux * self.flux.unit,
            meta=copy.deepcopy(self.meta),
        )

    def observed_by(
        self, mode: str | InstrumentProfile, *, wavelength: u.Quantity | None = None,
        samples_per_resolution_element: float | None = None,
        on_invalid: str = "raise",
    ) -> "Spectrum":
        """Match a nominal Gaussian instrument profile and valid coverage.

        Parameters
        ----------
        mode : str or speclib.InstrumentProfile
            Case-insensitive hierarchical identifier or resolved profile.
        wavelength : astropy.units.Quantity, optional
            Explicit resampling centers. Centers and their implicit bin edges
            must lie in valid coverage. No detector gap is interpolated across.
            The source and calibration need only cover the kernels reaching
            these bin edges, not the full profile (see Notes).
        samples_per_resolution_element : float, optional
            Generate approximately this many centers per local FWHM. Mutually
            exclusive with ``wavelength``. To use detector pixel centers,
            supply ``wavelength``.
        on_invalid : {"raise", "nan"}, optional
            Handling of explicit ``wavelength`` bins outside instrument
            support. ``"raise"`` (default) raises ``ValueError`` if any bin is
            unsupported. ``"nan"`` models the supported bins, returns NaN for
            the others, and issues one ``UserWarning``; it raises if no bin is
            supported. Ignored without ``wavelength``. See Notes.

        Returns
        -------
        Spectrum or SpecificIntensitySpectrum
            Independent spectrum of the input class, with instrument metadata,
            :attr:`valid_intervals` and :attr:`valid_mask`. The default keeps
            source samples within the profile. Explicit centers retain their
            order and set the returned coverage to the modeled bin extents.

        Raises
        ------
        ValueError
            Invalid mode or sampling, insufficient source or calibration
            coverage, or no supported bins.
        NotImplementedError
            A user mask or uncertainty is present.

        Notes
        -----
        Convolution precedes detector selection. Supply a continuous source
        with negligible intrinsic width and enough padding around each
        requested region. No correction for finite input resolution,
        throughput or noise is applied.

        Strict sampling infers edges within each profile interval. With
        ``on_invalid="nan"``, edges come from the entire original array.
        Each bin must fit in one interval with calibrated kernel support.
        Exclusions leave NaNs and trigger one warning. The instrument
        metadata record ``requested_bins`` and ``valid_bins`` in this mode.
        Source coverage and sampling errors always raise. See the
        :doc:`instrument guide </user_guide/instrument_profiles>`.
        """
        _validate_spectrum_convolution_state(self)
        profile, operations, support = _prepare_instrument_observation(
            self.wavelength, mode, wavelength, samples_per_resolution_element,
            on_invalid,
        )
        _check_instrument_source_resolution(
            self.meta, profile, getattr(self, "model_grid", None),
            explicit=wavelength is not None,
        )
        results = tuple(
            _apply_instrument_operation(self, profile, operation)
            for operation in operations
        )
        axis = self.spectral_axis if wavelength is None else wavelength
        observed = _finish_instrument_observation(
            results, operations, descending=axis[0] > axis[-1], profile=profile,
            support=support,
        )
        if support is not None:
            support.warn()
        return observed

    @u.quantity_input(center=u.AA, width=u.AA)
    def bin(self, center, width):
        """
        Measure mean flux densities in explicit wavelength bins.

        Parameters
        ----------
        center : `~astropy.units.Quantity`
            One-dimensional wavelength-bin centers.

        width : `~astropy.units.Quantity`
            Positive full widths with the same shape as the centers.

        Returns
        -------
        `~speclib.BinnedSpectrum`
            One mean density per bin, in the input unit. Centers and positive
            full widths must be matching one-dimensional arrays.

        Notes
        -----
        The trapezoidal mean spans the first and last samples inside each
        bin. At least two samples are required. There is no interpolation
        to the edges. With explicit coverage, bins must lie in a valid, sampled
        interval. Gap-straddling bins are rejected, including valid centers
        whose edges enter a gap. Result coverage is the union of bin extents.

        """
        binned_fluxes = _bin_with_coverage(self, center, width)
        return BinnedSpectrum(center, width, binned_fluxes,
                              meta=_binned_metadata(self, center, width))


class BinnedSpectrum(object):
    """Mean flux densities in explicit rectangular wavelength channels.

    Parameters
    ----------
    center : `~astropy.units.Quantity`
        One-dimensional wavelength-bin centers.

    width : `~astropy.units.Quantity`
        Positive full widths with the same shape as the centers.

    flux : `~astropy.units.Quantity` or array-like
        Mean flux density in each bin. Include units when constructing
        a spectrum directly.
    meta : dict, optional
        Metadata copied into the result.

    Attributes
    ----------
    center : `~astropy.units.Quantity`
        The centers of the wavelength bins.

    width : `~astropy.units.Quantity`
        The widths of the wavelength bins.

    lower : `~astropy.units.Quantity`
        The lower bounds of the wavelength bins.

    upper : `~astropy.units.Quantity`
        The upper bounds of the wavelength bins.

    flux : `~astropy.units.Quantity`
        Mean density per channel in the input unit.
    meta : dict
        Source metadata and any declared coverage.
    """

    @u.quantity_input(center=u.AA, width=u.AA)
    def __init__(self, center, width, flux, meta=None):
        _validate_bins(center, width)
        if np.shape(flux) != center.shape:
            raise ValueError("Provide one flux value per bin")
        self.center = center.copy()
        self.width = width.copy()
        self.lower = center - width / 2.0
        self.upper = center + width / 2.0
        self.flux = flux
        self.meta = copy.deepcopy(meta) if meta is not None else {}

    @property
    def valid_intervals(self):
        """Source coverage restrictions; individual bin extents remain explicit."""
        intervals = intervals_from_meta(self.meta)
        return None if intervals is None else intervals.copy()


class BinnedSpecificIntensitySpectrum(object):
    """Specific intensity averaged into explicit wavelength intervals.

    Instances are returned by :meth:`SpecificIntensitySpectrum.bin`. The
    ``intensity`` values retain their per-steradian spectral-density unit.

    Parameters
    ----------
    center, width : `~astropy.units.Quantity`
        Wavelength-bin centers and full widths, with wavelength units.
    intensity : `~astropy.units.Quantity`
        Mean specific intensity in each bin, with per-wavelength,
        per-steradian units, such as ``erg / (s cm2 sr Angstrom)``.
    meta : dict, optional
        Metadata copied into the result.

    Attributes
    ----------
    center : astropy.units.Quantity
        Wavelength-bin centers.
    width : astropy.units.Quantity
        Full bin widths.
    lower : astropy.units.Quantity
        Lower bin edges.
    upper : astropy.units.Quantity
        Upper bin edges.
    intensity : astropy.units.Quantity
        One mean specific intensity per bin.
    meta : dict
        Copied source metadata and any declared coverage.
    """

    @u.quantity_input(center=u.AA, width=u.AA)
    def __init__(self, center, width, intensity, meta=None):
        if not isinstance(intensity, u.Quantity):
            raise TypeError("intensity must be an astropy Quantity")
        intensity_unit = u.erg / (u.s * u.cm**2 * u.sr * u.AA)
        if not intensity.unit.is_equivalent(intensity_unit):
            raise u.UnitsError(
                "intensity must be a spectral specific-intensity density "
                "with a per-steradian unit"
            )
        _validate_bins(center, width)
        if np.shape(intensity) != center.shape:
            raise ValueError("Provide one intensity value per bin")
        self.center = center.copy()
        self.width = width.copy()
        self.lower = center - width / 2.0
        self.upper = center + width / 2.0
        self.intensity = intensity
        self.meta = {} if meta is None else copy.deepcopy(meta)

    @property
    def valid_intervals(self):
        """Source coverage restrictions; individual bin extents remain explicit."""
        intervals = intervals_from_meta(self.meta)
        return None if intervals is None else intervals.copy()


class SpecificIntensitySpectrum(Spectrum):
    """Specific intensity at one disk position.

    Values represent :math:`I_\\lambda(\\mu)` and must have a per-wavelength,
    per-steradian unit. Use :attr:`intensity` to access them.

    Parameters
    ----------
    spectral_axis : `~astropy.units.Quantity`
        Spectral coordinate.
    intensity : `~astropy.units.Quantity`, optional
        Specific intensity per unit wavelength and solid angle.
    flux : `~astropy.units.Quantity`, optional
        Compatibility alias used when copying spectra. Prefer ``intensity``.
        Specify only one of ``intensity`` and ``flux``.
    **kwargs : dict
        Other arguments passed to ``specutils.Spectrum``.

    Notes
    -----
    The inherited :attr:`~speclib.Spectrum.flux` contains the same values
    as :attr:`intensity`, including the inverse steradian. Use
    :meth:`from_library` for native intensity models. The flux loaders
    ``from_grid`` and ``from_smitha2025`` are unavailable on this class.
    """

    def __init__(self, *, spectral_axis=None, intensity=None, flux=None, **kwargs):
        if intensity is not None and flux is not None:
            raise TypeError("Specify only one of intensity or flux")
        values = intensity if intensity is not None else flux
        intensity_unit = u.erg / (u.s * u.cm**2 * u.sr * u.AA)
        if values is None and "data" in kwargs:
            # Upstream slicing first reconstructs the subclass through NDData's
            # ``data``/``unit`` path, before making a final copy with
            # explicit ``flux`` and ``spectral_axis`` quantities.
            super().__init__(**kwargs)
            values = self.flux
        else:
            if not isinstance(values, u.Quantity):
                raise TypeError("intensity must be an astropy Quantity")
            if spectral_axis is None:
                raise TypeError("spectral_axis must be provided")
            super().__init__(spectral_axis=spectral_axis, flux=values, **kwargs)
        if not values.unit.is_equivalent(intensity_unit):
            raise u.UnitsError(
                "SpecificIntensitySpectrum requires a per-wavelength "
                "specific-intensity unit including sr^-1"
            )

    def __getitem__(self, item):
        """Slice while preserving specific-intensity semantics."""

        if isinstance(item, (list, np.ndarray)):
            selector = np.asarray(item)
            if selector.dtype == np.bool_:
                if selector.shape != self.wavelength.shape:
                    raise IndexError(
                        "Boolean index must match the wavelength-axis shape"
                    )
                return type(self)(
                    spectral_axis=self.wavelength[selector],
                    intensity=self.intensity[selector],
                    mask=None if self.mask is None else self.mask[selector].copy(),
                    uncertainty=None if self.uncertainty is None else copy.deepcopy(self.uncertainty[selector]),
                    meta=copy.deepcopy(self.meta),
                )
        return super().__getitem__(item)

    @property
    def intensity(self):
        """Specific-intensity spectral density (the semantic flux alias)."""

        return self.flux

    @classmethod
    def from_grid(cls, *args, **kwargs):
        """Reject flux-library construction for an intensity spectrum."""

        del args, kwargs
        raise TypeError(
            "SpecificIntensitySpectrum cannot be loaded from a flux-oriented "
            "Spectrum grid; use SpecificIntensitySpectrum.from_library."
        )

    @classmethod
    def from_smitha2025(cls, *args, **kwargs):
        """Reject disk-integrated Smitha flux construction."""

        del args, kwargs
        raise TypeError(
            "Smitha et al. (2025) products are disk-integrated flux spectra; "
            "load them with Spectrum.from_smitha2025."
        )

    @classmethod
    def from_library(
        cls,
        library,
        *,
        model,
        metallicity=0.0,
        magnetic_state="ssd",
        mu,
        library_root=None,
    ):
        """Load one spectrum at an exact native disk position.

        Parameters
        ----------
        library : str
            Specific-intensity library. Currently ``"kostogryz2026"``.
        model : str
            Native stellar-model selector.
        metallicity : float, optional
            Exact native [M/H].
        magnetic_state : str, optional
            Native magnetic simulation state.
        mu : float or `~astropy.units.Quantity`
            Exact native value of :math:`\\mu=\\cos\\theta`.
        library_root : str or path-like, optional
            Base model-cache directory.

        Returns
        -------
        SpecificIntensitySpectrum
            The selected specific-intensity spectrum.
        """

        grid = SpecificIntensityGrid.from_library(
            library,
            model=model,
            metallicity=metallicity,
            magnetic_state=magnetic_state,
            library_root=library_root,
        )
        spectrum = grid.at_mu(mu)
        if cls is SpecificIntensitySpectrum:
            return spectrum
        return cls(
            spectral_axis=spectrum.spectral_axis.copy(),
            intensity=spectrum.intensity.copy(),
            meta=copy.deepcopy(spectrum.meta),
        )

    @u.quantity_input(center=u.AA, width=u.AA)
    def bin(self, center, width):
        """Return mean specific intensity in wavelength bins.

        Parameters
        ----------
        center, width : `~astropy.units.Quantity`
            Centers and widths of the wavelength bins.

        Returns
        -------
        BinnedSpecificIntensitySpectrum
            Binned intensities with the same physical unit and metadata.
        """

        binned_intensity = _bin_with_coverage(self, center, width)
        return BinnedSpecificIntensitySpectrum(
            center,
            width,
            binned_intensity,
            meta=_binned_metadata(self, center, width),
        )


class SpecificIntensityGrid(object):
    """Native disk-position spectra for one stellar model and state.

    The grid stores :math:`I_\\lambda(\\mu)` at discrete ``mu`` values. It does
    not interpolate.

    Parameters
    ----------
    spectral_axis : `~astropy.units.Quantity`
        Shared one-dimensional wavelength coordinate.
    intensities : `~astropy.units.Quantity`
        Two-dimensional array with shape ``(n_mu, n_wavelength)``.
    mu : array-like or `~astropy.units.Quantity`
        Strictly increasing native values of ``cos(theta)`` in ``(0, 1]``.
    meta : dict, optional
        Metadata shared by the complete model and simulation state.

    Attributes
    ----------
    mu : numpy.ndarray
        Dimensionless viewing cosines in increasing order.
    wavelength : astropy.units.Quantity
        Shared wavelength samples, ascending or descending.
    spectral_axis : astropy.units.Quantity
        The same coordinate as ``wavelength``.
    intensity : astropy.units.Quantity
        Finite specific intensity per wavelength and steradian, with
        one row per disk position and one column per wavelength.
    unit : astropy.units.Unit
        Unit of ``intensity``.
    meta : dict
        Source and simulation metadata. Individual spectra also record ``mu``.
    """

    def __init__(self, spectral_axis, intensities, mu, meta=None):
        if not isinstance(spectral_axis, u.Quantity):
            raise TypeError("spectral_axis must be an astropy Quantity")
        if not spectral_axis.unit.is_equivalent(u.AA):
            raise u.UnitsError("spectral_axis must have wavelength units")
        wavelength_values = np.asarray(spectral_axis.to_value(u.AA))
        if wavelength_values.ndim != 1 or wavelength_values.size < 2:
            raise ValueError("spectral_axis must be a one-dimensional array")
        wavelength_differences = np.diff(wavelength_values)
        if not (
            np.all(np.isfinite(wavelength_values))
            and np.all(wavelength_values > 0)
            and (
                np.all(wavelength_differences > 0)
                or np.all(wavelength_differences < 0)
            )
        ):
            raise ValueError(
                "spectral_axis must contain finite, positive, strictly "
                "monotonic wavelengths"
            )

        if not isinstance(intensities, u.Quantity):
            raise TypeError("intensities must be an astropy Quantity")
        intensity_unit = u.erg / (u.s * u.cm**2 * u.sr * u.AA)
        if not intensities.unit.is_equivalent(intensity_unit):
            raise u.UnitsError(
                "intensities must be per-wavelength specific intensities "
                "including sr^-1"
            )
        if isinstance(mu, u.Quantity):
            if not mu.unit.is_equivalent(u.dimensionless_unscaled):
                raise u.UnitsError("mu must be dimensionless")
            mu_values = np.asarray(mu.to_value(u.dimensionless_unscaled))
        else:
            mu_values = np.asarray(mu)
        if mu_values.ndim != 1 or not mu_values.size:
            raise ValueError("mu must be a nonempty one-dimensional array")
        if np.issubdtype(mu_values.dtype, np.bool_) or np.iscomplexobj(mu_values):
            raise TypeError("mu must contain real values")
        try:
            mu_values = mu_values.astype(float)
        except (TypeError, ValueError) as exc:
            raise TypeError("mu must contain real values") from exc
        if (
            not np.all(np.isfinite(mu_values))
            or np.any(mu_values <= 0)
            or np.any(mu_values > 1)
            or not np.all(np.diff(mu_values) > 0)
        ):
            raise ValueError(
                "mu must contain finite, unique, strictly increasing values "
                "in (0, 1]"
            )
        if intensities.shape != (mu_values.size, wavelength_values.size):
            raise ValueError(
                "intensities must have shape (n_mu, n_wavelength); received "
                f"{intensities.shape} for {(mu_values.size, wavelength_values.size)}"
            )
        if not np.all(np.isfinite(intensities.value)):
            raise ValueError("intensities must contain only finite values")

        self.spectral_axis = spectral_axis.copy()
        self.wavelength = self.spectral_axis
        self.intensity = intensities.copy()
        self.unit = self.intensity.unit
        self.mu = mu_values.copy()
        self.meta = {} if meta is None else copy.deepcopy(meta)

    @classmethod
    def from_library(
        cls,
        library,
        *,
        model,
        metallicity=0.0,
        magnetic_state="ssd",
        library_root=None,
    ):
        """Load one model and magnetic state from an intensity library.

        Parameters
        ----------
        library : str
            Specific-intensity library. Currently ``"kostogryz2026"``.
        model : str
            Native stellar-model selector.
        metallicity : float, optional
            Exact native [M/H].
        magnetic_state : str, optional
            Native magnetic simulation state.
        library_root : str or path-like, optional
            Base model-cache directory.

        Returns
        -------
        SpecificIntensityGrid
            All native disk-position spectra for the selected model and state.
        """

        library_name = str(library).strip().lower()
        if library_name != "kostogryz2026":
            raise ValueError(
                f"Unknown specific-intensity library '{library}'. "
                "Available libraries are ['kostogryz2026']."
            )
        wavelength, intensities, mu, metadata = (
            utils.load_kostogryz2026_intensities(
                model,
                metallicity,
                magnetic_state,
                library_root=library_root,
            )
        )
        return cls(wavelength, intensities, mu, meta=metadata)

    @staticmethod
    def available_models():
        """Return exact Kostogryz ``(model, metallicity)`` pairs."""

        return utils.available_kostogryz2026_models()

    @staticmethod
    def available_magnetic_states():
        """Return exact Kostogryz source magnetization labels."""

        return tuple(utils.KOSTOGRYZ2026_MAGNETIZATIONS)

    @property
    def spectra(self):
        """Tuple of independent spectra ordered like :attr:`mu`."""

        return self[:]

    def __len__(self):
        return len(self.mu)

    def __iter__(self):
        return (self[index] for index in range(len(self)))

    def __getitem__(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("SpecificIntensityGrid indices must be integers or slices")
        if not isinstance(index, (int, np.integer, slice)):
            raise TypeError("SpecificIntensityGrid indices must be integers or slices")
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        value = float(self.mu[index])
        meta = copy.deepcopy(self.meta)
        meta.update(mu=value, native_mu=value)
        return SpecificIntensitySpectrum(spectral_axis=self.spectral_axis.copy(),
                                         intensity=self.intensity[index].copy(), meta=meta)

    def at_mu(self, mu):
        """Return an independent spectrum at one exact native ``mu``.

        Parameters
        ----------
        mu : float or `~astropy.units.Quantity`
            Native value of :math:`\\mu=\\cos\\theta`.

        Returns
        -------
        SpecificIntensitySpectrum
            Specific intensity at the requested disk position.

        Raises
        ------
        ValueError
            If ``mu`` is not one of the grid's native values.
        """

        if isinstance(mu, u.Quantity):
            if not mu.unit.is_equivalent(u.dimensionless_unscaled):
                raise u.UnitsError("mu must be dimensionless")
            value = np.asarray(mu.to_value(u.dimensionless_unscaled))
        else:
            if isinstance(mu, (bool, np.bool_)):
                raise TypeError("mu must be a real scalar")
            value = np.asarray(mu)
        if value.ndim != 0 or np.iscomplexobj(value):
            raise TypeError("mu must be a real scalar")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError("mu must be a real scalar") from exc
        if not np.isfinite(value):
            raise ValueError("mu must be finite")
        matches = np.flatnonzero(
            np.isclose(self.mu, value, rtol=0.0, atol=1e-12)
        )
        if not matches.size:
            raise ValueError(
                f"mu={value} is not a native disk position. Available values "
                f"are {self.mu.tolist()}. No interpolation is performed."
            )
        return self[int(matches[0])]


class SpectralGrid(MetallicityGridMetadata):
    """Stellar surface flux densities on a shared wavelength axis.

    Load a parameter range once, then retrieve nearest or interpolated models
    with :meth:`get_spectrum` or :meth:`get_flux`. See
    :doc:`/user_guide/spectral_grids` for examples.

    Parameters
    ----------
    teff_bds : pair of floats
        Lower and upper effective temperatures in kelvin.
    logg_bds : pair of floats
        Lower and upper log g in cgs.
    metallicity_bds : pair of floats
        Lower and upper native metallicities in dex.
    mh_bds : pair of floats, optional
        Alternative to ``metallicity_bds`` for [M/H] grids only.
    wavelength : astropy.units.Quantity, optional
        Target centers for resampling each model before any convolution.
    spectral_resolution : astropy.units.Quantity, optional
        Constant Gaussian FWHM in wavelength.
    spectral_resolving_power : float or astropy.units.Quantity, optional
        Constant dimensionless resolving power. Supply at most one
        broadening option.
    model_grid : str, optional
        :doc:`Flux library selector </models/index>`. Defaults to ``"phoenix-aces"``.
    co_ratio : float, optional
        Elemental C/O number ratio, required for both SPHINX libraries.
    cloud_model, mixing_length, cloud_opacity : optional
        Fixed SPHINX II selections as in :meth:`Spectrum.from_grid`.
    **kwargs : dict
        Model options for :meth:`Spectrum.from_grid`, including ``wl_min``,
        ``wl_max`` and NewEra ``alpha``. Choose nearest or interpolated
        retrieval on :meth:`get_flux`.

    Attributes
    ----------
    wavelength : astropy.units.Quantity
        Shared wavelength samples.
    data : numpy.ndarray
        Numeric flux densities, shape (n_models, n_wavelength). Rows
        correspond to ``points`` and columns to ``wavelength``.
    unit : astropy.units.Unit
        Flux density unit of ``data``.
    teff_bds : tuple
        Aligned temperature limits in kelvin.
    logg_bds : tuple
        Aligned log g limits in cgs.
    metallicity_bds : tuple
        Aligned native metallicity limits in dex.
    teffs : numpy.ndarray
        Selected effective temperatures in kelvin.
    loggs : numpy.ndarray
        Selected log g values.
    metallicities : numpy.ndarray
        Selected metallicities in dex.
    metallicity_type : str
        ``"feh"`` for [Fe/H] or ``"mh"`` for [M/H] on libraries with a
        defined metallicity scale.
    points : numpy.ndarray
        Loaded (temperature, log g, metallicity) triples, shape (n_models, 3).
    fluxes : dict
        Flux density quantities indexed by ``[teff][logg][metallicity]``.
    meta : dict
        Source library, metallicity axis and any fixed physical selections.
    model_grid : str
        Selected library.
    grid_points : dict
        Available library axes before applying bounds.
    grid_teffs : numpy.ndarray
        Available temperatures in kelvin.
    grid_loggs : numpy.ndarray
        Available log g values in cgs.
    grid_metallicities : numpy.ndarray
        Available native metallicities in dex.
    model_set : str or None
        Selected MPS-ATLAS set, if applicable.
    co_ratio : float or None
        Selected SPHINX C/O ratio, if applicable.

    Notes
    -----
    Bounds expand to bracketing axis values. Limits outside the library
    range are clipped with a ``UserWarning``. Reversed or nonfinite bounds
    raise ``ValueError``. Only available combinations enter the grid.
    """

    def __init__(
        self,
        teff_bds,
        logg_bds,
        metallicity_bds=UNSET,
        wavelength=None,
        spectral_resolution=None,
        model_grid="phoenix-aces",
        spectral_resolving_power=None,
        co_ratio=None,
        *,
        mh_bds=UNSET,
        cloud_model=None,
        mixing_length=None,
        cloud_opacity=None,
        **kwargs,
    ):
        reject_grid_metallicity_keywords(kwargs)
        self.model_grid = utils._normalize_model_grid(model_grid, validate=True)
        metallicity_bds = resolve_metallicity(
            metallicity_bds, self.model_grid, mh=mh_bds,
            parameter="metallicity_bds",
        )
        if (
            spectral_resolution is not None
            and spectral_resolving_power is not None
        ):
            raise ValueError(
                "Specify only one of spectral_resolution or "
                "spectral_resolving_power."
            )
        if spectral_resolution is not None:
            _validate_delta_lambda(spectral_resolution)
        if spectral_resolving_power is not None:
            _validate_resolving_power(spectral_resolving_power)

        self.co_ratio = co_ratio
        sparse_combinations = None
        _validate_model_options(self.model_grid, co_ratio, kwargs.get("alpha", 0.0))
        self.model_set = utils.MPS_ATLAS_SELECTORS.get(self.model_grid)
        self._sphinx_ii = select_slice(self.model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity)
        if self._sphinx_ii is not None:
            self.grid_points = {key: axis.copy() for key, axis in self._sphinx_ii.axes.items()}
            sparse_combinations = self._sphinx_ii.points
        elif self.model_grid == "sphinx-i":
            self.grid_points, sparse_combinations, self.co_ratio = _sphinx_grid_slice(co_ratio)
        elif self.model_set is not None:
            self.grid_points, sparse_combinations = _mps_atlas_grid_slice(
                self.model_set
            )
        else:
            self.grid_points = copy.deepcopy(utils.GRID_POINTS[self.model_grid])
        self.grid_teffs = self.grid_points["grid_teffs"]
        self.grid_loggs = self.grid_points["grid_loggs"]
        self.grid_metallicities = self.grid_points["grid_metallicities"]

        self.teff_bds, self.teffs = _select_grid_axis(teff_bds, self.grid_teffs, "teff_bds")
        self.logg_bds, self.loggs = _select_grid_axis(logg_bds, self.grid_loggs, "logg_bds")
        self.metallicity_bds, self.metallicities = _select_grid_axis(
            metallicity_bds, self.grid_metallicities, "metallicity_bds"
        )
        self._set_metallicity_metadata()
        if self.model_grid == "sphinx-i":
            self.meta["co_ratio"] = self.co_ratio
        if self.model_set is not None:
            self.meta["model_set"] = self.model_set
        if self.model_grid.startswith("newera-"):
            self.meta["alpha"] = float(kwargs.get("alpha", 0.0))

        # Load the fluxes
        fluxes = {}
        points = []
        data = []
        spec = None
        shared_axis = None
        spectrum_kwargs = dict(kwargs, interpolate=True)
        if self._sphinx_ii is not None:
            spectrum_kwargs.update(self._sphinx_ii.parameters)
            self.meta.update(self._sphinx_ii.meta)
        elif self.model_grid == "sphinx-i":
            spectrum_kwargs["co_ratio"] = self.co_ratio
        if sparse_combinations is not None:
            parameter_combinations = _bounded_models(
                sparse_combinations, self.teff_bds, self.logg_bds, self.metallicity_bds
            )
        else:
            parameter_combinations = np.array(
                [
                    (teff, logg, metallicity)
                    for teff in self.teffs
                    for logg in self.loggs
                    for metallicity in self.metallicities
                ]
            )

        if self._sphinx_ii is not None and not parameter_combinations.size:
            raise ValueError("No native SPHINX II models within the requested bounds and physical slice.")
        for teff, logg, metallicity in parameter_combinations:
            fluxes.setdefault(teff, {}).setdefault(logg, {})
            try:
                spec = Spectrum.from_grid(
                    teff,
                    logg,
                    metallicity,
                    model_grid=self.model_grid,
                    **spectrum_kwargs,
                )
            except utils._UnavailableModel:
                continue
            except FileNotFoundError:
                if not (self.model_grid.startswith("newera-") or
                        self.model_grid in LEGACY_METALLICITY_SELECTORS):
                    raise
                continue

            # Resample the spectrum to the desired wavelength array
            if wavelength is not None:
                spec = spec.resample(wavelength)

            if shared_axis is None:
                shared_axis = spec.wavelength
            elif not np.array_equal(shared_axis.value, spec.wavelength.to_value(shared_axis.unit)):
                raise ValueError("Loaded spectra do not share a wavelength axis")
            fluxes[teff][logg][metallicity] = spec.flux
            points.append([teff, logg, metallicity])
            data.append(spec.flux.value)

        self.fluxes = fluxes

        if not points:
            raise ValueError(f"No native {self.model_grid} models within the requested bounds")

        self.wavelength = spec.wavelength
        self.unit = spec.flux.unit
        self.points = np.array(points)
        if self._sphinx_ii is not None:
            self.meta["source_files"] = tuple(self._sphinx_ii.members[tuple(p)] for p in points)
        self.data = np.vstack(data)
        self.interpolator = NearestNDInterpolator(self.points, self.data)

        if spectral_resolution is not None:
            resolved_grid = self.set_spectral_resolution(spectral_resolution)
            self.fluxes = resolved_grid.fluxes
            self.data = resolved_grid.data
            self.interpolator = resolved_grid.interpolator
        elif spectral_resolving_power is not None:
            resolved_grid = self.set_spectral_resolving_power(
                spectral_resolving_power
            )
            self.fluxes = resolved_grid.fluxes
            self.data = resolved_grid.data
            self.interpolator = resolved_grid.interpolator

    @property
    def valid_intervals(self):
        """Explicit coverage as a detached wavelength Quantity, or ``None``."""
        intervals = intervals_from_meta(getattr(self, "meta", {}))
        return None if intervals is None else intervals.copy()

    @property
    def valid_mask(self):
        """Boolean mask over ``wavelength`` of bins with valid predictions.

        Shared by every model in the grid; see :attr:`Spectrum.valid_mask`.
        """
        return sample_coverage_mask(self)

    def redden(self, *, av=None, ebv=None, rv=3.1, law="G23", on_invalid="raise"):
        """Apply the same foreground extinction to every model in a new grid.

        Parameters and coverage follow :meth:`Spectrum.redden`. The extinction
        curve is evaluated once on the shared wavelength axis.
        """
        return _apply_extinction(self, "redden", av, ebv, rv, law, on_invalid)

    def deredden(self, *, av=None, ebv=None, rv=3.1, law="G23", on_invalid="raise"):
        """Remove foreground extinction from every model in a new grid.

        Parameters and coverage follow :meth:`Spectrum.deredden`. All models
        share the same transmission.
        """
        return _apply_extinction(self, "deredden", av, ebv, rv, law, on_invalid)

    def _with_scaled_flux(self, factor):
        return self._with_transformed_flux(lambda values: values * factor)

    def _with_gaussian_convolution(self, plan):
        return self._with_transformed_flux(
            lambda values: _apply_gaussian_convolution_plan(values, plan)
        )

    def _with_transformed_flux(self, transform):
        """Return an in-memory copy with a shared operation applied to each row."""
        if self.wavelength is None or not self.points.size:
            raise ValueError("SpectralGrid contains no spectra")

        new_fluxes = {
            teff: {
                logg: dict(fluxes_by_metallicity)
                for logg, fluxes_by_metallicity in fluxes_by_logg.items()
            }
            for teff, fluxes_by_logg in self.fluxes.items()
        }
        new_rows = []
        for teff, logg, metallicity in self.points:
            flux = self.fluxes[teff][logg][metallicity].to(self.unit)
            values = transform(flux.value)
            new_fluxes[teff][logg][metallicity] = values * self.unit
            new_rows.append(values)

        new_grid = copy.copy(self)
        for attribute in (
            "wavelength",
            "points",
            "teffs",
            "loggs",
            "metallicities",
            "grid_teffs",
            "grid_loggs",
            "grid_metallicities",
        ):
            if hasattr(self, attribute):
                value = getattr(self, attribute)
                setattr(
                    new_grid,
                    attribute,
                    value.copy() if hasattr(value, "copy") else copy.copy(value),
                )
        if self._sphinx_ii is not None:
            new_grid._sphinx_ii = copy.deepcopy(self._sphinx_ii)
        if hasattr(self, "grid_points"):
            new_grid.grid_points = copy.deepcopy(self.grid_points)
        if hasattr(self, "meta"):
            new_grid.meta = copy.deepcopy(self.meta)
        new_grid.fluxes = new_fluxes
        new_grid.data = np.vstack(new_rows)
        new_grid.interpolator = NearestNDInterpolator(
            new_grid.points, new_grid.data
        )
        return new_grid

    def set_spectral_resolution(self, delta_lambda):
        """Return a new grid with constant Gaussian wavelength resolution.

        Parameters
        ----------
        delta_lambda : `~astropy.units.Quantity`
            Positive scalar Gaussian FWHM with wavelength units.

        Returns
        -------
        grid_new : `~speclib.SpectralGrid`
            A new grid containing the convolved spectra.

        Notes
        -----
        Every stored spectrum is convolved to the requested wavelength FWHM.
        The original grid and its wavelength sampling are unchanged.
        Intrinsic input line widths are assumed to be negligible. Sampling and
        boundary behavior match :meth:`Spectrum.set_spectral_resolution`.
        """
        require_continuous_coverage(self)
        if self.wavelength is None or not self.points.size:
            raise ValueError("SpectralGrid contains no spectra")
        delta_lambda_value = _validate_delta_lambda(delta_lambda)
        plan = _build_gaussian_convolution_plan(
            self.wavelength,
            delta_lambda=delta_lambda_value,
        )
        return self._with_gaussian_convolution(plan)

    def set_spectral_resolving_power(self, resolving_power):
        """Return a new grid with constant resolving power.

        Parameters
        ----------
        resolving_power : float or `~astropy.units.Quantity`
            Positive scalar dimensionless resolving power.

        Returns
        -------
        grid_new : `~speclib.SpectralGrid`
            A new grid containing the convolved spectra.

        Notes
        -----
        Every stored spectrum is convolved on the same internal log-wavelength
        grid. The original grid and its wavelength sampling are unchanged.
        Intrinsic input line widths are assumed to be negligible. Flux,
        sampling, and boundary conventions match
        :meth:`Spectrum.set_spectral_resolving_power`.
        """
        require_continuous_coverage(self)
        if self.wavelength is None or not self.points.size:
            raise ValueError("SpectralGrid contains no spectra")
        resolving_power_value = _validate_resolving_power(resolving_power)
        plan = _build_gaussian_convolution_plan(
            self.wavelength,
            resolving_power=resolving_power_value,
        )
        return self._with_gaussian_convolution(plan)

    def set_variable_resolving_power(self, wavelength, resolving_power):
        """Return a new grid with wavelength-dependent resolving power.

        Parameters
        ----------
        wavelength : `~astropy.units.Quantity`
            Strictly monotonic wavelengths sampling the resolving-power curve.
            The curve must cover the full grid wavelength range.
        resolving_power : array-like or `~astropy.units.Quantity`
            Positive dimensionless resolving power values corresponding to
            ``wavelength``.

        Returns
        -------
        grid_new : `~speclib.SpectralGrid`
            A new grid containing the convolved spectra.

        Notes
        -----
        The same variable-width convolution plan is reused for every stored
        spectrum. The original grid and its wavelength sampling are unchanged.
        Other conventions and limitations match
        :meth:`Spectrum.set_variable_resolving_power`.
        """
        require_continuous_coverage(self)
        if self.wavelength is None or not self.points.size:
            raise ValueError("SpectralGrid contains no spectra")
        curve_wavelength, curve_resolving_power = (
            _validate_resolving_power_curve(
                wavelength,
                resolving_power,
                self.wavelength,
            )
        )
        plan = _build_variable_resolving_power_plan(
            self.wavelength,
            curve_wavelength,
            curve_resolving_power,
        )
        return self._with_gaussian_convolution(plan)

    def observed_by(
        self, mode: str | InstrumentProfile, *, wavelength: u.Quantity | None = None,
        samples_per_resolution_element: float | None = None,
        on_invalid: str = "raise",
    ) -> "SpectralGrid":
        """Match all stored models to an instrument without reloading the grid.

        Parameters
        ----------
        mode : str or InstrumentProfile
            Mode identifier or resolved profile.
        wavelength : astropy.units.Quantity, optional
            Strictly monotonic detector centers. Omit both sampling options to
            retain native samples within coverage.
        samples_per_resolution_element : float, optional
            Approximate samples per FWHM in place of explicit centers.
        on_invalid : {"raise", "nan"}, optional
            Raise on unsupported explicit bins (default) or preserve them as
            NaN columns with a shared :attr:`valid_mask` and one warning.

        Returns
        -------
        SpectralGrid
            Independent grid with instrument metadata and explicit coverage.
            Source, padding and error conventions match :meth:`Spectrum.observed_by`.
        """
        require_continuous_coverage(self)
        if self.wavelength is None or not self.points.size:
            raise ValueError("SpectralGrid contains no spectra")
        profile, operations, support = _prepare_instrument_observation(
            self.wavelength, mode, wavelength, samples_per_resolution_element,
            on_invalid,
        )
        metadata = getattr(self, "meta", {})
        _check_instrument_source_resolution(
            metadata, profile, self.model_grid, explicit=wavelength is not None
        )
        result = copy.deepcopy(self)
        rows = []
        axis = self.wavelength if wavelength is None else wavelength
        for teff, logg, metallicity in self.points:
            spectrum = Spectrum(
                spectral_axis=self.wavelength,
                flux=self.fluxes[teff][logg][metallicity].to(self.unit),
                meta=metadata,
            )
            parts = [_apply_instrument_operation(spectrum, profile, op) for op in operations]
            observed = _finish_instrument_observation(
                parts, operations, axis[0] > axis[-1], profile, support
            )
            result.fluxes[teff][logg][metallicity] = observed.flux.copy()
            rows.append(observed.flux.value)
        result.wavelength = observed.spectral_axis.copy()
        result.meta = copy.deepcopy(observed.meta)
        result.data = np.vstack(rows)
        result.interpolator = NearestNDInterpolator(result.points, result.data)
        if support is not None:
            support.warn()
        return result

    def get_flux(
        self, teff, logg, metallicity=UNSET, interpolate=False, *, feh=UNSET, mh=UNSET
    ):
        """Retrieve independent flux densities at the selected wavelength samples.

        Parameters
        ----------
        teff : float
            Effective temperature in kelvin.

        logg : float
            Base-10 logarithm of the surface gravity in cm s⁻².

        metallicity : float
            Native metallicity coordinate of the selected model library.

        feh, mh : float, optional
            Native aliases as in ``Spectrum.from_grid``: ``feh`` only for
            PHOENIX-ACES, ``mh`` for [M/H] grids. Wrong aliases raise
            ``ValueError``. Supply exactly one coordinate form.

        interpolate : bool, optional
            Interpolate linearly along each stellar axis when ``True``. The
            default ``False`` selects the nearest available model in the fixed
            slice. The grid's first substitution emits a ``UserWarning`` naming
            the requested and returned parameters.

        Returns
        -------
        flux : `~astropy.units.Quantity`
            Independent flux densities aligned with ``wavelength``.

        Raises
        ------
        ValueError
            Coordinates outside the loaded bounds or a missing interpolation
            corner. Nearest selection also requires in-bounds coordinates.
        """

        metallicity = resolve_metallicity(
            metallicity, self.model_grid, feh=feh, mh=mh
        )
        return _retrieve_grid_flux(self, (teff, logg, metallicity), interpolate)[1]

    def get_spectrum(
        self, teff, logg, metallicity=UNSET, interpolate=False, *, feh=UNSET, mh=UNSET
    ) -> Spectrum:
        """Return a complete spectrum using :meth:`get_flux` for interpolation.

        Parameter selection, bounds and metallicity aliases match
        :meth:`get_flux`. Wavelength, flux and metadata are copied, including
        instrument provenance and explicit wavelength coverage.

        Returns
        -------
        Spectrum
            An independent spectrum on the grid's wavelength axis.
            Use :meth:`get_flux` when only the flux Quantity is needed.
        """

        value = resolve_metallicity(metallicity, self.model_grid, feh=feh, mh=mh)
        query, flux = _retrieve_grid_flux(self, (teff, logg, value), interpolate)
        metadata = copy.deepcopy(getattr(self, "meta", {}))
        source = utils._source_identity(self.model_grid, metadata.get("source_library"))
        metadata.update(source_library=source, teff=float(query[0]), logg=float(query[1]),
                        metallicity=float(query[2]))
        if self.model_grid in METALLICITY_TYPES:
            metadata["metallicity_type"] = METALLICITY_TYPES[self.model_grid]
        if self.model_grid == "sphinx-ii":
            axes = self.teffs, self.loggs, self.metallicities
            nodes = product(*_interpolation_bounds(axes, query))
            metadata["source_files"] = tuple(self._sphinx_ii.members[node] for node in nodes)
        return Spectrum(
            spectral_axis=self.wavelength.copy(), flux=flux, meta=metadata,
        )


class BinnedSpectralGrid(MetallicityGridMetadata):
    """Mean surface flux densities in fixed wavelength bins for each model.

    Parameters
    ----------
    teff_bds : pair of floats
        Lower and upper effective temperatures in kelvin.
    logg_bds : pair of floats
        Lower and upper log g in cgs.
    metallicity_bds : pair of floats
        Lower and upper native metallicities in dex.
    mh_bds : pair of floats, optional
        Alternative to ``metallicity_bds`` for [M/H] grids only.
    center, width : astropy.units.Quantity
        Required matching one-dimensional arrays of bin centers and positive
        full widths. Each bin needs at least two samples per model. See
        :meth:`Spectrum.bin` for the averaging convention.
    model_grid : str, optional
        :doc:`Flux library selector </models/index>`. Defaults to ``"phoenix-aces"``.
    co_ratio : float, optional
        Elemental C/O number ratio, required for both SPHINX libraries.
    cloud_model, mixing_length, cloud_opacity : optional
        Fixed SPHINX II selections as in :meth:`Spectrum.from_grid`.
    **kwargs : dict
        Model options for :meth:`Spectrum.from_grid`, including ``wl_min``,
        ``wl_max`` and NewEra ``alpha``. Choose nearest or interpolated
        retrieval on :meth:`get_flux`.

    Attributes
    ----------
    center : astropy.units.Quantity
        Wavelength-bin centers in output order.
    width : astropy.units.Quantity
        Full widths of the bins.
    lower : astropy.units.Quantity
        Lower wavelength limits.
    upper : astropy.units.Quantity
        Upper wavelength limits.
    teff_bds : tuple
        Aligned temperature limits in kelvin.
    logg_bds : tuple
        Aligned log g limits in cgs.
    metallicity_bds : tuple
        Aligned native metallicity limits in dex.
    teffs : numpy.ndarray
        Selected effective temperatures in kelvin.
    loggs : numpy.ndarray
        Selected log g values.
    metallicities : numpy.ndarray
        Selected metallicities in dex.
    metallicity_type : str
        ``"feh"`` for [Fe/H] or ``"mh"`` for [M/H] on libraries with a
        defined metallicity scale.
    points : numpy.ndarray
        Loaded (temperature, log g, metallicity) triples, shape (n_models, 3).
    fluxes : dict
        Flux density quantities indexed by ``[teff][logg][metallicity]``.
    meta : dict
        Source library, metallicity axis and any fixed physical selections.
    model_grid : str
        Selected library.
    grid_points : dict
        Available library axes before applying bounds.
    grid_teffs : numpy.ndarray
        Available temperatures in kelvin.
    grid_loggs : numpy.ndarray
        Available log g values in cgs.
    grid_metallicities : numpy.ndarray
        Available native metallicities in dex.
    model_set : str or None
        Selected MPS-ATLAS set, if applicable.
    co_ratio : float
        Fixed ratio on SPHINX I grids.

    Notes
    -----
    Bounds expand to bracketing axis values. Limits outside the library
    range are clipped with a ``UserWarning``. Reversed or nonfinite bounds
    raise ``ValueError``. Only available combinations enter the grid.
    """

    def __init__(
        self, teff_bds, logg_bds, metallicity_bds=UNSET, center=None, width=None,
        model_grid="phoenix-aces", *, mh_bds=UNSET, co_ratio=None,
        cloud_model=None, mixing_length=None, cloud_opacity=None, **kwargs
    ):
        reject_grid_metallicity_keywords(kwargs)
        self.model_grid = utils._normalize_model_grid(model_grid, validate=True)
        metallicity_bds = resolve_metallicity(
            metallicity_bds, self.model_grid, mh=mh_bds,
            parameter="metallicity_bds",
        )
        if center is None or width is None:
            raise TypeError("center and width are required")
        _validate_model_options(self.model_grid, co_ratio, kwargs.get("alpha", 0.0))
        _validate_bins(center, width)
        self.model_set = utils.MPS_ATLAS_SELECTORS.get(self.model_grid)

        selection = select_slice(self.model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity)
        sparse_combinations = None
        if selection is not None:
            self.grid_points = {key: axis.copy() for key, axis in selection.axes.items()}
            sparse_combinations = selection.points
            kwargs.update(selection.parameters)
        elif self.model_grid == "sphinx-i":
            self.grid_points, sparse_combinations, self.co_ratio = _sphinx_grid_slice(co_ratio)
            kwargs["co_ratio"] = self.co_ratio
        elif self.model_set is not None:
            self.grid_points, sparse_combinations = _mps_atlas_grid_slice(self.model_set)
        else:
            self.grid_points = copy.deepcopy(utils.GRID_POINTS[self.model_grid])
        self.grid_teffs = self.grid_points["grid_teffs"]
        self.grid_loggs = self.grid_points["grid_loggs"]
        self.grid_metallicities = self.grid_points["grid_metallicities"]

        self.teff_bds, self.teffs = _select_grid_axis(teff_bds, self.grid_teffs, "teff_bds")
        self.logg_bds, self.loggs = _select_grid_axis(logg_bds, self.grid_loggs, "logg_bds")
        self.metallicity_bds, self.metallicities = _select_grid_axis(
            metallicity_bds, self.grid_metallicities, "metallicity_bds"
        )
        self._set_metallicity_metadata()
        if self.model_grid == "sphinx-i":
            self.meta["co_ratio"] = self.co_ratio
        if self.model_set is not None:
            self.meta["model_set"] = self.model_set
        if self.model_grid.startswith("newera-"):
            self.meta["alpha"] = float(kwargs.get("alpha", 0.0))

        # Grid axes identify native rows; nearest selection belongs to retrieval.
        kwargs["interpolate"] = True
        self.center = center.copy()
        self.width = width.copy()
        self.lower = center - width / 2.0
        self.upper = center + width / 2.0

        fluxes = {teff: {logg: {} for logg in self.loggs} for teff in self.teffs}
        if sparse_combinations is not None:
            self.points = _bounded_models(
                sparse_combinations, self.teff_bds, self.logg_bds, self.metallicity_bds
            )
            if selection is not None:
                if not self.points.size:
                    raise ValueError("No native SPHINX II models within the requested bounds and physical slice.")
                self.meta.update(selection.meta, source_files=tuple(
                    selection.members[tuple(point)] for point in self.points
                ))
            for teff, logg, metallicity in self.points:
                bs = Spectrum.from_grid(
                    teff, logg, metallicity, model_grid=self.model_grid, **kwargs
                ).bin(center, width)
                fluxes[teff][logg][metallicity] = bs.flux
        else:
            for teff in self.teffs:
                for logg in self.loggs:
                    for metallicity in self.metallicities:
                        try:
                            spectrum = Spectrum.from_grid(
                                teff, logg, metallicity, model_grid=self.model_grid, **kwargs
                            )
                        except utils._UnavailableModel:
                            continue
                        except FileNotFoundError:
                            if not (self.model_grid.startswith("newera-") or
                                    self.model_grid in LEGACY_METALLICITY_SELECTORS):
                                raise
                            continue
                        bs = spectrum.bin(center, width)
                        fluxes[teff][logg][metallicity] = bs.flux
        self.points = np.array([(t, g, m) for t, gravities in fluxes.items()
                                for g, metals in gravities.items() for m in metals]).reshape(-1, 3)
        if not self.points.size:
            raise ValueError(f"No native {self.model_grid} models within the requested bounds")
        self.fluxes = fluxes

    def get_spectrum(self, teff, logg, metallicity=UNSET, interpolate=False, *, feh=UNSET, mh=UNSET):
        """Deprecated quantity-returning alias for :meth:`get_flux` through 0.1.x."""
        warnings.warn("Use BinnedSpectralGrid.get_flux(); get_spectrum() is deprecated through 0.1.x.",
                      DeprecationWarning, stacklevel=2)
        return self.get_flux(teff, logg, metallicity, interpolate, feh=feh, mh=mh)

    def get_flux(
        self, teff, logg, metallicity=UNSET, interpolate=False, *, feh=UNSET, mh=UNSET
    ):
        """Retrieve independent flux densities at the selected bins.

        Parameters
        ----------
        teff : float
            Effective temperature in kelvin.

        logg : float
            Base-10 logarithm of the surface gravity in cm s⁻².

        metallicity : float
            Native metallicity coordinate of the selected model library.

        feh, mh : float, optional
            Native aliases as in ``Spectrum.from_grid``: ``feh`` only for
            PHOENIX-ACES, ``mh`` for [M/H] grids. Supply only one form.

        interpolate : bool, optional
            Interpolate linearly along each stellar axis when ``True``. The
            default ``False`` selects the nearest available model in the fixed
            slice. The grid's first substitution emits a ``UserWarning`` naming
            the requested and returned parameters.

        Returns
        -------
        flux : `~astropy.units.Quantity`
            Independent mean flux densities in ``center`` order.
        """

        metallicity = resolve_metallicity(
            metallicity, self.model_grid, feh=feh, mh=mh
        )
        return _retrieve_grid_flux(self, (teff, logg, metallicity), interpolate)[1]
