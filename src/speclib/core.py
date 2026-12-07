import copy
from itertools import product
import os
from pathlib import Path

import astropy.io.fits as fits
import astropy.units as u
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
    MetallicityGridMetadata,
    resolve_metallicity,
    reject_grid_metallicity_keywords,
)
from ._sphinx_ii import select_slice
from .instruments import InstrumentProfile
from ._coverage import (
    intervals_from_meta, interval_membership, clipped_intervals,
    require_continuous_coverage, sample_coverage_mask,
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
_VARIABLE_SAMPLES_PER_FWHM = 20
_MIN_SAMPLES_PER_FWHM = 2
# Limit the estimated peak working set for temporary coordinate/flux arrays.
# Eight float64-sized arrays per temporary point is deliberately conservative.
_MAX_TEMPORARY_WORKING_BYTES = 512 * 1024**2
_ESTIMATED_BYTES_PER_TEMPORARY_POINT = 8 * np.dtype(float).itemsize
_VARIABLE_KERNEL_RADIUS_SIGMA = 4.0
_ESTIMATED_BYTES_PER_SPARSE_NONZERO = 24
_MAX_VARIABLE_KERNEL_NONZEROS = 20_000_000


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


def _flanking_values(grid, value):
    """Return the true lower and upper grid values around a query."""

    grid = np.asarray(grid)
    lower = grid[grid <= value].max() if np.any(grid <= value) else grid.min()
    upper = grid[grid >= value].min() if np.any(grid >= value) else grid.max()
    return np.array([lower, upper])


def _select_newera_reduced_models(teff, logg, metallicity, alpha, grid_name, axes):
    """Select an exact native metallicity or validate all interpolation corners."""
    if not np.all(np.isfinite([teff, logg, metallicity, alpha])):
        raise ValueError("NewEra coordinates must be finite")

    native_metallicity = utils._newera_reduced_metallicity(metallicity)
    metallicities = axes[2]
    outside = metallicity < np.min(metallicities) or metallicity > np.max(metallicities)
    bounds = tuple(
        utils.find_bounds(axis, value)
        for axis, value in zip(axes, (teff, logg, metallicity))
    )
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

        for ff in bounds[2]:
            if ff not in available:
                available[ff] = utils._find_newera_reduced_native_points(
                    ff, alpha, grid_name, required_points
                )
            for tt in bounds[0]:
                for gg in bounds[1]:
                    if (tt, gg) not in available[ff]:
                        raise ValueError(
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


def _nearest_available_index(points, requested):
    """Return the nearest actual grid combination in grid-step units."""

    scales = []
    for axis in range(3):
        values = np.unique(points[:, axis])
        scales.append(np.median(np.diff(values)) if len(values) > 1 else 1.0)
    distances = np.sum(
        ((points - np.asarray(requested, dtype=float)) / np.asarray(scales)) ** 2,
        axis=1,
    )
    return int(np.argmin(distances))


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
    bounds = (np.unique(_flanking_values(axis, value)) for axis, value in zip(axes, query))
    return query, list(product(*bounds))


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
    interval_count_float = (
        _VARIABLE_SAMPLES_PER_FWHM * resolution_coordinate[-1]
    )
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
            "Variable resolving-power convolution is impractical: the "
            f"adaptive grid alone requires an estimated {estimated_mib:.1f} "
            "MiB working set, exceeding the "
            f"{_MAX_TEMPORARY_WORKING_BYTES / 1024**2:.0f} MiB safety limit."
        )

    interval_count = max(1, int(np.ceil(interval_count_float)))
    adaptive_resolution_coordinate = np.linspace(
        0.0,
        resolution_coordinate[-1],
        interval_count + 1,
    )
    adaptive_edges = np.interp(
        adaptive_resolution_coordinate,
        resolution_coordinate,
        metric_coordinate,
    )
    adaptive_centers = 0.5 * (adaptive_edges[:-1] + adaptive_edges[1:])

    coordinate_fwhm = 2.0 * np.arcsinh(
        1.0 / (2.0 * resolving_power_at_samples)
    )
    sigma = coordinate_fwhm * _FWHM_TO_SIGMA
    support = _VARIABLE_KERNEL_RADIUS_SIGMA * sigma
    starts = np.searchsorted(
        adaptive_edges,
        coordinate - support,
        side="right",
    ) - 1
    stops = np.searchsorted(
        adaptive_edges,
        coordinate + support,
        side="left",
    )
    starts = np.clip(starts, 0, adaptive_centers.size - 1)
    stops = np.clip(stops, 1, adaptive_centers.size)
    counts = stops - starts
    kernel_nonzeros = int(np.sum(counts, dtype=np.int64))
    remap_nonzeros = 2 * wave_ascending.size
    estimated_bytes = (
        kernel_nonzeros * _ESTIMATED_BYTES_PER_SPARSE_NONZERO
        + remap_nonzeros * _ESTIMATED_BYTES_PER_SPARSE_NONZERO
        + (
            wave_ascending.size
            + adaptive_edges.size
            + metric_coordinate.size
        )
        * _ESTIMATED_BYTES_PER_TEMPORARY_POINT
    )
    if (
        kernel_nonzeros > _MAX_VARIABLE_KERNEL_NONZEROS
        or estimated_bytes > _MAX_TEMPORARY_WORKING_BYTES
    ):
        raise ValueError(
            "Variable resolving-power convolution is impractical: the "
            f"estimated plan has {kernel_nonzeros:,} Gaussian weights and "
            f"requires {estimated_bytes / 1024**2:.1f} MiB, exceeding the "
            "work or memory safety limit. Supply a more compact spectrum or "
            "a more smoothly varying resolving-power curve."
        )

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


_ON_INVALID_OPTIONS = ("raise", "nan")


def _validate_on_invalid(on_invalid):
    if on_invalid not in _ON_INVALID_OPTIONS:
        raise ValueError(
            f"on_invalid must be one of {_ON_INVALID_OPTIONS}, got {on_invalid!r}"
        )
    return on_invalid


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
        lower, upper = self.intervals.min(), self.intervals.max()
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
    plain = type(spectrum)(
        spectral_axis=spectrum.spectral_axis, flux=spectrum.flux
    )
    resampled = plain.resample(padded * u.um)
    return type(spectrum)(
        spectral_axis=centers.copy(), flux=resampled.flux[1:-1].copy(),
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


def _resample_with_coverage(spectrum, wavelength, taper):
    """Integrate each interval separately using the existing synphot method."""
    from synphot.binning import calculate_bin_edges

    intervals = spectrum.valid_intervals
    if _has_user_mask(spectrum) or spectrum.uncertainty is not None:
        raise NotImplementedError("Coverage-aware resampling does not propagate masks or uncertainties")
    wave = np.asarray(wavelength.to_value(u.um))
    if (wave.ndim != 1 or wave.size < 2 or not np.all(np.isfinite(wave))
            or np.any(wave <= 0)
            or not (np.all(np.diff(wave) > 0) or np.all(np.diff(wave) < 0))):
        raise ValueError("wavelength must contain at least two finite positive, strictly monotonic centers")
    owners = interval_membership(intervals, wavelength)
    if np.any(owners < 0):
        raise ValueError("Requested wavelength outside valid coverage or in a detector gap")
    if spectrum.flux.ndim != 1:
        raise ValueError("Coverage-aware resampling requires one-dimensional spectral flux")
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


def _bin_with_coverage(spectrum, center, width):
    """Validate explicit bin extents before invoking the existing integrator."""
    intervals = spectrum.valid_intervals
    if intervals is not None:
        if spectrum.flux.ndim != 1:
            raise ValueError("Coverage-aware binning requires one-dimensional spectral flux")
        if _has_user_mask(spectrum) or spectrum.uncertainty is not None:
            raise NotImplementedError("Coverage-aware binning does not propagate masks or uncertainties")
        centers = np.asarray(center.to_value(u.um))
        widths = np.asarray(width.to_value(u.um))
        if (centers.ndim != 1 or widths.shape != centers.shape or not centers.size
                or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(widths))
                or np.any(widths <= 0)):
            raise ValueError("Bin centers and positive widths must be finite matching one-dimensional arrays")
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
    """
    A subclass of `~specutils.Spectrum` with extended functionality for
    working with stellar model spectra.

    This class adds capabilities to:
    - Load and interpolate spectra from various model grids
    - Resample spectra using `synphot` to conserve flux
    - Convolve spectra to lower resolution
    - Bin spectra into custom wavelength intervals

    Parameters
    ----------
    **kwargs : dict
        Arguments passed to the base `~specutils.Spectrum` initializer.
        For multidimensional flux, an explicit spectral axis defaults to the
        last flux dimension. FITS WCS inputs move the spectral dimension last
        by default, preserving the existing speclib convention. Override with
        ``spectral_axis_index`` or ``move_spectral_axis`` as needed.

    """

    def __init__(self, **kwargs):
        if kwargs.get("spectral_axis") is not None:
            kwargs.setdefault("spectral_axis_index", -1)
        if isinstance(kwargs.get("wcs"), WCS):
            kwargs.setdefault("move_spectral_axis", "last")
        super().__init__(**kwargs)
        # Derived spectra carry their library identity in the copied metadata.
        source = self.meta.get("source_library")
        if isinstance(source, str) and source in utils.VALID_MODELS:
            self.model_grid = source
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
        wavelength spacing. Supported Speclib methods preserve these limits;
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
        self,
        teff,
        logg,
        metallicity=UNSET,
        alpha=0.0,
        wavelength=None,
        wl_min=None,
        wl_max=None,
        model_grid="phoenix-aces",
        interpolate=True,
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
            Effective temperature of the model in Kelvin.

        logg : float
            Surface gravity of the model in cgs units.

        metallicity : float, optional
            Native metallicity coordinate (default 0): [Fe/H] for PHOENIX-ACES,
            [M/H] for NewEra, SPHINX, and MPS-ATLAS. SPHINX filenames label
            [M/H] as ``logZ``. Speclib does not convert between [Fe/H] and [M/H].

        feh, mh : float, optional
            Explicit native aliases: ``feh`` for PHOENIX-ACES, ``mh`` for [M/H]
            grids. Using the wrong native alias raises ``ValueError``.
            Supply only one coordinate form; no abundance conversion is made.

        alpha : float, optional
            Alpha enhancement for NewEra models. This selects a fixed model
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
            Wavelengths of the interpolated spectrum.

        wl_min : `~astropy.units.Quantity`, optional
            Minimum wavelength of the model spectrum.

        wl_max : `~astropy.units.Quantity`, optional
            Maximum wavelength of the model spectrum.

        model_grid : str, optional
            Model-library selector (default: ``"phoenix-aces"``).

        verbose : bool, optional
            Print details for debugging.

        interpolate : bool, optional
            Whether to interpolate between grid points. If `True` (default), the spectrum
            will be trilinearly interpolated in (Teff, logg, native metallicity) space. If `False`,
            the nearest available grid point will be used without interpolation.

        Returns
        -------
        spec : `~speclib.Spectrum`
            A spectrum for the specified parameters.
        """
        model_grid = utils._normalize_model_grid(model_grid, validate=True)
        mps_atlas_set = utils.MPS_ATLAS_SELECTORS.get(model_grid)

        metallicity = resolve_metallicity(
            metallicity, model_grid, feh=feh, mh=mh, default=0.0
        )
        selected_metallicity = None

        # Define grid points. SPHINX is sparse, so derive the selected C/O slice
        # from the exact filenames in the extracted V4 archive.
        sphinx_combinations = None
        mps_atlas_combinations = None
        if model_grid == "sphinx-ii" and alpha != 0.0:
            raise ValueError("SPHINX II has no alpha-enhancement axis. Use mixing_length for convection.")
        selection = select_slice(model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity)
        if model_grid == "sphinx-i":
            self.grid_points, sphinx_combinations, co_ratio = _sphinx_grid_slice(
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
            self.grid_points, mps_atlas_combinations = _mps_atlas_grid_slice(
                mps_atlas_set
            )
            _validate_mps_atlas_ranges(
                teff, logg, metallicity, self.grid_points, mps_atlas_set
            )
        elif selection is None:
            self.grid_points = utils.GRID_POINTS[model_grid]
        if selection is None:
            self.grid_teffs = self.grid_points["grid_teffs"]
            self.grid_loggs = self.grid_points["grid_loggs"]
            self.grid_metallicities = self.grid_points["grid_metallicities"]

        if model_grid == "phoenix-aces":
            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg/(s * cm^3)")
            cache_dir = utils.get_library_root() / "phoenix"
            cache_dir.mkdir(parents=True, exist_ok=True)

            ftp_url = "ftp://phoenix.astro.physik.uni-goettingen.de"
            fname_str = (
                "lte{:05.0f}-{:0.2f}{:+0.1f}."
                + "PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
            )

            # The convention of the PHOENIX model grids is that
            # [Fe/H] = 0.0 is written as a negative number.
            if metallicity == 0:
                metallicity = -0.0

            # Load the wavelength array
            wave_local_path = cache_dir / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
            try:
                wave_lib = fits.getdata(wave_local_path)
            except FileNotFoundError:
                wave_remote_path = os.path.join(
                    ftp_url, "HiResFITS", "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
                )
                utils.download_file(wave_remote_path, wave_local_path, verbose)
                wave_lib = fits.getdata(wave_local_path)

            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            model_in_grid = all([teff_in_grid, logg_in_grid, metallicity_in_grid])
            if not interpolate and not model_in_grid:
                teff = utils.nearest(self.grid_teffs, teff)
                logg = utils.nearest(self.grid_loggs, logg)
                metallicity = utils.nearest(self.grid_metallicities, metallicity)
                model_in_grid = True  # force nearest model retrieval
            if not model_in_grid:
                if teff_in_grid:
                    teff_bds = [teff, teff]
                else:
                    teff_bds = utils.find_bounds(self.grid_teffs, teff)
                if logg_in_grid:
                    logg_bds = [logg, logg]
                else:
                    logg_bds = utils.find_bounds(self.grid_loggs, logg)
                if metallicity_in_grid:
                    metallicity_bds = [metallicity, metallicity]
                else:
                    metallicity_bds = utils.find_bounds(self.grid_metallicities, metallicity)

                flux_dict = {}
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            fname = fname_str.format(tt, gg, ff)
                            flux_dict[tt][gg][ff] = utils.load_flux_array(
                                fname, cache_dir, ftp_url
                            )

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            elif model_in_grid:
                # Load the flux array
                fname = fname_str.format(teff, logg, metallicity)
                flux = utils.load_flux_array(fname, cache_dir, ftp_url)

        elif model_grid == "newera-hsr":
            import h5py

            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg / (s * cm^3)")
            cache_dir = utils.get_library_root() / "newera"
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Ensure metallicity is float-compatible with naming convention
            if metallicity == 0:
                metallicity = -0.0

            # Define bounds
            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            on_backbone = all([teff_in_grid, logg_in_grid, metallicity_in_grid])
            native_entries = utils.load_newera_model_list(cache_dir=cache_dir)["entries"]
            native_key = utils._normalize_newera_key(teff, logg, metallicity, alpha)
            model_in_grid = native_key in native_entries
            alpha_in_grid = alpha in self.grid_points.get("grid_alphas", [0.0])
            use_alpha = metallicity >= -2.0 and metallicity <= 0.0 and alpha_in_grid

            def load_flux_from_h5(teff_, logg_, metallicity_, alpha_=0.0):
                local_path = utils.download_newera_file(
                    teff_, logg_, metallicity_, alpha_, cache_dir=cache_dir
                )
                with h5py.File(local_path, "r") as h5:
                    # Wavelengths in vacuum Ångströms
                    wl = h5["PHOENIX_SPECTRUM/wl"][:]

                    # Flux is log10(F_lambda) in erg / (s cm² cm)
                    log_flux = h5["PHOENIX_SPECTRUM/flux"][:]
                    flux_per_cm = 10**log_flux

                return wl, flux_per_cm

            if not model_in_grid and not interpolate:
                teff = utils.nearest(self.grid_teffs, teff)
                logg = utils.nearest(self.grid_loggs, logg)
                metallicity = utils.nearest(self.grid_metallicities, metallicity)
                native_key = utils._normalize_newera_key(teff, logg, metallicity, alpha)
                if native_key not in native_entries:
                    raise FileNotFoundError(f"No native NewEra model for {native_key}")
                model_in_grid = True

            if not model_in_grid and on_backbone:
                raise FileNotFoundError(f"No native NewEra model for {native_key}")

            if not model_in_grid:
                teff_bds = utils.find_bounds(self.grid_teffs, teff)
                logg_bds = utils.find_bounds(self.grid_loggs, logg)
                metallicity_bds = utils.find_bounds(self.grid_metallicities, metallicity)

                flux_dict = {}
                wave_lib = None
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            wl, flx = load_flux_from_h5(tt, gg, ff, alpha)
                            flux_dict[tt][gg][ff] = flx
                            if wave_lib is None:
                                wave_lib = wl

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            else:
                wave_lib, flux = load_flux_from_h5(teff, logg, metallicity, alpha)
                selected_metallicity = native_key[2]

        elif model_grid in utils.NEWERA_TARBALLS:
            grid_name = model_grid
            lib_wave_unit = u.nm
            lib_flux_unit = u.W / (u.m**2 * u.nm)

            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            on_backbone = all([teff_in_grid, logg_in_grid, metallicity_in_grid])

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
                    (self.grid_teffs, self.grid_loggs, self.grid_metallicities),
                )
                model_in_grid = selected_metallicity is not None
                if model_in_grid:
                    wave_lib = load_wave(teff, logg, selected_metallicity, alpha)
                else:
                    teff_bds, logg_bds, metallicity_bds = bounds
            else:
                # Preserve the existing exact/nearest non-interpolating lookup.
                try:
                    wave_lib = load_wave(teff, logg, metallicity, alpha)
                    model_in_grid = True
                except ValueError:
                    model_in_grid = False

            if not model_in_grid and on_backbone:
                raise ValueError(
                    f"No native {grid_name} model for Teff={teff}, "
                    f"logg={logg}, metallicity={metallicity}, alpha={alpha}"
                )

            if not model_in_grid and not interpolate:
                teff = utils.nearest(self.grid_teffs, teff)
                logg = utils.nearest(self.grid_loggs, logg)
                metallicity = utils.nearest(self.grid_metallicities, metallicity)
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
                            if wave_lib is None:
                                wave_lib = load_wave(tt, gg, ff, alpha)
                            flux_dict[tt][gg][ff] = load_flux(tt, gg, ff, alpha)

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            else:
                flux = load_flux(teff, logg, selected_metallicity, alpha)

        elif model_grid == "drift-phoenix":
            # Only works if the user has already cached the DRIFT-PHOENIX model grid
            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg/(s * cm^2 * angstrom)")
            cache_dir = utils.get_library_root() / "drift-phoenix"
            cache_dir.mkdir(parents=True, exist_ok=True)

            fname_str = "lte_{:4.0f}_{:0.1f}{:+0.1f}.7.dat.txt"

            # Preserve the legacy DRIFT-PHOENIX filename convention: zero
            # metallicity is written as a negative number.
            if metallicity == 0:
                metallicity = -0.0

            # Load the wavelength array
            wave_local_path = cache_dir / "lte_1000_3.0-0.0.7.dat.txt"
            wave_lib = np.loadtxt(wave_local_path, unpack=True, usecols=0)

            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            model_in_grid = all([teff_in_grid, logg_in_grid, metallicity_in_grid])
            if not model_in_grid:
                if teff_in_grid:
                    teff_bds = [teff, teff]
                else:
                    teff_bds = utils.find_bounds(self.grid_teffs, teff)
                if logg_in_grid:
                    logg_bds = [logg, logg]
                else:
                    logg_bds = utils.find_bounds(self.grid_loggs, logg)
                if metallicity_in_grid:
                    metallicity_bds = [metallicity, metallicity]
                else:
                    metallicity_bds = utils.find_bounds(self.grid_metallicities, metallicity)

                flux_dict = {}
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            fname = fname_str.format(tt, gg, ff)
                            flux_dict[tt][gg][ff] = np.loadtxt(
                                cache_dir / fname, unpack=True, usecols=1
                            )

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            elif model_in_grid:
                # Load the wavelength and flux arrays
                fname = fname_str.format(teff, logg, metallicity)
                wave_lib, flux = np.loadtxt(cache_dir / fname, unpack=True)

        elif model_grid == "nextgen-solar":
            # Only works if the user has already cached the NextGen model grid
            lib_wave_unit = u.AA
            lib_flux_unit = u.Unit("erg/(s * cm^2 * angstrom)")
            cache_dir = utils.get_library_root() / "nextgen-solar"
            cache_dir.mkdir(parents=True, exist_ok=True)

            fname_str = "lte{:05.0f}_{:+0.1f}_{:+.1f}_NextGen-solar.dat"

            # Load the wavelength array
            wave_local_path = cache_dir / "lte01600_+5.5_+0.0_NextGen-solar.dat"
            wave_lib = np.loadtxt(wave_local_path, unpack=True, usecols=0)

            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            model_in_grid = all([teff_in_grid, logg_in_grid, metallicity_in_grid])
            if not model_in_grid:
                if teff_in_grid:
                    teff_bds = [teff, teff]
                else:
                    teff_bds = utils.find_bounds(self.grid_teffs, teff)
                if logg_in_grid:
                    logg_bds = [logg, logg]
                else:
                    logg_bds = utils.find_bounds(self.grid_loggs, logg)
                if metallicity_in_grid:
                    metallicity_bds = [metallicity, metallicity]
                else:
                    metallicity_bds = utils.find_bounds(self.grid_metallicities, metallicity)

                flux_dict = {}
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            fname = fname_str.format(tt, gg, ff)
                            flux_dict[tt][gg][ff] = np.loadtxt(
                                cache_dir / fname, unpack=True, usecols=1
                            )

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            elif model_in_grid:
                # Load the wavelength and flux arrays
                fname = fname_str.format(teff, logg, metallicity)
                wave_lib, flux = np.loadtxt(cache_dir / fname, unpack=True)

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

            teff_in_grid = teff in self.grid_teffs
            logg_in_grid = logg in self.grid_loggs
            metallicity_in_grid = metallicity in self.grid_metallicities
            model_in_grid = all([teff_in_grid, logg_in_grid, metallicity_in_grid])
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
            if not model_in_grid:
                if teff_in_grid:
                    teff_bds = [teff, teff]
                else:
                    teff_bds = _flanking_values(self.grid_teffs, teff)
                if logg_in_grid:
                    logg_bds = [logg, logg]
                else:
                    logg_bds = _flanking_values(self.grid_loggs, logg)
                if metallicity_in_grid:
                    metallicity_bds = [metallicity, metallicity]
                else:
                    metallicity_bds = _flanking_values(self.grid_metallicities, metallicity)

                flux_dict = {}
                wave_lib = None
                for tt in teff_bds:
                    flux_dict[tt] = {}
                    for gg in logg_bds:
                        flux_dict[tt][gg] = {}
                        for ff in metallicity_bds:
                            wavelength_, flux_ = load_wave_flux(tt, gg, ff)
                            if wave_lib is None:
                                wave_lib = wavelength_
                            elif not np.array_equal(wave_lib, wavelength_):
                                raise ValueError(
                                    "SPHINX spectra required for interpolation "
                                    "do not share a wavelength grid."
                                )
                            flux_dict[tt][gg][ff] = flux_

                flux = utils.trilinear_interpolate(
                    flux_dict, (teff_bds, logg_bds, metallicity_bds), (teff, logg, metallicity)
                )

            elif model_in_grid:
                wave_lib, flux = load_wave_flux(teff, logg, metallicity)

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
                teff_bds = _flanking_values(self.grid_teffs, teff)
                logg_bds = _flanking_values(self.grid_loggs, logg)
                metallicity_bds = _flanking_values(self.grid_metallicities, metallicity)

                flux_dict = {}
                wave_lib = None
                try:
                    for tt in teff_bds:
                        flux_dict[tt] = {}
                        for gg in logg_bds:
                            flux_dict[tt][gg] = {}
                            for ff in metallicity_bds:
                                wavelength_, flux_ = load_wave_flux(tt, gg, ff)
                                if wave_lib is None:
                                    wave_lib = wavelength_
                                elif not np.array_equal(wave_lib, wavelength_):
                                    raise ValueError(
                                        "MPS-ATLAS spectra required for "
                                        "interpolation do not share a wavelength "
                                        "grid."
                                    )
                                flux_dict[tt][gg][ff] = flux_
                except ValueError as exc:
                    raise ValueError(
                        f"Cannot interpolate this MPS-ATLAS {mps_atlas_set} "
                        "point because the selected set lacks a required "
                        f"corner model: {exc}"
                    ) from exc

                flux = utils.trilinear_interpolate(
                    flux_dict,
                    (teff_bds, logg_bds, metallicity_bds),
                    (teff, logg, metallicity),
                )

        # Load `~speclib.Spectrum` object
        spec = Spectrum(
            spectral_axis=wave_lib * lib_wave_unit,
            flux=flux * lib_flux_unit,
        )
        # Ensure spectra are ordered correctly.
        idx_order = np.argsort(spec.wavelength)
        spec = Spectrum(
            spectral_axis=spec.wavelength[idx_order], flux=spec.flux[idx_order]
        )
        # Change to default units
        default_wave_unit = u.AA
        default_flux_unit = u.Unit("erg/(s * cm^2 * angstrom)")
        spec = Spectrum(
            spectral_axis=spec.spectral_axis.to(default_wave_unit),
            flux=spec.flux.to(default_flux_unit),
        )

        # Crop to wavelength min and max, if given
        if not all(v is None for v in [wl_min, wl_max]):
            if wl_min is None:
                wl_min = spec.wavelength.min()
            if wl_max is None:
                wl_max = spec.wavelength.max()
            mask = np.logical_or(spec.wavelength <= wl_min, spec.wavelength >= wl_max)
            spec = Spectrum(spectral_axis=spec.wavelength[~mask], flux=spec.flux[~mask])

        # Resample the spectrum to the desired wavelength array
        if wavelength is not None:
            spec = spec.resample(wavelength)

        spec.model_grid = model_grid
        if model_grid in METALLICITY_TYPES:
            spec.meta.update(
                source_library=model_grid,
                teff=float(teff),
                logg=float(logg),
                metallicity=float(
                    metallicity if selected_metallicity is None else selected_metallicity
                ),
                metallicity_type=METALLICITY_TYPES[model_grid],
            )
        if selection is not None:
            spec.grid_points = {key: axis.copy() for key, axis in selection.axes.items()}
            spec.grid_teffs = spec.grid_points["grid_teffs"]
            spec.grid_loggs = spec.grid_points["grid_loggs"]
            spec.grid_metallicities = spec.grid_points["grid_metallicities"]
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

    @u.quantity_input(wavelength=u.AA)
    def resample(self, wavelength, taper=False):
        """
        Resample a per-wavelength spectral density.

        Parameters
        ----------
        wavelength : `~astropy.units.Quantity`
            A new wavelength axis. Unit must be specified.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
             A resampled spectrum of the same semantic class as the input.

        Notes
        -----
        Explicit ``valid_intervals`` are processed independently. Centers and
        implicit bin edges must stay inside valid, sampled coverage, even with
        ``taper=True``. At least two centers per requested interval are needed.
        """
        if self.valid_intervals is not None:
            return _resample_with_coverage(self, wavelength, taper)
        if taper:
            force = "taper"
        else:
            force = None
        # Convert wavelengths arrays to same unit
        wave_old = self.wavelength.to(u.AA)
        wave_new = wavelength.to(u.AA)
        # waveunits = "angstrom"

        # The input value without a unit
        flux_old = self.flux.value

        # Make an observation object with synphot
        spectrum = sp.spectrum.SourceSpectrum(
            sp.models.Empirical1D, points=wave_old, lookup_table=flux_old
        )
        throughput = np.ones(len(wave_old)) * u.dimensionless_unscaled
        filt = sp.spectrum.SpectralElement(
            sp.models.Empirical1D,
            points=wave_old,
            lookup_table=throughput,
        )
        obs = sp.observation.Observation(spectrum, filt, binset=wave_new, force=force)

        # Save the new binned flux array in a `~speclib.Spectrum` object
        spec_new = type(self)(
            spectral_axis=wavelength,
            flux=obs.binflux.value * self.flux.unit,
            meta=copy.deepcopy(self.meta),
        )

        return spec_new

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
            A new spectrum of the same semantic class as the input.
        """
        if wl_min is None:
            wl_min = self.wavelength.min()
        if wl_max is None:
            wl_max = self.wavelength.max()
        if wl_min > wl_max:
            raise ValueError("wl_min must not exceed wl_max")
        selected = (self.wavelength >= wl_min) & (self.wavelength <= wl_max)
        if not np.any(selected):
            raise ValueError("The requested interval contains no wavelength samples")
        metadata = copy.deepcopy(self.meta)
        if self.valid_intervals is not None:
            metadata["valid_intervals"] = clipped_intervals(
                self.valid_intervals, wl_min, wl_max, self.wavelength[selected]
            )
        return type(self)(
            spectral_axis=self.wavelength[selected],
            flux=self.flux[selected],
            meta=metadata,
        )

    @u.quantity_input(delta_lambda=u.AA)
    def regularize(self, delta_lambda=None):
        """
        Resample a spectrum to a regularly spaced wavelength grid.

        Parameters
        ----------
        delta_lambda : `~astropy.units.Quantity`, optional
            The spacing of the new wavelength grid. Defaults to the smallest
            spacing in the orignal grid.

        Returns
        -------
        spec_new : `~speclib.Spectrum`
            A resampled spectrum.
        """
        require_continuous_coverage(self)
        if self.valid_intervals is not None:
            if delta_lambda is None:
                delta_lambda = np.min(np.abs(np.diff(self.wavelength)))
            step = _validate_delta_lambda(delta_lambda)
            lower, upper = self.wavelength.to_value(u.AA).min(), self.wavelength.to_value(u.AA).max()
            count = int(np.floor((upper - lower) / step))
            if count < 2:
                raise ValueError("Regularization needs at least two bins within sampled coverage")
            centers = (lower + (np.arange(count) + .5)*step)*u.AA
            return self.resample(centers)
        wl_min = self.wavelength.min()
        wl_max = self.wavelength.max()
        if delta_lambda is None:
            delta_lambda = np.diff(self.wavelength).min()
        n_points = int((wl_max.value - wl_min.value) / delta_lambda.value)
        regular_grid = (
            np.linspace(wl_min.value, wl_max.value, n_points) * delta_lambda.unit
        )
        spec_new = self.resample(regular_grid)

        return spec_new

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

        Features within four Gaussian standard deviations of a boundary can
        lose flux or have a truncated profile because no spectrum is invented
        outside the observed range. Masked spectra and spectra with uncertainty
        arrays are rejected because propagating that state is outside the scope
        of this operation.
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
        the requested broadening. Wavelength-dependent resolving power is not
        supported. Features within four Gaussian standard deviations of a
        boundary do not have the same flux or resolution guarantees as interior
        features. Masked spectra and spectra with uncertainty arrays are
        rejected.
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
        Operations whose estimated sparse plan exceeds the work or memory
        safety limit are rejected.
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
        mode : str or speclib.instruments.InstrumentProfile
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
        Spectrum
            An independent ordinary spectrum containing only valid samples
            (with ``on_invalid="nan"``, exactly the requested ``wavelength``
            with NaN flux in unsupported bins; see :attr:`valid_mask`),
            with explicit ``valid_intervals`` coverage metadata. Without
            resampling, original wavelength samples are retained. Wavelength
            orientation follows the input or explicit requested coordinates.
            For explicit ``wavelength``, ``valid_intervals`` is the coverage
            actually returned: the outer implicit bin edges within each
            requested profile interval. Otherwise it is the nominal profile
            coverage. The nominal bounds always remain in
            ``meta['instrument_profile']['valid_intervals_um']``.

        Notes
        -----
        Convolution reuses :meth:`set_variable_resolving_power` machinery before
        cropping or resampling. Each requested interval requires real source
        and calibration coverage for all contributing source-centered kernels,
        including their normalization support, bounded locally in each
        calibration cell. For the default and generated sampling this is the
        whole profile interval; for explicit ``wavelength`` it is the output
        region (outer implicit bin edges) of each interval containing
        requested centers, so a partial-band request needs only local
        padding. Intervals with no requested centers are not required.
        Insufficient coverage or
        sampling raises an error. Source flux within output detector gaps
        contributes to convolution before cropping.

        With ``on_invalid="nan"`` each requested bin is classified using the
        implicit edges of the *complete* requested array, so excluding a bin
        never changes a neighbor's width. A bin is supported only if both its
        edges lie in one explicit interval (not across a detector gap) and the
        resolving-power calibration covers its convolution padding. Supported
        bins agree with strict results using the same original bin edges and
        convolution window to round-off; unsupported bins are NaN. Different
        convolution windows can introduce discretization differences.
        ``valid_intervals`` covers only supported bins and
        ``meta['instrument_profile']`` records ``requested_bins`` and
        ``valid_bins``. Inadequate *source-model* coverage or sampling is not
        an unsupported instrument bin and still raises. No flux or calibration
        is extrapolated. NaN bins are not data: convolution and
        coverage-aware operations reject them, and ``resample()``/``bin()``
        use only supported samples.
        Masked spectra and uncertainties are unsupported, as in the generic
        convolution methods. Resampling uses :meth:`resample` (implicit bins);
        use :meth:`bin` separately for measured observational bin widths.

        This assumes negligible intrinsic source widths and applies no finite
        model-resolution correction, throughput, noise, or detector effects.
        Unknown native resolution is the caller's responsibility. Numeric
        ``meta['native_resolving_power']`` is checked when supplied; descriptive
        native-resolution metadata produces a warning.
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
        Bin a model spectrum within specified wavelength bins.

        Parameters
        ----------
        center : `~astropy.units.Quantity`
            The centers of the wavelength bins.

        width : `~astropy.units.Quantity`
            The widths of the wavelength bins.

        Returns
        -------
        `~speclib.BinnedSpectrum`

        Notes
        -----
        With explicit coverage, bins must lie entirely in a valid, sampled
        interval. Gap-straddling bins are rejected, including valid centers
        whose edges enter a gap. Result coverage is the union of bin extents.

        """
        binned_fluxes = _bin_with_coverage(self, center, width)
        return BinnedSpectrum(center, width, binned_fluxes,
                              meta=_binned_metadata(self, center, width))


class BinnedSpectrum(object):
    """
    Represents a spectrum that has been binned into specified wavelength intervals.

    Useful for simulating photometric measurements or spectral channels.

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
        The binned flux array.
    """

    @u.quantity_input(center=u.AA, width=u.AA)
    def __init__(self, center, width, flux, meta=None):
        """
        Parameters
        ----------
        center : `~astropy.units.Quantity`
            The centers of the wavelength bins.

        width : `~astropy.units.Quantity`
            The widths of the wavelength bins.

        flux : `~astropy.units.Quantity` or array-like
            Mean flux density in each bin. Include units when constructing
            a spectrum directly.
        meta : dict, optional
            Metadata copied into the result.
        """
        self.center = center
        self.width = width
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
        self.center = center
        self.width = width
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
        Other arguments passed to :class:`specutils.Spectrum`.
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
        self._spectra = tuple(
            SpecificIntensitySpectrum(
                spectral_axis=self.spectral_axis.copy(),
                intensity=self.intensity[index].copy(),
                meta={
                    **copy.deepcopy(self.meta),
                    "mu": float(mu_value),
                    "native_mu": float(mu_value),
                },
            )
            for index, mu_value in enumerate(self.mu)
        )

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
        """Tuple of spectra ordered like :attr:`mu`."""

        return self._spectra

    def __len__(self):
        return len(self._spectra)

    def __iter__(self):
        return iter(self._spectra)

    def __getitem__(self, index):
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("SpecificIntensityGrid indices must be integers or slices")
        if not isinstance(index, (int, np.integer, slice)):
            raise TypeError("SpecificIntensityGrid indices must be integers or slices")
        return self._spectra[index]

    def at_mu(self, mu):
        """Return the spectrum at one exact native ``mu``.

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
        return self._spectra[int(matches[0])]


class SpectralGrid(MetallicityGridMetadata):
    """
    Represents a multi-dimensional grid of synthetic spectra from a model library.

    Provides fast access to preloaded spectra and supports trilinear interpolation
    in (Teff, logg, native metallicity) space.

    Attributes
    ----------
    teff_bds : iterable
        The lower and upper bounds of the model temperatures to load.

    logg_bds : iterable
        The lower and upper bounds of the model logg values to load.

    metallicity_bds : iterable
        The lower and upper bounds of the native metallicity coordinate to load.

    wavelength : `~astropy.units.Quantity`
        Wavelengths of the interpolated spectrum.

    fluxes : dict
        The fluxes of the model grid. Sorted by fluxes[teff][logg][metallicity].

    model_grid : str
        Accepted model selector. PHOENIX-ACES, SPHINX I V4, and the reduced NewEra
        products are the primary documented families; compatibility selectors
        have additional cache requirements.

    """

    def _clip_bounds_to_grid(
        self,
        bounds,
        grid_values: np.ndarray,
        param_name: str,
    ) -> tuple[float, float]:
        """Clip the requested bounds to the available grid range.

        Parameters
        ----------
        bounds : iterable
            Two-element sequence specifying the requested lower and upper bound.
        grid_values : `numpy.ndarray`
            The discrete grid values available for the parameter.
        param_name : str
            Name of the parameter, used in warning messages.

        Returns
        -------
        tuple of float
            The bounds snapped to valid grid values.
        """

        values = np.asarray(bounds, dtype=float)
        if values.shape != (2,):
            raise ValueError(f"{param_name} must contain exactly two bounds.")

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

        lower_candidates = grid_values[grid_values <= clipped_lower]
        if lower_candidates.size:
            aligned_lower = float(lower_candidates.max())
        else:
            aligned_lower = grid_min

        upper_candidates = grid_values[grid_values >= clipped_upper]
        if upper_candidates.size:
            aligned_upper = float(upper_candidates.min())
        else:
            aligned_upper = grid_max

        clipped_bounds = (aligned_lower, aligned_upper)

        if clipped_lower != lower or clipped_upper != upper:
            warnings.warn(
                f"{param_name} {(lower, upper)} truncated to valid range {clipped_bounds}",
                UserWarning,
            )

        return clipped_bounds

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
        """
        Parameters
        ----------
        teff_bds : iterable
            The lower and upper bounds of the model temperatures to load.

        logg_bds : iterable
            The lower and upper bounds of the model logg values to load.

        metallicity_bds : iterable
            The lower and upper bounds of the native metallicity coordinate to load.

        mh_bds : iterable, optional
            Native bounds alias for [M/H] grids. Supply exactly one bounds
            form; no [Fe/H]-to-[M/H] conversion is performed.

        wavelength : `~astropy.units.Quantity`, optional
            Wavelengths of the interpolated spectrum.

        spectral_resolution : `~astropy.units.Quantity`
            Constant Gaussian FWHM in wavelength to apply to every spectrum.

        spectral_resolving_power : float or `~astropy.units.Quantity`, optional
            Constant resolving power to apply to every spectrum.

        model_grid : str, optional
            Model-library selector (default: ``"phoenix-aces"``).

        co_ratio : float, optional
            Fixed elemental C/O number ratio, required for both SPHINX libraries.

        cloud_model, mixing_length, cloud_opacity : optional
            Fixed SPHINX II selections as in :meth:`Spectrum.from_grid`.
        """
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
        self.model_set = utils.MPS_ATLAS_SELECTORS.get(self.model_grid)
        self._sphinx_ii = select_slice(self.model_grid, co_ratio, cloud_model, mixing_length, cloud_opacity)
        if self._sphinx_ii is not None:
            self.grid_points = {key: axis.copy() for key, axis in self._sphinx_ii.axes.items()}
            sparse_combinations = self._sphinx_ii.points
        elif self.model_grid == "sphinx-i":
            self.grid_points, _, self.co_ratio = _sphinx_grid_slice(co_ratio)
        elif self.model_set is not None:
            self.grid_points, sparse_combinations = _mps_atlas_grid_slice(
                self.model_set
            )
        else:
            self.grid_points = utils.GRID_POINTS[self.model_grid]
        self.grid_teffs = self.grid_points["grid_teffs"]
        self.grid_loggs = self.grid_points["grid_loggs"]
        self.grid_metallicities = self.grid_points["grid_metallicities"]

        # Then ensure that the bounds given are valid.
        self.teff_bds = self._clip_bounds_to_grid(teff_bds, self.grid_teffs, "teff_bds")
        self.logg_bds = self._clip_bounds_to_grid(logg_bds, self.grid_loggs, "logg_bds")
        self.metallicity_bds = self._clip_bounds_to_grid(metallicity_bds, self.grid_metallicities, "metallicity_bds")

        # Define the values covered in the grid
        subset = np.logical_and(
            self.grid_teffs >= self.teff_bds[0], self.grid_teffs <= self.teff_bds[1]
        )
        self.teffs = self.grid_teffs[subset]

        subset = np.logical_and(
            self.grid_loggs >= self.logg_bds[0], self.grid_loggs <= self.logg_bds[1]
        )
        self.loggs = self.grid_loggs[subset]

        subset = np.logical_and(
            self.grid_metallicities >= self.metallicity_bds[0], self.grid_metallicities <= self.metallicity_bds[1]
        )
        self.metallicities = self.grid_metallicities[subset]
        self._set_metallicity_metadata()

        # Load the fluxes
        fluxes = {}
        points = []
        data = []
        spec = None
        spectrum_kwargs = dict(kwargs)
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
            except (ValueError, FileNotFoundError) as exc:
                if self._sphinx_ii is not None or self.model_set is not None or (
                    isinstance(exc, FileNotFoundError)
                    and not self.model_grid.startswith("newera-")
                ):
                    raise
                # Skip combinations that do not exist in sparse grids.
                continue

            # Resample the spectrum to the desired wavelength array
            if wavelength is not None:
                spec = spec.resample(wavelength)

            fluxes[teff][logg][metallicity] = spec.flux
            points.append([teff, logg, metallicity])
            data.append(spec.flux.value)

        self.fluxes = fluxes

        if spec is not None:
            self.wavelength = spec.wavelength
            self.unit = spec.flux.unit
        else:
            self.wavelength = None
            self.unit = u.dimensionless_unscaled

        if points:
            self.points = np.array(points)
            if self._sphinx_ii is not None:
                self.meta["source_files"] = tuple(self._sphinx_ii.members[tuple(p)] for p in points)
            self.data = np.vstack(data)
            self.interpolator = NearestNDInterpolator(self.points, self.data)
        else:
            self.points = np.empty((0, 3))
            self.data = np.empty((0,))
            self.interpolator = None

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

    def _with_gaussian_convolution(self, plan):
        """Return an in-memory copy with a convolution plan applied."""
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
            convolved_values = _apply_gaussian_convolution_plan(flux.value, plan)
            convolved_flux = convolved_values * self.unit
            new_fluxes[teff][logg][metallicity] = convolved_flux
            new_rows.append(convolved_values)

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
        """Return a grid matched to an instrument profile.

        Parameters and scientific conventions match :meth:`Spectrum.observed_by`,
        including ``on_invalid``. With ``on_invalid="nan"`` every model shares
        the same validity mask and NaN columns (:attr:`valid_mask`), and one
        warning is issued per call. A convolution plan is built once per requested valid interval and reused
        for every stored spectrum. Always returns an ordinary independent
        SpectralGrid containing valid samples and explicit ``valid_intervals``
        metadata. No model files are loaded again.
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
        self, teff, logg, metallicity=UNSET, interpolate=True, *, feh=UNSET, mh=UNSET
    ):
        """
        Parameters
        ----------
        teff : float
            Effective temperature of the model in Kelvin.

        logg : float
            Surface gravity of the model in cgs units.

        metallicity : float
            Native metallicity coordinate of the selected model library.

        feh, mh : float, optional
            Native aliases as in ``Spectrum.from_grid``: ``feh`` only for
            PHOENIX-ACES, ``mh`` for [M/H] grids. Wrong aliases raise
            ``ValueError``. Supply exactly one coordinate form.

        interpolate : bool, optional
            Whether to interpolate between grid points. If `True` (default), the spectrum
            will be trilinearly interpolated in (Teff, logg, native metallicity) space. If `False`,
            the nearest available grid point will be used without interpolation.

        Returns
        -------
        flux : `~astropy.units.Quantity`
            The interpolated flux array as a 1-D vector aligned to ``self.wavelength``.
        """

        metallicity = resolve_metallicity(
            metallicity, self.model_grid, feh=feh, mh=mh
        )
        # First check that the values are within the grid
        teff_in_grid = self.teff_bds[0] <= teff <= self.teff_bds[1]
        logg_in_grid = self.logg_bds[0] <= logg <= self.logg_bds[1]
        metallicity_in_grid = self.metallicity_bds[0] <= metallicity <= self.metallicity_bds[1]

        booleans = [teff_in_grid, logg_in_grid, metallicity_in_grid]
        params = ["teff", "logg", "metallicity"]
        inputs = [teff, logg, metallicity]
        ranges = [self.teff_bds, self.logg_bds, self.metallicity_bds]

        if not all(booleans):
            message = "Input values are out of grid range.\n\n"
            for b, p, i, r in zip(booleans, params, inputs, ranges):
                if not b:
                    message += f"\tInput {p}: {i}. Valid range: {r}\n"
            raise ValueError(message)

        if self.model_grid in [
            "newera-gaia",
            "newera-jwst",
            "newera-lowres",
            "sphinx-i",
            "sphinx-ii",
            "mps-atlas-set1",
            "mps-atlas-set2",
        ]:
            if self.interpolator is None or not self.points.size:
                raise ValueError("SpectralGrid contains no spectra")

            if not interpolate:
                if self.model_grid in {
                    "sphinx-i",
                    "sphinx-ii",
                    "mps-atlas-set1",
                    "mps-atlas-set2",
                }:
                    nearest_index = _nearest_available_index(
                        self.points, (teff, logg, metallicity)
                    )
                    flux = self.data[nearest_index]
                else:
                    flux = self.interpolator((teff, logg, metallicity))
            else:
                try:
                    flux = utils.trilinear_interpolate(
                        self.fluxes,
                        (self.teffs, self.loggs, self.metallicities),
                        (teff, logg, metallicity),
                    )
                except KeyError:
                    if self.model_grid == "sphinx-ii":
                        raise ValueError("Selected SPHINX II slice lacks a required native corner model.") from None
                    if self.model_grid == "sphinx-i":
                        raise ValueError(
                            "Cannot interpolate this SPHINX point because the "
                            "selected C/O slice lacks a required corner model."
                        ) from None
                    if self.model_set is not None:
                        raise ValueError(
                            f"Cannot interpolate this MPS-ATLAS {self.model_set} "
                            "point because the selected set lacks a required "
                            "corner model."
                        ) from None
                    # Fall back to nearest-neighbour evaluation for sparse grids
                    flux = self.interpolator((teff, logg, metallicity))

            if not isinstance(flux, u.Quantity):
                flux = u.Quantity(flux, unit=self.unit, copy=False)
            else:
                flux = flux.to(self.unit)

            if flux.ndim > 1:
                # Some interpolators (e.g., nearest-neighbour fallbacks) can return
                # fluxes with a leading singleton dimension; flatten to a 1-D vector.
                flux = flux.reshape(-1)

            if flux.ndim != 1:
                raise ValueError(
                    "Interpolated flux has unexpected shape; expected a 1-D array"
                )

            return flux

        # If not interpolating, then just return the closest point in the grid.
        if not interpolate:
            teff = utils.nearest(self.teffs, teff)
            logg = utils.nearest(self.loggs, logg)
            metallicity = utils.nearest(self.metallicities, metallicity)

            return self.fluxes[teff][logg][metallicity]

        # Otherwise, interpolate using the helper
        return utils.trilinear_interpolate(
            self.fluxes,
            (self.teffs, self.loggs, self.metallicities),
            (teff, logg, metallicity),
        )

    def get_spectrum(
        self, teff, logg, metallicity=UNSET, interpolate=True, *, feh=UNSET, mh=UNSET
    ) -> Spectrum:
        """Return a complete spectrum using :meth:`get_flux` for interpolation.

        Parameter selection, bounds and metallicity aliases match
        :meth:`get_flux`. Wavelength, flux and metadata are copied, including
        instrument provenance and explicit wavelength coverage.

        Returns
        -------
        Spectrum
            An independent Speclib spectrum on the grid's wavelength axis.
            Use :meth:`get_flux` when only the flux Quantity is needed.
        """

        flux = self.get_flux(
            teff, logg, metallicity, interpolate=interpolate, feh=feh, mh=mh
        )
        metadata = copy.deepcopy(getattr(self, "meta", {}))
        if self.model_grid == "sphinx-ii":
            value = resolve_metallicity(metallicity, self.model_grid, feh=feh, mh=mh)
            query, nodes = _sphinx_ii_nodes(
                (teff, logg, value), (self.teffs, self.loggs, self.metallicities),
                self.points, interpolate,
            )
            metadata.update(teff=query[0], logg=query[1], metallicity=query[2],
                            source_files=tuple(self._sphinx_ii.members[node] for node in nodes))
        return Spectrum(
            spectral_axis=self.wavelength.copy(), flux=flux.copy(), meta=metadata,
        )


class BinnedSpectralGrid(MetallicityGridMetadata):
    """
    Represents a multi-dimensional grid of binned spectra from a model library.

    Supports trilinear interpolation over the parameter space.

    Attributes
    ----------
    teff_bds : iterable
        The lower and upper bounds of the model temperatures to load.

    logg_bds : iterable
        The lower and upper bounds of the model logg values to load.

    metallicity_bds : iterable
        The lower and upper bounds of the native metallicity coordinate to load.

    center : `~astropy.units.Quantity`
        The centers of the wavelength bins.

    width : `~astropy.units.Quantity`
        The widths of the wavelength bins.

    lower : `~astropy.units.Quantity`
        The lower bounds of the wavelength bins.

    upper : `~astropy.units.Quantity`
        The upper bounds of the wavelength bins.

    fluxes : dict
        The fluxes of the model grid. Sorted by fluxes[teff][logg][metallicity].

    model_grid : str
        Accepted model selector. Support and cache requirements vary by model
        family.

    """

    def __init__(
        self, teff_bds, logg_bds, metallicity_bds=UNSET, center=None, width=None,
        model_grid="phoenix-aces", *, mh_bds=UNSET, co_ratio=None,
        cloud_model=None, mixing_length=None, cloud_opacity=None, **kwargs
    ):
        """
        Parameters
        ----------
        teff_bds : iterable
            The lower and upper bounds of the model temperatures to load.

        logg_bds : iterable
            The lower and upper bounds of the model logg values to load.

        metallicity_bds : iterable
            The lower and upper bounds of the native metallicity coordinate to load.

        mh_bds : iterable, optional
            Native bounds alias for [M/H] grids. Supply exactly one bounds
            form. No abundance conversion is performed.

        center : `~astropy.units.Quantity`
            The centers of the wavelength bins.

        width : `~astropy.units.Quantity`
            The widths of the wavelength bins.

        model_grid : str, optional
            Accepted model selector. Support and cache requirements vary by
            model family.

        co_ratio, cloud_model, mixing_length, cloud_opacity : optional
            Fixed SPHINX selections as in :meth:`Spectrum.from_grid`.
        """
        reject_grid_metallicity_keywords(kwargs)
        self.model_grid = utils._normalize_model_grid(model_grid, validate=True)
        metallicity_bds = resolve_metallicity(
            metallicity_bds, self.model_grid, mh=mh_bds,
            parameter="metallicity_bds",
        )
        if center is None or width is None:
            raise TypeError("center and width are required")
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
            self.grid_points = utils.GRID_POINTS[self.model_grid]
        self.grid_teffs = self.grid_points["grid_teffs"]
        self.grid_loggs = self.grid_points["grid_loggs"]
        self.grid_metallicities = self.grid_points["grid_metallicities"]

        def align_bounds(bounds, axis, name):
            values = np.asarray(bounds)
            if selection is not None and (
                values.shape != (2,) or not axis.min() <= values[0] <= values[1] <= axis.max()
            ):
                raise ValueError(f"{name} must be ordered bounds within [{axis.min()}, {axis.max()}].")
            return axis[axis <= values.min()].max(), axis[axis >= values.max()].min()

        self.teff_bds = align_bounds(teff_bds, self.grid_teffs, "teff_bds")
        self.logg_bds = align_bounds(logg_bds, self.grid_loggs, "logg_bds")
        self.metallicity_bds = align_bounds(
            metallicity_bds, self.grid_metallicities, "metallicity_bds"
        )

        # Define the values covered in the grid
        subset = np.logical_and(
            self.grid_teffs >= self.teff_bds[0], self.grid_teffs <= self.teff_bds[1]
        )
        self.teffs = self.grid_teffs[subset]

        subset = np.logical_and(
            self.grid_loggs >= self.logg_bds[0], self.grid_loggs <= self.logg_bds[1]
        )
        self.loggs = self.grid_loggs[subset]

        subset = np.logical_and(
            self.grid_metallicities >= self.metallicity_bds[0], self.grid_metallicities <= self.metallicity_bds[1]
        )
        self.metallicities = self.grid_metallicities[subset]
        self._set_metallicity_metadata()

        # Load the fluxes
        self.center = center
        self.width = width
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
                        except (ValueError, FileNotFoundError):
                            if not self.model_grid.startswith("newera-"):
                                raise
                            continue
                        bs = spectrum.bin(center, width)
                        fluxes[teff][logg][metallicity] = bs.flux
        self.fluxes = fluxes

    def get_spectrum(
        self, teff, logg, metallicity=UNSET, interpolate=True, *, feh=UNSET, mh=UNSET
    ):
        """
        Parameters
        ----------
        teff : float
            Effective temperature of the model in Kelvin.

        logg : float
            Surface gravity of the model in cgs units.

        metallicity : float
            Native metallicity coordinate of the selected model library.

        feh, mh : float, optional
            Native aliases as in ``Spectrum.from_grid``: ``feh`` only for
            PHOENIX-ACES, ``mh`` for [M/H] grids. Supply only one form.

        interpolate : bool, optional
            Whether to interpolate between grid points. If `True` (default), the spectrum
            will be trilinearly interpolated in (Teff, logg, native metallicity) space. If `False`,
            the nearest available grid point will be used without interpolation.

        Returns
        -------
        flux : `~astropy.units.Quantity`
            The interpolated flux array.
        """

        metallicity = resolve_metallicity(
            metallicity, self.model_grid, feh=feh, mh=mh
        )
        # First check that the values are within the grid
        teff_in_grid = self.teff_bds[0] <= teff <= self.teff_bds[1]
        logg_in_grid = self.logg_bds[0] <= logg <= self.logg_bds[1]
        metallicity_in_grid = self.metallicity_bds[0] <= metallicity <= self.metallicity_bds[1]

        booleans = [teff_in_grid, logg_in_grid, metallicity_in_grid]
        params = ["teff", "logg", "metallicity"]
        inputs = [teff, logg, metallicity]
        ranges = [self.teff_bds, self.logg_bds, self.metallicity_bds]

        if not all(booleans):
            message = "Input values are out of grid range.\n\n"
            for b, p, i, r in zip(booleans, params, inputs, ranges):
                if not b:
                    message += f"\tInput {p}: {i}. Valid range: {r}\n"
            raise ValueError(message)

        if self.model_grid in ("sphinx-i", "sphinx-ii") or self.model_set is not None:
            if not self.points.size:
                raise ValueError("BinnedSpectralGrid contains no spectra")
            if not interpolate:
                nearest_index = _nearest_available_index(
                    self.points, (teff, logg, metallicity)
                )
                nearest_teff, nearest_logg, nearest_metallicity = self.points[
                    nearest_index
                ]
                return self.fluxes[nearest_teff][nearest_logg][nearest_metallicity]
            try:
                return utils.trilinear_interpolate(
                    self.fluxes,
                    (self.teffs, self.loggs, self.metallicities),
                    (teff, logg, metallicity),
                )
            except KeyError:
                if self.model_set is not None:
                    raise ValueError(
                        f"Cannot interpolate this MPS-ATLAS {self.model_set} "
                        "point because the selected set lacks a required corner "
                        "model."
                    ) from None
                if self.model_grid == "sphinx-ii":
                    raise ValueError("Selected SPHINX II slice lacks a required native corner model.") from None
                raise ValueError(
                    "Cannot interpolate this SPHINX point because the selected "
                    "C/O slice lacks a required corner model."
                ) from None

        # If not interpolating, then just return the closest point in the grid.
        if not interpolate:
            teff = utils.nearest(self.teffs, teff)
            logg = utils.nearest(self.loggs, logg)
            metallicity = utils.nearest(self.metallicities, metallicity)

            return self.fluxes[teff][logg][metallicity]

        # Otherwise, interpolate using the helper
        return utils.trilinear_interpolate(
            self.fluxes,
            (self.teffs, self.loggs, self.metallicities),
            (teff, logg, metallicity),
        )
