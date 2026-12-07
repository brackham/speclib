"""Independent Gaussian convolution and high-S/N diagnostics for issue 94.

Run from the repository root. See development/convolution-accuracy.md for inputs.
All internal wavelengths are vacuum Angstroms. JSON records go to stdout.
"""

import argparse
import hashlib
import itertools
import json
import warnings
from functools import lru_cache
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.special import ndtr

from speclib import Spectrum, core, get_profile

FLAM = u.erg / (u.s * u.cm**2 * u.AA)
FWHM = np.sqrt(8 * np.log(2))


def emit(case, **values):
    print(json.dumps({"case": case, **values}, allow_nan=False), flush=True)


def reference(wave, flux, curve, power, *, radius=9, output=None):
    """Direct source quadrature of lambda F_lambda in x=ln(lambda).

    Evaluate the Gaussian PDF at the actual returned coordinates. Normalize each
    source analytically over the finite domain, including its truncated wings.
    No work grid, kernel matrix, or remapping. Multiple flux columns share sums.
    """
    x = np.log(wave)
    dx = np.diff(x)
    widths = (np.r_[0, dx] + np.r_[dx, 0]) / 2
    sigma = 2 * np.arcsinh(0.5 / np.interp(wave, curve, power)) / FWHM
    norm = ndtr(np.minimum(radius, (x[-1] - x) / sigma)) - ndtr(
        np.maximum(-radius, (x[0] - x) / sigma)
    )
    amplitude = wave * widths / (np.sqrt(2 * np.pi) * sigma * norm)
    mass = amplitude[:, None] * np.asarray(flux).reshape(len(x), -1)
    output = wave if output is None else output
    target = np.log(output)
    result = np.zeros((len(target), mass.shape[1]))
    for j, (lo, hi) in enumerate(
        zip(
            target.searchsorted(x - radius * sigma),
            target.searchsorted(x + radius * sigma, "right"),
        )
    ):
        kernel = np.exp(-0.5 * ((target[lo:hi] - x[j]) / sigma[j]) ** 2)
        result[lo:hi] += kernel[:, None] * mass[j]
    return (result / output[:, None]).reshape((len(target), *np.shape(flux)[1:]))


def production(wave, flux, curve, power):
    plan = core._build_variable_resolving_power_plan(wave * u.AA, curve, power)
    columns = np.asarray(flux).reshape(len(wave), -1).T
    return np.stack(
        [core._apply_gaussian_convolution_plan(f, plan) for f in columns], axis=1
    ).reshape(np.shape(flux))


def metrics(model, truth):
    # Local relative errors for positive flux densities, in ppm.
    residual = 1e6 * (model / truth - 1)
    block = min(5, residual.size)
    return {
        "mean": float(residual.mean()),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "p95": float(np.percentile(abs(residual), 95)),
        "peak": float(abs(residual).max()),
        "coherent": float(
            abs(np.convolve(residual, np.ones(block) / block, "valid")).max()
        ),
    }


def line_stats(wave, line):
    area = np.trapezoid(line, wave)
    centroid = np.trapezoid(line * wave, wave) / area
    i = np.argmax(line)
    half = line[i] / 2
    left = np.interp(half, line[: i + 1], wave[: i + 1])
    right = np.interp(half, line[i:][::-1], wave[i:][::-1])
    return area, centroid, right - left


def remapping(wave, flux, curve, power, truth, inside):
    """Isolate work-grid placement, cell averaging and linear reconstruction."""
    x = np.log(wave)
    inv_fwhm = 1 / (2 * np.arcsinh(0.5 / np.interp(wave, curve, power)))
    metric = cumulative_trapezoid(inv_fwhm, x, initial=0)
    samples = int(np.ceil(20 * metric[-1])) + 1

    def density(target_x):
        target = np.exp(target_x)
        return target * reference(wave, flux, curve, power, output=target)

    for name in ("uniform log", "equal resolution"):
        if name == "uniform log":
            edges = np.linspace(x[0], x[-1], samples)
        else:
            edges = np.interp(np.linspace(0, metric[-1], samples), metric, x)
        centers = (edges[1:] + edges[:-1]) / 2

        # Two-point Gauss-Legendre mean of g over each work cell.
        offset = np.diff(edges) / (2 * np.sqrt(3))
        means = (density(centers - offset) + density(centers + offset)) / 2
        for sampling, values in (("point", density(centers)), ("mean", means)):
            result = np.interp(x[inside], centers, values) / wave[inside]
            emit(
                "remap",
                grid=name,
                sampling=sampling,
                central_r=int(power[2]),
                residual=metrics(result, truth[inside]),
            )


def synthetic():
    for samples in (4, 12, 48, 160):
        # Irregular spacing and a line center off both work and input grids.
        steps = np.arange(30 * samples + 1)
        x = (steps + 0.14 * np.sin(steps) - 15 * samples) / (samples * 1000)
        wave = 12000 * np.exp(x)
        center = 12000.37
        narrow = np.exp(-0.5 * (np.log(wave / center) * 1000 / 0.23) ** 2)
        edge = np.exp(-0.5 * ((x - x[0] - 0.00012) / 0.00019) ** 2)
        flux = np.column_stack((np.ones(len(x)), narrow, edge))
        for steep in (False, True):
            curve = np.array([wave[0], center - 6, center + 6, wave[-1]])
            power = np.array([780, 800, 1400 if steep else 802, 1150])
            ref = reference(wave, flux, curve, power)
            model = production(wave, flux, curve, power)
            inside = abs(x) < 0.009
            area, ctr, width = line_stats(wave, ref[:, 1])
            marea, mctr, mwidth = line_stats(wave, model[:, 1])
            abs_flux = model[:, 0] - 0.8 * model[:, 1]
            truth = ref[:, 0] - 0.8 * ref[:, 1]
            if samples == 48:
                remapping(wave, 1 - 0.8 * narrow, curve, power, truth, inside)
            ew = np.trapezoid(1 - truth[inside] / ref[inside, 0], wave[inside])
            model_ew = np.trapezoid(
                1 - abs_flux[inside] / model[inside, 0], wave[inside]
            )
            # Continuous source integral for the specified analytic input. The
            # two fine meshes share the boundary and the actual output samples.
            refined = []
            for density in (320, 640):
                fine = np.geomspace(wave[0], wave[-1], 30 * density + 1)
                line = np.exp(-0.5 * (np.log(fine / center) * 1000 / 0.23) ** 2)
                refined.append(
                    reference(fine, 1 - 0.8 * line, curve, power, output=wave[inside])
                )
            emit(
                "line",
                fine_reference_ppm=metrics(*refined)["peak"],
                source_quadrature_ppm=metrics(truth[inside], refined[-1])["peak"],
                samples=samples,
                steep=steep,
                absorption=metrics(abs_flux[inside], truth[inside]),
                continuum=metrics(model[inside, 0], ref[inside, 0]),
                ew_ppm=1e6 * (model_ew / ew - 1),
                area_ppm=1e6 * (marea / area - 1),
                centroid_A=mctr - ctr,
                r_percent=100 * (width / mwidth - 1),
                edge_flux_ppm=1e6
                * (np.trapezoid(model[:, 2], wave) / np.trapezoid(edge, wave) - 1),
                edge_peak_error=float(abs(model[:, 2] - ref[:, 2]).max()),
            )
        # Closed-form on an infinite log axis for stationary R, density Gaussian.
        sigma = 2 * np.arcsinh(0.5 / 1000) / FWHM
        width = np.hypot(0.00023, sigma)
        analytic = (
            (center / wave)
            * 0.00023
            / width
            * np.exp(-0.5 * (np.log(wave / center) / width) ** 2)
        )
        input_line = narrow * center / wave
        direct = reference(wave, input_line, wave[[0, -1]], [1000, 1000])
        const = Spectrum(spectral_axis=wave * u.AA, flux=input_line * FLAM)
        constant = const.set_spectral_resolving_power(1000).flux.value
        intrinsic = center * 0.00023
        linear_width = np.hypot(intrinsic, center / (1000 * FWHM))
        linear_flux = np.exp(-0.5 * ((wave - center) / intrinsic) ** 2)
        linear_truth = (intrinsic / linear_width) * np.exp(
            -0.5 * ((wave - center) / linear_width) ** 2
        )
        linear = Spectrum(spectral_axis=wave * u.AA, flux=linear_flux * FLAM)
        linear_result = linear.set_spectral_resolution(center / 1000 * u.AA)
        emit(
            "analytic",
            samples=samples,
            direct_peak_ppm=1e6 * abs(direct - analytic).max(),
            constant_width_peak_ppm=1e6
            * abs(linear_result.flux.value - linear_truth).max(),
            constant_r_peak_ppm=1e6 * abs(constant - analytic).max(),
        )


# Output intervals avoid detector edges. Each source includes real padding.
CASES = (
    ("Pandora-like", 10000, 15800),
    ("jwst/nirspec/prism/clear", 11000, 16000),
    ("jwst/niriss/soss/order1", 12500, 13500),
    ("jwst/nirspec/g235m/f170lp", 22600, 23900),
    ("jwst/nirspec/g235h/f170lp", 22900, 23500),
)
STARS = ((3500, 0.0), (4500, 0.0), (5800, 0.0), (3600, 0.0), (3500, 0.5), (3600, 0.5))


def unresolved_lines():
    # Vary subpixel phase. Compare FWHM on the native samples before binning.
    for mode, low, high in CASES[1:]:
        profile = get_profile(mode)
        curve, power = profile.wavelength.to_value(u.AA), profile.resolving_power
        center = np.sqrt(low * high)
        r = np.interp(center, curve, power)
        wave = center * np.exp(np.arange(-1024, 1025) / (128 * r))
        for phase in (0.0, 0.37):
            location = center * np.exp(phase / (128 * r))
            line = np.exp(-0.5 * (np.log(wave / location) * FWHM * r / 0.04) ** 2)
            model = production(wave, line, curve, power)
            ref = reference(wave, line, curve, power)
            _, centroid, width = line_stats(wave, model)
            _, ref_centroid, ref_width = line_stats(wave, ref)
            bins = center * np.exp((np.arange(-8, 9) + 0.25) / (2 * r))
            _, _, binned_width = line_stats(
                bins, bin_columns(wave, model[:, None], bins)[:, 0]
            )
            emit(
                "unresolved",
                mode=mode,
                phase=phase,
                r=r,
                target_r_percent=100 * (location / (width * r) - 1),
                reference_r_percent=100 * (ref_width / width - 1),
                centroid_A=centroid - ref_centroid,
                binned_apparent_r_percent=100 * (location / (binned_width * r) - 1),
            )


def read_models(directory):
    def read(name):
        path = directory / name
        with path.open("rb") as infile:
            emit(
                "input",
                name=name,
                sha256=hashlib.file_digest(infile, "sha256").hexdigest(),
            )
        return fits.getdata(path).astype(float)

    wave = read("WAVE_PHOENIX-ACES-AGSS-COND-2011.fits")
    fluxes = []
    for teff, feh in STARS:
        z = "-0.0" if feh == 0 else f"{feh:+.1f}"
        fluxes.append(
            read(f"lte{teff:05d}-4.50{z}.PHOENIX-ACES-AGSS-COND-2011-HiRes.fits") * 1e-8
        )
    return wave, np.column_stack(fluxes)


def stellar_grid(raw_wave, raw_flux, low, high, r, samples):
    """Integrate native line flux before reducing source sampling."""
    padding = 6 / r
    lo, hi = np.log([low, high]) + np.array([-padding, padding])
    if samples == 0:
        sl = slice(*raw_wave.searchsorted(np.exp([lo, hi])))
        return raw_wave[sl], raw_flux[sl]
    edges = np.exp(np.linspace(lo, hi, int(np.ceil((hi - lo) * r * samples)) + 1))
    start, stop = raw_wave.searchsorted(edges[[0, -1]])
    wave = raw_wave[start - 1 : stop + 1]
    values = raw_flux[start - 1 : stop + 1]
    integral = cumulative_trapezoid(values, wave, axis=0, initial=0)
    i = wave.searchsorted(edges) - 1
    offset = (edges - wave[i])[:, None]
    slope = np.diff(values, axis=0) / np.diff(wave)[:, None]
    at_edge = integral[i] + offset * (values[i] + 0.5 * offset * slope[i])
    return (edges[:-1] + edges[1:]) / 2, np.diff(at_edge, axis=0) / np.diff(edges)[
        :, None
    ]


def bin_columns(wave, flux, bins):
    return np.column_stack(
        [
            Spectrum(spectral_axis=wave * u.AA, flux=f * FLAM)
            .resample(bins * u.AA)
            .flux.value
            for f in flux.T
        ]
    )


def exact_bins(wave, flux, curve, power, bins, radius):
    """Analytic Gaussian probability in each detector bin, integrated in lambda."""
    mids = (bins[1:] + bins[:-1]) / 2
    edges = np.r_[2 * bins[0] - mids[0], mids, 2 * bins[-1] - mids[-1]]
    x = np.log(wave)
    sigma = 2 * np.arcsinh(0.5 / np.interp(wave, curve, power)) / FWHM
    widths = np.diff(np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]])

    def cdf(edge):
        return ndtr(np.clip((np.log(edge) - x) / sigma, -radius, radius))

    mass = wave * flux * widths / (cdf(wave[-1]) - cdf(wave[0]))
    return np.array(
        [(cdf(hi) - cdf(lo)) @ mass / (hi - lo) for lo, hi in itertools.pairwise(edges)]
    )


def fit_star(wave, flux, curve, power, bins):
    """Recover an interior PHOENIX temperature/metallicity with fixed or fitted R."""
    corner_models = [(3500, 0.0), (3600, 0.0), (3500, 0.5), (3600, 0.5)]
    corners = flux[:, [STARS.index(model) for model in corner_models]]
    truth = bin_columns(
        wave, reference(wave, corners.mean(axis=1), curve, power)[:, None], bins
    )[:, 0]

    # Reuse the four broadened corners during temperature and abundance steps.
    @lru_cache(maxsize=4)
    def templates(scale_r):
        return bin_columns(
            wave, production(wave, corners, curve, power * scale_r), bins
        )

    def residual(parameters):
        temp, metal, scale = parameters[:3]
        base, hot, rich, both = templates(
            parameters[3] if len(parameters) == 4 else 1.0
        ).T
        flux_model = (1 - metal) * ((1 - temp) * base + temp * hot) + metal * (
            (1 - temp) * rich + temp * both
        )
        return 1000 * (scale * flux_model / truth - 1)

    for free in (False, True):
        n_params = 4 if free else 3
        true = np.array([0.5, 0.5, 1.0, 1.0][:n_params])
        bounds = ([0, 0, 0.5, 0.98][:n_params], [1, 1, 1.5, 1.02][:n_params])
        fit = least_squares(
            residual,
            true,
            bounds=bounds,
            jac="3-point",
            diff_step=[1e-4, 1e-4, 1e-4, 5e-4][:n_params],
        )
        if not fit.success or fit.active_mask.any():
            raise RuntimeError(fit.message)
        _, singular, vt = np.linalg.svd(fit.jac, full_matrices=False)
        unc = np.sqrt(np.sum((vt.T / singular) ** 2, axis=1))
        units = np.array([100, 0.5, 1, 1][:n_params])
        emit(
            "fit",
            free_r=free,
            offset=((fit.x - true) * units).tolist(),
            sigma=(unc * units).tolist(),
            bias_in_sigma=((fit.x - true) / unc).tolist(),
        )


def detector_gap():
    mode = "jwst/nirspec/g235h/f170lp"
    profile = get_profile(mode)
    curve, power = profile.wavelength.to_value(u.AA), profile.resolving_power
    wave = np.geomspace(21800, 22900, 6501)
    # Features on the gap side of each threshold contribute to nearby valid bins.
    flux = (
        1
        + 0.7 * np.exp(-0.5 * ((wave - 22001) / 1.2) ** 2)
        - 0.5 * np.exp(-0.5 * ((wave - 22699) / 1.2) ** 2)
    )
    bins = np.arange(21902.0, 22800.0, 4.0)
    spec = Spectrum(spectral_axis=wave * u.AA, flux=flux * FLAM)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        observed = spec.observed_by(mode, wavelength=bins * u.AA, on_invalid="nan")
    valid = (bins + 2 <= 22000) | (bins - 2 >= 22700)
    np.testing.assert_array_equal(observed.valid_mask, valid)
    assert np.isnan(observed.flux.value[~valid]).all()
    ref = bin_columns(wave, reference(wave, flux, curve, power)[:, None], bins)[:, 0]
    emit(
        "gap",
        valid=int(valid.sum()),
        invalid=int((~valid).sum()),
        warnings=len(messages),
        max_line_signal=float(abs(ref[valid] - 1).max()),
        detector=metrics(observed.flux.value[valid], ref[valid]),
    )


def native_observation(raw_wave, raw_flux, mode, low, high, r, bins, curve, power):
    wave, flux = stellar_grid(raw_wave, raw_flux, low, high, r, samples=0)
    truth = exact_bins(wave, flux[:, 0], curve, power, bins, 9)
    spec = Spectrum(spectral_axis=wave * u.AA, flux=flux[:, 0] * FLAM)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        try:
            observed = spec.observed_by(mode, wavelength=bins * u.AA)
        except ValueError as exc:
            if "safety limit" not in str(exc):
                raise
            emit("native_budget", mode=mode, source_points=len(wave), error=str(exc))
            # Retain a neighboring center on each side to reproduce the original
            # implicit edges while requesting a shorter convolution window.
            prediction = np.empty(len(bins))
            for indices in np.array_split(np.arange(len(bins)), 4):
                start = max(0, indices[0] - 1)
                stop = min(len(bins), indices[-1] + 2)
                try:
                    part = spec.observed_by(mode, wavelength=bins[start:stop] * u.AA)
                except ValueError as chunk_error:
                    if "safety limit" not in str(chunk_error):
                        raise
                    emit("native_window_budget", mode=mode, bins=len(indices))
                    break
                prediction[indices] = part.flux.value[indices - start]
            else:
                emit(
                    "native_windows",
                    mode=mode,
                    detector=metrics(prediction, truth),
                    warnings=[str(message.message) for message in messages],
                )
        else:
            emit(
                "native_observation",
                mode=mode,
                source_points=len(wave),
                warnings=[str(message.message) for message in messages],
                detector=metrics(observed.flux.value, truth),
            )
    return truth


def optical_echelle(raw_wave, raw_flux):
    """Native PHOENIX sampling in a high-dispersion optical Mg b window."""
    low, high = 5155.0, 5188.0
    curve = np.array([5100.0, 5250.0])
    power = np.array([45000.0, 47000.0])
    r = np.interp(np.sqrt(low * high), curve, power)
    wave, flux = stellar_grid(raw_wave, raw_flux[:, :3], low, high, r, samples=0)
    bins = np.geomspace(low, high, round(np.log(high / low) * 2 * r) + 1)
    ref = reference(wave, flux, curve, power)
    model = production(wave, flux, curve, power)
    inside = (wave >= low) & (wave <= high)
    binned_ref = bin_columns(wave, ref, bins)
    binned_model = bin_columns(wave, model, bins)
    integrated = np.column_stack(
        [exact_bins(wave, f, curve, power, bins, 9) for f in flux.T]
    )
    # Keep source masses and detector edges fixed. Only the intermediate output
    # mesh changes, isolating the native-output interpolation error in deep lines.
    for factor in (1, 2, 4, 8):
        index = np.linspace(0, len(wave) - 1, factor * (len(wave) - 1) + 1)
        fine = np.interp(index, np.arange(len(wave)), wave)
        output = bin_columns(
            fine, reference(wave, flux, curve, power, output=fine), bins
        )
        emit(
            "echelle_output_sampling",
            factor=factor,
            peak_ppm=float(1e6 * abs(output / integrated - 1).max()),
        )
    for column, (teff, _) in enumerate(STARS[:3]):
        emit(
            "optical_echelle",
            teff=teff,
            r=r,
            bins=len(bins),
            input_per_fwhm=float(1 / (r * np.median(np.diff(np.log(wave))))),
            native=metrics(model[inside, column], ref[inside, column]),
            detector=metrics(binned_model[:, column], binned_ref[:, column]),
            integrated=metrics(
                binned_model[:, column],
                integrated[:, column],
            ),
        )


def stellar(directory):
    raw_wave, raw_flux = read_models(directory)
    optical_echelle(raw_wave, raw_flux)
    for mode, low, high in CASES:
        pandora = mode == "Pandora-like"
        if pandora:
            # Illustrative smooth low-R law across the NIR water band.
            curve, power = np.array([7500.0, 18500.0]), np.array([40.0, 60.0])
        else:
            profile = get_profile(mode)
            curve, power = profile.wavelength.to_value(u.AA), profile.resolving_power
        r = np.interp(np.sqrt(low * high), curve, power)
        bins = np.geomspace(low, high, round(np.log(high / low) * 2 * r) + 1)
        if not pandora:
            native_truth = native_observation(
                raw_wave, raw_flux, mode, low, high, r, bins, curve, power
            )
        for samples in (32, 0) if "g235h" in mode else (32,):
            wave, flux = stellar_grid(raw_wave, raw_flux, low, high, r, samples)
            assert curve[0] <= wave[0] < wave[-1] <= curve[-1]
            ref = reference(wave, flux[:, :3], curve, power)
            result = production(wave, flux, curve, power)
            inside = (wave >= low) & (wave <= high)
            binned_ref = bin_columns(wave, ref, bins)
            binned = bin_columns(wave, result, bins)
            exact = exact_bins(wave, flux[:, 0], curve, power, bins, 9)
            truncated = exact_bins(wave, flux[:, 0], curve, power, bins, 4)
            emit(
                "integration",
                mode=mode,
                samples=samples,
                sampled_output=metrics(binned_ref[:, 0], exact),
                four_sigma=metrics(truncated, exact),
            )
            if pandora or "g235h" in mode:
                # Interior stationary-R control with the same detector bins.
                flat_curve = np.array([r, r])
                stationary_ref = reference(wave, flux[:, 0], wave[[0, -1]], flat_curve)
                spec = Spectrum(spectral_axis=wave * u.AA, flux=flux[:, 0] * FLAM)
                fixed = spec.set_spectral_resolving_power(r).resample(bins * u.AA)
                fixed_ref = bin_columns(wave, stationary_ref[:, None], bins)[:, 0]
                emit(
                    "stationary",
                    mode=mode,
                    samples=samples,
                    detector=metrics(fixed.flux.value, fixed_ref),
                )
            if not pandora and samples:
                emit("source_rebin", mode=mode, detector=metrics(exact, native_truth))
            for j, (teff, _) in enumerate(STARS[:3]):
                emit(
                    mode,
                    samples=samples,
                    teff=teff,
                    r=r,
                    bins=len(bins),
                    absolute_peak_flam=float(
                        abs(binned[:, j] - binned_ref[:, j]).max()
                    ),
                    native=metrics(result[inside, j], ref[inside, j]),
                    detector=metrics(binned[:, j], binned_ref[:, j]),
                )

            # Unocculted cool spots, 5% disk coverage and 1% immaculate transit.
            def depth(f):
                return 0.01 / (0.95 + 0.05 * f[:, 0] / f[:, 1])

            emit(
                "spots",
                mode=mode,
                samples=samples,
                depth_peak_ppm=1e6 * abs(depth(binned) - depth(binned_ref)).max(),
            )
            if "g235h" in mode and samples == 32:
                fit_star(wave, flux, curve, power, bins)
            if not pandora:
                # Exercise public padding, cropping and detector resampling together.
                spec = Spectrum(spectral_axis=wave * u.AA, flux=flux[:, 0] * FLAM)
                observed = spec.observed_by(mode, wavelength=bins * u.AA)
                emit(
                    "observed_by",
                    mode=mode,
                    samples=samples,
                    detector=metrics(observed.flux.value, binned_ref[:, 0]),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phoenix", type=Path, help="Directory containing PHOENIX-ACES FITS files"
    )
    parser.add_argument(
        "--density", type=int, help="Override adaptive grid density for convergence"
    )
    args = parser.parse_args()
    if args.density:
        if hasattr(core, "_VARIABLE_GRID_DENSITIES"):
            core._VARIABLE_GRID_DENSITIES = (args.density,)
        else:  # v0.1.0b16 comparison
            core._VARIABLE_SAMPLES_PER_FWHM = args.density
    synthetic()
    detector_gap()
    unresolved_lines()
    if args.phoenix:
        stellar(args.phoenix)
