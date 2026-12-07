"""Time plan construction and reuse in a fresh process (macOS or Linux)."""

import argparse
import json
import platform
import resource
import sys
from time import perf_counter

import astropy.units as u
import numpy as np
from scipy.interpolate import NearestNDInterpolator

from speclib import SpectralGrid, core


def peak_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def model_grid(wave, rows):
    """Populate the in-memory fields used by the public grid broadening method."""
    grid = SpectralGrid.__new__(SpectralGrid)
    grid.wavelength = wave
    grid.unit = u.erg / (u.s * u.cm**2 * u.AA)
    grid.points = np.array([(3000 + 100 * i, 4.5, 0.0) for i in range(rows)])
    grid.fluxes = {}
    values = []
    for i, (temp, gravity, metal) in enumerate(grid.points):
        flux = 1 - 0.2 * np.cos(np.log(wave.value) * (2050 + i)) ** 16
        grid.fluxes[temp] = {gravity: {metal: flux * grid.unit}}
        values.append(flux)
    grid.data = np.stack(values)
    grid.interpolator = NearestNDInterpolator(grid.points, grid.data)
    return grid


def benchmark(density, size, rows):
    if density is not None:
        if hasattr(core, "_VARIABLE_GRID_DENSITIES"):
            core._VARIABLE_GRID_DENSITIES = (density,)
        else:  # Baseline v0.1.0b16.
            core._VARIABLE_SAMPLES_PER_FWHM = density
    wave = np.geomspace(22900, 23500, size) * u.AA
    curve = wave[[0, -1]].value
    power = np.array([2600.0, 2700.0])
    values = 1 - 0.2 * np.cos(np.log(wave.value) * 2050) ** 16
    grid = model_grid(wave, rows) if rows > 1 else None
    start_rss = peak_mib()
    t = perf_counter()
    plan = core._build_variable_resolving_power_plan(wave, curve, power)
    built = perf_counter() - t
    plan_rss = peak_mib()
    t = perf_counter()
    for _ in range(10):
        core._apply_gaussian_convolution_plan(values, plan)
    apply = (perf_counter() - t) / 10
    reuse = None
    if grid is not None:
        t = perf_counter()
        grid._with_gaussian_convolution(plan)
        reuse = perf_counter() - t
    arrays = [a for a in plan.values() if isinstance(a, np.ndarray)]
    for key in ("kernel_matrix", "output_matrix"):
        matrix = plan[key]
        arrays.extend([matrix.data, matrix.indices, matrix.indptr])
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "requested_density": density,
                "samples": size,
                "rows": rows,
                "build_s": built,
                "apply_s": apply,
                "reuse_grid_s": reuse,
                "plan_MiB": sum(a.nbytes for a in arrays) / 1024**2,
                "base_peak_MiB": start_rss,
                "build_peak_MiB": plan_rss,
                "final_peak_MiB": peak_mib(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density", type=int)
    parser.add_argument("--size", type=int, default=16000)
    parser.add_argument("--rows", type=int, choices=(1, 32), default=32)
    args = parser.parse_args()
    benchmark(args.density, args.size, args.rows)
