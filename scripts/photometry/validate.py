"""Compare band-averaged fluxes for a 4500 K continuum against synphot."""

import argparse
import json

import astropy.units as u
from astropy.modeling.models import BlackBody
import numpy as np
from synphot import Observation, SourceSpectrum, SpectralElement
from synphot.models import Empirical1D

from speclib import Filter, Spectrum, apply_filter


def compare(filter_id):
    band = Filter(filter_id)
    native = band.response.wavelength.to_value(u.AA)
    x = np.union1d(np.linspace(native[0], native[-1], 20001), native)
    wave = x * u.AA
    flam = u.erg / (u.s * u.cm**2 * u.AA)
    flux = (BlackBody(4500 * u.K)(wave) * u.sr).to(flam, u.spectral_density(wave))
    measured = apply_filter(Spectrum(spectral_axis=wave, flux=flux), band)

    throughput = np.interp(x, native, band.response.flux.to_value(u.one))
    if band.response_convention != "photon":
        # Synphot weights photon throughput by wavelength in its band mean.
        throughput /= x
    source = SourceSpectrum(Empirical1D, points=wave, lookup_table=flux)
    passband = SpectralElement(Empirical1D, points=wave, lookup_table=throughput)
    reference = Observation(source, passband).effstim(flam, wavelengths=wave)
    return {
        "filter_id": filter_id,
        "snapshot_sha256": band.meta["provenance"]["sha256"],
        "response_convention": band.response_convention,
        "relative_flux_difference": (measured / reference).to_value(u.one) - 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filters", nargs="+", help="Exact SVO filter IDs")
    for filter_id in parser.parse_args().filters:
        print(json.dumps(compare(filter_id), allow_nan=False))
