import json
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
from astropy.table import Table
from astroquery.svo_fps import SvoFps
import numpy as np
import pytest
from synphot import Observation, SourceSpectrum, SpectralElement
from synphot.models import Empirical1D

from speclib import Filter, SED, Spectrum, apply_filter, mag_to_flux, utils

FLAM = u.erg / (u.s * u.cm**2 * u.AA)
ID = "Fixture/Camera.X"


def spectrum(wave, values, unit=FLAM, **kwargs):
    return Spectrum(spectral_axis=wave * u.AA, flux=np.asarray(values) * unit, **kwargs)


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "get_library_root", lambda: tmp_path)
    metadata = {"filterID": ID, "DetectorType": "1", "WavelengthEff": 2 * u.AA,
                "WidthEff": 17 * u.nm, "ZeroPoint": 10 * u.Jy,
                "ZeroPointUnit": "Jy", "ZeroPointType": "Pogson"}
    table = Table({"Wavelength": [1., 2., 4.] * u.AA, "Transmission": [50., 50., 50.] * u.percent})
    calls = []

    def get_metadata(filter_id, *, cache, phot_cal_id=None):
        assert cache is False
        calls.append(filter_id)
        cal_id = phot_cal_id or f"{filter_id}/Vega"
        return {"PhotCalID": cal_id, "MagSys": cal_id.split("/")[-1], **metadata}

    def get_transmission(filter_id, *, cache, phot_cal_id=None):
        assert cache is False
        return table

    monkeypatch.setattr(SvoFps, "get_filter_metadata", get_metadata)
    monkeypatch.setattr(SvoFps, "get_transmission_data", get_transmission)
    return metadata, table, calls


@pytest.mark.parametrize(("detector", "expected"), [("0", 2.5), ("1", 2.8)])
def test_linear_flux_on_shifted_axes_and_filter_reuse(service, detector, expected):
    meta, table, _ = service
    meta["DetectorType"] = detector
    f = Filter(ID)
    wave = np.array([0.5, 2.5, 5.])  # Same length as filter, different coordinates.
    for axis in (wave, np.linspace(.9, 4.2, 21)[::-1]):
        source = spectrum(axis, axis)
        assert apply_filter(source, f).to_value(FLAM) == pytest.approx(expected)
        np.testing.assert_array_equal(source.flux.value, axis)
        assert apply_filter(spectrum(axis, np.ones_like(axis)), f).value == pytest.approx(1.)
    np.testing.assert_array_equal(f.response.wavelength.value, [1, 2, 4])
    np.testing.assert_array_equal(f.response.flux.value, [.5] * 3)
    table["Transmission"] *= 5
    scaled = Filter(ID, refresh=True)
    assert apply_filter(spectrum(wave, wave), scaled).value == pytest.approx(expected)


def test_narrow_irregular_band_and_feature(service):
    _, table, _ = service
    table["Wavelength"] = [101., 101.03, 101.23] * u.AA
    table["Transmission"] = [0., 1., 0.]
    wave = np.array([99., 101.05, 101.1, 101.2, 105.])
    source = spectrum(wave, [1., 1., 8., 1., 1.])
    filt = Filter(ID)
    from scipy.integrate import quad

    def weight(x):
        return x * np.interp(x, table["Wavelength"], table["Transmission"])

    def integrate(func):
        return quad(func, 101., 101.23, points=[101.03, *wave[1:-1]], epsabs=1e-12)[0]

    expected = integrate(lambda x: weight(x) * np.interp(x, wave, source.flux.value)) / integrate(weight)
    assert apply_filter(source, filt).value == pytest.approx(expected, rel=2e-13)


@pytest.mark.parametrize("case", ["partial", "disjoint", "mask", "nan", "gap", "units"])
def test_invalid_source_coverage_and_units(service, case):
    wave = np.array([1., 2., 3., 4.])
    values = np.ones(4)
    kwargs = {}
    unit = FLAM
    if case == "partial":
        wave += .01
    elif case == "disjoint":
        wave += 8
    elif case == "mask":
        kwargs["mask"] = [False, True, False, False]
    elif case == "nan":
        values[1] = np.nan
    elif case == "gap":
        kwargs["meta"] = {"valid_intervals": [[1., 2.], [3., 4.]] * u.AA}
    else:
        unit = u.K
    with pytest.raises((ValueError, u.UnitConversionError), match="cover|flux density"):
        apply_filter(spectrum(wave, values, unit, **kwargs), Filter(ID))


def test_atomic_cache_and_exact_identity(service, monkeypatch):
    meta, table, calls = service
    f = Filter(ID)
    original = f.snapshot_path.read_bytes()
    f.response.flux.value[:] = 0
    again = Filter(ID)
    assert np.all(again.response.flux.value == .5) and calls == [ID]
    with pytest.raises(ValueError, match="exact SVO"):
        Filter("../Fixture/X")
    with pytest.raises(ValueError, match="different filterID"):
        Filter(ID.lower())
    table["Transmission"][1] = -1
    with pytest.raises(ValueError, match="transmission"):
        Filter(ID, refresh=True)
    assert f.snapshot_path.read_bytes() == original

    def interrupted(*args, **kwargs):
        raise ConnectionError("interrupted")
    monkeypatch.setattr(SvoFps, "get_transmission_data", interrupted)
    with pytest.raises(ConnectionError):
        Filter(ID, refresh=True)
    assert Filter(ID).snapshot_path.read_bytes() == original
    record = json.loads(original)
    record["payload"]["wavelength"][0] += .05
    f.snapshot_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        Filter(ID)


def test_racing_cache_misses(service):
    with ThreadPoolExecutor(max_workers=4) as pool:
        filters = list(pool.map(Filter, [ID] * 8))
    assert all(f.meta["provenance"] == filters[0].meta["provenance"] for f in filters)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("DetectorType", "?", "DetectorType"),
    ("PhotCalID", "Fixture/Camera.X/AB", "PhotCalID"),
    ("ZeroPoint", -1 * u.Jy, "ZeroPoint"),
    ("ZeroPointUnit", "mJy", "ZeroPointUnit"),
])
def test_invalid_metadata(service, field, value, error):
    service[0][field] = value
    with pytest.raises(ValueError, match=error):
        Filter(ID)


def test_coordinates_and_stale_alternate(service):
    _, table, _ = service
    filt = Filter(ID)
    table["Wavelength"][1] = 1.
    with pytest.raises(ValueError, match="increasing"):
        Filter(ID, refresh=True)
    table["Wavelength"][1] = 2.1
    with pytest.raises(ValueError, match="different profile revision"):
        filt.get_zeropoint("AB")


def test_discovery_and_unknown_id(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, "get_library_root", lambda: tmp_path)
    table = Table({"filterID": [ID]})
    monkeypatch.setattr(SvoFps, "get_filter_list", lambda facility, instrument: table)
    assert Filter.list_available("Fixture") is table

    def missing(*args, **kwargs):
        raise IndexError
    monkeypatch.setattr(SvoFps, "get_filter_metadata", missing)
    with pytest.raises(ValueError, match="No SVO profile"):
        Filter(ID)


@pytest.mark.parametrize("unsupported", [False, True])
def test_flux_only_profiles(service, unsupported):
    meta, _, _ = service
    if unsupported:
        meta["ZeroPointType"] = "Asinh"
    else:
        del meta["ZeroPoint"]
    filt = Filter(ID)
    assert filt.zeropoint_flux is None
    assert apply_filter(spectrum(np.array([1., 4.]), [3., 3.]), filt).value == pytest.approx(3.)
    with pytest.raises(ValueError, match="Pogson"):
        mag_to_flux(1., filt)


def test_real_calibrations_and_sed_provenance(svo_cache, monkeypatch):
    monkeypatch.setattr(utils, "get_library_root", lambda: svo_cache)
    j = Filter("2MASS/2MASS.J")
    v = Filter("Generic/Johnson.V")
    # Cohen et al. (2003), Table 2. SVO omits the published calibration error.
    assert j.zeropoint_flux == 1594 * u.Jy
    assert j.zeropoint_flux_err is None
    assert j.get_zeropoint("AB") == 3631 * u.Jy
    st = j.get_zeropoint("ST").to_value(FLAM, u.spectral_density(j.wl_pivot))
    assert st == pytest.approx(3.631e-9, rel=1e-6, abs=0)
    mean, sigma = mag_to_flux(5, j)
    assert mean == j.zeropoint_flux / 100 and sigma == 0 * u.Jy
    assert j.mag_system == "Vega"

    wave = np.linspace(4000, 15000, 20001)
    source = spectrum(wave, np.full_like(wave, st))
    sed = SED(source, [j, v, j])
    np.testing.assert_allclose(sed.flux.to_value(FLAM), st, rtol=2e-14, atol=0)
    assert sed.filter_provenance == [f.meta["provenance"] for f in (j, v, j)]
    # AB flat F_nu reference; compute the band mean directly from c/lambda^2.
    flat_ab = spectrum(wave, np.full_like(wave, 3631.), u.Jy)
    for f in (j, v):
        grid = np.linspace(*f.response.wavelength.value[[0, -1]], 50001)
        w = np.interp(grid, f.response.wavelength.value, f.response.flux.value)
        flambda = (3631 * u.Jy).to_value(FLAM, u.spectral_density(grid * u.AA))
        expected = np.trapezoid(flambda * w, grid) / np.trapezoid(w, grid)
        assert apply_filter(flat_ab, f).value == pytest.approx(expected, rel=2e-8, abs=0)


def test_reference_synphot_photon_response(svo_cache, monkeypatch):
    monkeypatch.setattr(utils, "get_library_root", lambda: svo_cache)
    f = Filter("SLOAN/SDSS.g")
    wave = np.linspace(3600., 5900., 32001)
    source = spectrum(wave, 2 + np.sin(wave / 100))
    bp = SpectralElement(Empirical1D, points=f.response.wavelength, lookup_table=f.response.flux)
    sp = SourceSpectrum(Empirical1D, points=source.wavelength, lookup_table=source.flux)
    expected = Observation(sp, bp).effstim(FLAM, wavelengths=wave * u.AA)
    assert apply_filter(source, f).value == pytest.approx(expected.value, rel=2e-8)


def test_magnitude_moments_with_calibration_uncertainty(service):
    service[0]["ZeroPointError"] = 0.3 * u.Jy
    mean, std = mag_to_flux(2., Filter(ID), mag_err=.2)
    rng = np.random.default_rng(21)
    samples = rng.normal(10., .3, 500000) * 10**(-.4 * rng.normal(2., .2, 500000))
    assert mean.to_value(u.Jy) == pytest.approx(samples.mean(), rel=.001)
    assert std.to_value(u.Jy) == pytest.approx(samples.std(), rel=.003)
