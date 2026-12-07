"""Band-averaged flux densities, SVO filters and spectral energy distributions."""

import copy

import astropy.units as u
import numpy as np

from ._coverage import interval_membership
from ._metallicity import UNSET, MetallicityGridMetadata, resolve_metallicity
from ._svo import FLAM, load_snapshot
from .core import BinnedSpectrum, Spectrum
from .utils import _normalize_model_grid, interpolate

__all__ = ["Filter", "SED", "SEDGrid", "apply_filter", "mag_to_flux"]


class Filter:
    """A native SVO Filter Profile Service response and its selected calibration.

    Parameters
    ----------
    filter_id : str
        Exact case-sensitive SVO identifier, e.g. ``"2MASS/2MASS.J"``.
    mag_system : {"Vega", "AB", "ST"}, optional
        Photometric calibration to retrieve. Defaults to Vega.
    refresh : bool, optional
        Download a fresh snapshot, bypassing both caches.

    Attributes
    ----------
    name, filter_id : str
        Exact SVO identifier.
    response : Spectrum
        Native transmission samples in Angstrom and dimensionless units.
    meta : dict
        Complete SVO metadata with native quantities, plus snapshot provenance.
    wl_eff, wl_ref, wl_pivot, bandwidth : Quantity or None
        SVO effective, reference and pivot wavelengths and effective width.
    zeropoint_flux, zeropoint_flux_err : Quantity or None
        Selected Pogson zero point and reported uncertainty in source units.
    detector_type, response_convention : str
        SVO detector type (photon or energy) and integration convention
        (photon, energy or preweighted).
    source, mag_system : str
        Catalog name and selected magnitude system.
    snapshot_path : pathlib.Path
        Portable snapshot in the configured library root.
    """

    source = "SVO FPS"

    def __init__(self, filter_id, mag_system="Vega", *, refresh=False):
        self.snapshot_path, data = load_snapshot(filter_id, mag_system, refresh)
        wave, trans, self.meta, provenance, self.detector_type = data
        self.meta["provenance"] = provenance
        self.name = self.filter_id = filter_id
        self.mag_system = mag_system
        self.response_convention = provenance["response_convention"]
        self.response = Spectrum(spectral_axis=wave, flux=trans)
        self.wl_eff = self.meta.get("WavelengthEff")
        self.wl_ref = self.meta.get("WavelengthRef")
        self.wl_pivot = self.meta.get("WavelengthPivot")
        self.bandwidth = self.meta.get("WidthEff")
        pogson = self.meta.get("ZeroPointType") == "Pogson"
        self.zeropoint_flux = self.meta.get("ZeroPoint") if pogson else None
        self.zeropoint_flux_err = self.meta.get("ZeroPointError") if pogson else None

    @staticmethod
    def list_available(facility, instrument=None):
        """Query SVO by facility and optional instrument. Return its Astropy
        table, including the selectable ``filterID`` column and catalog metadata.
        """
        from astroquery.svo_fps import SvoFps

        return SvoFps.get_filter_list(facility, instrument=instrument)

    def get_zeropoint(self, mag_system):
        """Return a Pogson zero point in its native flux-density unit.

        An alternate system uses its own snapshot and leaves this filter
        unchanged. Construct a Filter in that system to inspect its metadata,
        uncertainty and provenance. Raises ValueError for missing calibrations.
        """
        cal = self if mag_system == self.mag_system else Filter(self.filter_id, mag_system)
        if (cal.meta["provenance"]["curve_sha256"] != self.meta["provenance"]["curve_sha256"]
                or cal.response_convention != self.response_convention
                or cal.wl_ref != self.wl_ref or cal.wl_pivot != self.wl_pivot):
            raise ValueError("Calibration belongs to a different profile revision. Refresh both snapshots.")
        if cal.zeropoint_flux is None:
            raise ValueError(f"No supported Pogson zero point for {self.filter_id}/{mag_system}")
        return cal.zeropoint_flux


class SED(object):
    """
    A spectral energy distribution derived from a spectrum and a set of filters.

    Parameters
    ----------
    spec : `~speclib.Spectrum`
        Flux-density spectrum covering the filter bands.
    filters : sequence of `~speclib.Filter`
        Filters to apply, in output order.
    model_grid : str, optional
        Fallback library label for the supplied spectrum when it has no
        ``model_grid`` attribute.

    Attributes
    ----------
    wavelength : `~astropy.units.Quantity`
        Effective wavelengths of the filters.
    bandwidth : `~astropy.units.Quantity`
        Bandwidths of the filters.
    flux : `~astropy.units.Quantity`
        Band-averaged flux densities.
    filter_provenance : list of dict
        Snapshot identities and integration conventions in the supplied filter order.
    """

    def __init__(self, spec, filters, model_grid="phoenix-aces"):
        self.meta = copy.deepcopy(spec.meta)
        fallback = _normalize_model_grid(model_grid)
        label = getattr(spec, "model_grid", fallback)
        self.model_grid = _normalize_model_grid(label)
        if "source_library" in self.meta and self.meta["source_library"] == label:
            self.meta["source_library"] = self.model_grid
        self.filter_provenance = []
        wavelength = []
        bandwidth = []
        flux = []
        for filt in filters:
            self.filter_provenance.append(copy.deepcopy(filt.meta["provenance"]))
            wavelength.append(filt.wl_eff if filt.wl_eff is not None else np.nan * u.AA)
            bandwidth.append(filt.bandwidth if filt.bandwidth is not None else np.nan * u.AA)
            flux.append(apply_filter(spec, filt))

        if not flux:
            raise ValueError("Provide at least one filter")
        self.wavelength = u.Quantity(wavelength, u.AA)
        self.bandwidth = u.Quantity(bandwidth, u.AA)
        self.flux = u.Quantity(flux)

    @classmethod
    def from_grid(
        self, teff, logg, metallicity=UNSET, filters=None, model_grid="phoenix-aces",
        *, feh=UNSET, mh=UNSET, **kwargs
    ):
        """
        Create an SED from a stellar model grid.

        Parameters
        ----------
        teff : float
            Effective temperature [K]
        logg : float
            Surface gravity [cgs]
        metallicity : float
            Native metallicity coordinate of the selected model library.
            Speclib does not convert between [Fe/H] and [M/H].
        feh, mh : float, optional
            Native aliases as in ``Spectrum.from_grid``; supply only one form.
        filters : list
            List of `~speclib.Filter` objects
        model_grid : str
            Name of model grid (default 'phoenix-aces')

        Returns
        -------
        `~speclib.SED`
        """
        model_grid = _normalize_model_grid(model_grid)
        metallicity = resolve_metallicity(metallicity, model_grid, feh=feh, mh=mh)
        if filters is None:
            raise TypeError("filters is required")
        spec = Spectrum.from_grid(
            teff, logg, metallicity, model_grid=model_grid, **kwargs
        )
        sed = SED(spec, filters, model_grid)

        return sed


class SEDGrid(MetallicityGridMetadata):
    """
    A grid of SEDs for quick interpolation.

    Attributes
    ----------
    teff_bds : iterable
        The lower and upper bounds of the model temperatures to load.

    logg_bds : iterable
        The lower and upper bounds of the model logg values to load.

    metallicity_bds : iterable
        The lower and upper bounds of the native metallicity coordinate to load.

    wavelength : `~astropy.units.Quantity`
        Effective wavelengths of the SED grid.

    bandwidth : `~astropy.units.Quantity`
        Bandwidths of the interpolated SED grid.

    filter_provenance : list of dict
        Snapshot identities and integration conventions in the supplied filter order.

    fluxes : dict
        The fluxes of the model grid. Sorted by fluxes[teff][logg][metallicity].

    model_grid : str
        Name of the model grid. Only `phoenix-aces` is currently supported.

    """

    def __init__(
        self,
        teff_bds,
        logg_bds,
        metallicity_bds=UNSET,
        filters=None,
        model_grid="phoenix-aces",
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

        filters : iterable
            An iterable of `~speclib.Filter` objects.

        model_grid : str, optional
            Name of the model grid. Only `phoenix-aces` is currently supported.
        """
        self.model_grid = _normalize_model_grid(model_grid)
        metallicity_bds = resolve_metallicity(
            metallicity_bds, self.model_grid, parameter="metallicity_bds"
        )
        if filters is None:
            raise TypeError("filters is required")

        if self.model_grid == "phoenix-aces":
            # Grid of effective temperatures
            grid_teffs = np.append(
                np.arange(2300, 7100, 100), np.arange(7200, 12200, 200)
            )

            # Grid of surface gravities
            grid_loggs = np.arange(0.0, 6.5, 0.5)

            # Grid of metallicities
            grid_metallicities = np.array([-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0, +0.5, +1.0])
        else:
            raise NotImplementedError(
                f'"{self.model_grid}" model grid not found. '
                + "Only PHOENIX-ACES (phoenix-aces) is currently supported."
            )

        # Then ensure that the bounds given are valid.
        teff_bds = np.array(teff_bds)
        teff_bds = (
            grid_teffs[grid_teffs <= teff_bds.min()].max(),
            grid_teffs[grid_teffs >= teff_bds.max()].min(),
        )
        self.teff_bds = teff_bds

        logg_bds = np.array(logg_bds)
        logg_bds = (
            grid_loggs[grid_loggs <= logg_bds.min()].max(),
            grid_loggs[grid_loggs >= logg_bds.max()].min(),
        )
        self.logg_bds = logg_bds

        metallicity_bds = np.array(metallicity_bds)
        metallicity_bds = (
            grid_metallicities[grid_metallicities <= metallicity_bds.min()].max(),
            grid_metallicities[grid_metallicities >= metallicity_bds.max()].min(),
        )
        self.metallicity_bds = metallicity_bds

        # Define the values covered in the grid
        subset = np.logical_and(
            grid_teffs >= self.teff_bds[0], grid_teffs <= self.teff_bds[1]
        )
        self.teffs = grid_teffs[subset]

        subset = np.logical_and(
            grid_loggs >= self.logg_bds[0], grid_loggs <= self.logg_bds[1]
        )
        self.loggs = grid_loggs[subset]

        subset = np.logical_and(
            grid_metallicities >= self.metallicity_bds[0], grid_metallicities <= self.metallicity_bds[1]
        )
        self.metallicities = grid_metallicities[subset]
        self.grid_metallicities = grid_metallicities
        self._set_metallicity_metadata()

        filters = tuple(filters)
        # Load the fluxes
        fluxes = {}
        for teff in self.teffs:
            fluxes[teff] = {}
            for logg in self.loggs:
                fluxes[teff][logg] = {}
                for metallicity in self.metallicities:
                    sed = SED.from_grid(teff, logg, metallicity, filters)

                    fluxes[teff][logg][metallicity] = sed.flux
        self.fluxes = fluxes

        # Save the wavelength array
        self.filter_provenance = sed.filter_provenance
        self.wavelength = sed.wavelength

        # Save the bandwidth array
        self.bandwidth = sed.bandwidth

    def get_SED(self, teff, logg, metallicity=UNSET, *, feh=UNSET):
        """
        Parameters
        ----------
        teff : float
            Effective temperature of the model in Kelvin.

        logg : float
            Surface gravity of the model in cgs units.

        metallicity : float
            Native metallicity coordinate of the selected model library.

        feh : float, optional
            Native PHOENIX-ACES alias of ``metallicity``; supply only one form.

        Returns
        -------
        flux : `~astropy.units.Quantity`
            The interpolated flux array.
        """

        metallicity = resolve_metallicity(metallicity, self.model_grid, feh=feh)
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

        # Identify nearest values in grid
        flanking_teffs = (
            self.teffs[self.teffs <= teff].max(),
            self.teffs[self.teffs >= teff].min(),
        )
        flanking_loggs = (
            self.loggs[self.loggs <= logg].max(),
            self.loggs[self.loggs >= logg].min(),
        )
        flanking_metallicities = (
            self.metallicities[self.metallicities <= metallicity].max(),
            self.metallicities[self.metallicities >= metallicity].min(),
        )

        # Define the points for interpolation
        params000 = (flanking_teffs[0], flanking_loggs[0], flanking_metallicities[0])
        params100 = (flanking_teffs[1], flanking_loggs[0], flanking_metallicities[0])
        params010 = (flanking_teffs[0], flanking_loggs[1], flanking_metallicities[0])
        params110 = (flanking_teffs[1], flanking_loggs[1], flanking_metallicities[0])
        params001 = (flanking_teffs[0], flanking_loggs[0], flanking_metallicities[1])
        params101 = (flanking_teffs[1], flanking_loggs[0], flanking_metallicities[1])
        params011 = (flanking_teffs[0], flanking_loggs[1], flanking_metallicities[1])
        params111 = (flanking_teffs[1], flanking_loggs[1], flanking_metallicities[1])

        # Interpolate trilinearly
        # https://en.wikipedia.org/wiki/Trilinear_interpolation
        if not params000 == params100:
            c000 = self.fluxes[params000[0]][params000[1]][params000[2]]
            c100 = self.fluxes[params100[0]][params100[1]][params100[2]]
            c00 = interpolate([c000, c100], flanking_teffs, teff)
        else:
            c00 = self.fluxes[params000[0]][params000[1]][params000[2]]

        if not params010 == params110:
            c010 = self.fluxes[params010[0]][params010[1]][params010[2]]
            c110 = self.fluxes[params110[0]][params110[1]][params110[2]]
            c10 = interpolate([c010, c110], flanking_teffs, teff)
        else:
            c10 = self.fluxes[params010[0]][params010[1]][params010[2]]

        if not params001 == params101:
            c001 = self.fluxes[params001[0]][params001[1]][params001[2]]
            c101 = self.fluxes[params101[0]][params101[1]][params101[2]]
            c01 = interpolate([c001, c101], flanking_teffs, teff)
        else:
            c01 = self.fluxes[params001[0]][params001[1]][params001[2]]

        if not params011 == params111:
            c011 = self.fluxes[params011[0]][params011[1]][params011[2]]
            c111 = self.fluxes[params111[0]][params111[1]][params111[2]]
            c11 = interpolate([c011, c111], flanking_teffs, teff)
        else:
            c11 = self.fluxes[params011[0]][params011[1]][params011[2]]

        if not params000 == params010:
            c0 = interpolate([c00, c10], flanking_loggs, logg)
            c1 = interpolate([c01, c11], flanking_loggs, logg)
        else:
            c0 = c00
            c1 = c01

        if not params000 == params001:
            flux = interpolate([c0, c1], flanking_metallicities, metallicity)
        else:
            flux = c0

        return flux


def apply_filter(spec, filt):
    """Return the detector-weighted mean spectral flux density per wavelength.

    Parameters
    ----------
    spec : Spectrum
        One-dimensional energy flux density per wavelength or frequency.
        Samples must cover the nonzero response, including its wings.
    filt : Filter
        Filter with a validated native response and integration convention.

    Returns
    -------
    astropy.units.Quantity
        Mean flux density in the input per-wavelength unit, or in
        erg / (s cm2 Angstrom) for a per-frequency input. Input samples
        and response are preserved.
    """
    if isinstance(spec, BinnedSpectrum):
        raise TypeError("Use the sampled spectrum before binning for synthetic photometry")
    wave = spec.wavelength.to_value(u.AA)
    if spec.flux.ndim != 1 or wave.size < 2:
        raise ValueError("Photometry requires one spectrum with at least two samples")
    if np.any(~np.isfinite(wave)) or np.any(wave <= 0):
        raise ValueError("Spectrum wavelengths must be positive and finite")
    step = -1 if wave[-1] < wave[0] else 1
    wave = wave[::step]
    if np.any(np.diff(wave) <= 0):
        raise ValueError("Spectrum wavelengths must be strictly monotonic")

    band = filt.response.wavelength.to_value(u.AA)
    trans = filt.response.flux.to_value(u.one)
    # Normalize the arbitrary throughput scale before forming products.
    trans = trans / trans.max()
    # Only the two samples flanking the passband can contribute from outside.
    start = max(0, wave.searchsorted(band[0]) - 1)
    stop = min(len(wave), wave.searchsorted(band[-1], side="right") + 1)
    selection = slice(start, stop)
    wave = wave[selection]
    if len(wave) < 2:
        raise ValueError(f"Spectrum does not cover {filt.filter_id}")
    flux = spec.flux[::step][selection]
    if flux.unit.is_equivalent(FLAM):
        unit = flux.unit
    elif flux.unit.is_equivalent(u.Jy):
        unit = FLAM
        flux = flux.to(unit, equivalencies=u.spectral_density(wave * u.AA))
    else:
        raise u.UnitConversionError("Expected an energy flux density per wavelength or frequency")
    valid = np.isfinite(flux.value)
    if spec.mask is not None:
        valid &= ~np.asarray(spec.mask)[::step][selection]

    # The union of knots partitions both linear interpolants into intervals.
    # Simpson integration there is exact through cubic order (F * T * lambda).
    mesh = np.union1d(band, wave[(wave > band[0]) & (wave < band[-1])])
    left, right = mesh[:-1], mesh[1:]
    mid = left + 0.5 * (right - left)
    t = np.interp(mesh, band, trans)
    tmid = 0.5 * (t[:-1] + t[1:])
    if filt.response_convention == "photon":
        tmid *= mid
        t *= mesh
    widths = (right - left) / 6
    weights = widths * (t[:-1] + 4 * tmid + t[1:])
    norm = weights.sum()
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Invalid integrated response weight for {filt.filter_id}")
    # Each contributing interval must be bracketed by two valid source
    # samples in the same continuous detector segment.
    index = np.clip(wave.searchsorted(left, side="right") - 1, 0, len(wave) - 2)
    covered = (left >= wave[0]) & (right <= wave[-1]) & valid[index] & valid[index + 1]
    intervals = spec.valid_intervals
    if intervals is not None:
        owners = interval_membership(intervals, wave * u.AA)
        covered &= (owners[index] >= 0) & (owners[index] == owners[index + 1])
    missing = weights[~covered].sum() / norm
    if missing > 64 * np.finfo(float).eps:
        raise ValueError(f"Spectrum does not cover {filt.filter_id}: missing {missing:.3g} of integrated weight")

    values = np.interp(mesh, wave, flux.value)
    f0, f1 = values[:-1][covered], values[1:][covered]
    total = widths[covered] * (t[:-1][covered] * f0 + 2 * tmid[covered] * (f0 + f1)
                               + t[1:][covered] * f1)
    return total.sum() / norm * unit


def mag_to_flux(mag, filt, mag_err=0):
    """Return mean flux density and standard deviation in native zero-point units.

    Parameters
    ----------
    mag, mag_err : float
        Pogson magnitude and its Gaussian standard deviation (magnitudes).
    filt : Filter
        Filter with the selected Vega, AB or ST Pogson calibration.

    Returns
    -------
    mean, std : astropy.units.Quantity
        Exact moments for independent magnitude and zero-point errors. With
        no published zero-point uncertainty the moments condition on that
        calibration. Inspect ``filt.zeropoint_flux_err`` to distinguish this case.
    """
    zp = filt.get_zeropoint(filt.mag_system)
    if not np.isfinite(mag) or not np.isfinite(mag_err) or mag_err < 0:
        raise ValueError("Require finite magnitude and finite nonnegative mag_err")
    sigma2 = (0.4 * np.log(10) * mag_err) ** 2
    mean = zp * 10 ** (-0.4 * mag) * np.exp(0.5 * sigma2)
    zp_err = filt.zeropoint_flux_err
    relative_variance = 0 if zp_err is None else (zp_err / zp).to_value(u.one) ** 2
    return mean, mean * np.sqrt(np.expm1(sigma2) + relative_variance * np.exp(sigma2))
