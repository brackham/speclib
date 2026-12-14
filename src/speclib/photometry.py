"""Band-averaged flux densities, SVO filters and spectral energy distributions."""

import copy
import warnings

import astropy.units as u
import numpy as np

from ._coverage import interval_membership
from ._metallicity import UNSET, MetallicityGridMetadata, resolve_metallicity
from ._svo import FLAM, load_snapshot
from .core import BinnedSpectrum, Spectrum, _select_grid_axis, _retrieve_grid_flux
from .extinction import _curve, _dust_parameters, _integration_knots
from .utils import GRID_POINTS, _UnavailableModel, _normalize_model_grid, _source_identity

__all__ = ["Filter", "SED", "SEDGrid", "apply_filter", "band_extinction", "mag_to_flux"]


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
    filter_id : str
        Exact SVO identifier.
    name : str
        Same as ``filter_id``.
    response : Spectrum
        Native dimensionless response on an Å wavelength axis.
    meta : dict
        SVO metadata with native quantities and snapshot provenance.
    wl_eff : astropy.units.Quantity or None
        SVO effective wavelength used for SED plots.
    wl_ref : astropy.units.Quantity or None
        Survey reference wavelength.
    wl_pivot : astropy.units.Quantity or None
        SVO pivot wavelength.
    bandwidth : astropy.units.Quantity or None
        Effective width from SVO.
    zeropoint_flux : astropy.units.Quantity or None
        Selected Pogson zero point in the native flux density unit.
    zeropoint_flux_err : astropy.units.Quantity or None
        Published uncertainty, if supplied.
    detector_type : str
        SVO detector classification, ``"photon"`` or ``"energy"``.
    response_convention : str
        Integration convention, ``"photon"``, ``"energy"`` or ``"preweighted"``.
    source : str
        Catalog name, ``"SVO FPS"``.
    mag_system : str
        Selected magnitude system.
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
        """Query the SVO catalog for filter identifiers.

        Parameters
        ----------
        facility : str
            Observatory or survey, for example ``"JWST"``.
        instrument : str, optional
            Restrict the search to an instrument such as ``"NIRCam"``.

        Returns
        -------
        astropy.table.Table
            Catalog metadata. Use the case-sensitive ``filterID`` values to
            construct :class:`Filter` objects. Discovery requires service access.
        """
        from astroquery.svo_fps import SvoFps

        return SvoFps.get_filter_list(facility, instrument=instrument)

    def get_zeropoint(self, mag_system):
        """Retrieve a zero point without changing the selected calibration.

        Parameters
        ----------
        mag_system : {"Vega", "AB", "ST"}
            Magnitude system. An alternate system uses a separate snapshot.

        Returns
        -------
        astropy.units.Quantity
            Pogson zero point in the native flux density unit, often Jy.

        Raises
        ------
        ValueError
            Missing calibration, unsupported zero point or mismatched profile
            revisions. Construct a filter in the requested system to inspect
            its metadata, uncertainty and provenance.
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
        Optional source identity. It must agree with recorded metadata.
        An unlabeled spectrum defaults to ``None``.

    Attributes
    ----------
    wavelength : `~astropy.units.Quantity`
        Effective wavelengths in Å, with NaN for missing values.
    bandwidth : `~astropy.units.Quantity`
        Effective widths in Å, with NaN for missing values.
    flux : `~astropy.units.Quantity`
        Band means in filter order, in the units returned by :func:`apply_filter`.
    meta : dict
        Copy of the source spectrum metadata.
    model_grid : str or None
        Source library, if known.
    filter_provenance : list of dict
        Snapshot identities and integration conventions in the supplied filter order.
    """

    def __init__(self, spec, filters, model_grid=None):
        self.meta = copy.deepcopy(spec.meta)
        self.model_grid = _source_identity(
            model_grid, self.meta.get("source_library"), getattr(spec, "model_grid", None)
        )
        if self.model_grid is not None:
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
        """Calculate synthetic photometry for a stellar model.

        Parameters
        ----------
        teff : float
            Effective temperature in kelvin.
        logg : float
            Base-10 logarithm of surface gravity in cm s⁻².
        metallicity : float
            Required native metallicity in dex, unless a native alias is used.
        filters : sequence of Filter
            Required passbands in output order.
        model_grid : str, optional
            Library selector, default ``"phoenix-aces"``.
        feh, mh : float, optional
            Native alternatives to ``metallicity`` as in :meth:`Spectrum.from_grid`.
        **kwargs : dict
            Additional :meth:`Spectrum.from_grid` selections, including
            ``interpolate`` and fixed physical parameters.

        Returns
        -------
        SED
            Band-averaged surface flux densities and snapshot metadata.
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
    """Precompute PHOENIX-ACES photometry for repeated interpolation.

    Parameters
    ----------
    teff_bds : pair of floats
        Lower and upper effective temperatures in kelvin.
    logg_bds : pair of floats
        Lower and upper log g in cgs.
    metallicity_bds : pair of floats
        Lower and upper [Fe/H] values in dex.
    filters : iterable of Filter
        Required passbands, in output order.
    model_grid : str, optional
        Only ``"phoenix-aces"`` is supported. Other products raise
        ``NotImplementedError``.

    Attributes
    ----------
    wavelength : astropy.units.Quantity
        Filter effective wavelengths in Å, with NaN for missing values.
    bandwidth : astropy.units.Quantity
        Effective widths in Å, with NaN for missing values.
    filter_provenance : list of dict
        Snapshot identities and integration conventions in filter order.
    grid_metallicities : numpy.ndarray
        Available PHOENIX-ACES [Fe/H] coordinates in dex.
    teff_bds : tuple
        Aligned temperature limits in kelvin.
    logg_bds : tuple
        Aligned log g limits in cgs.
    metallicity_bds : tuple
        Aligned [Fe/H] limits in dex.
    teffs : numpy.ndarray
        Selected effective temperatures in kelvin.
    loggs : numpy.ndarray
        Selected log g values.
    metallicities : numpy.ndarray
        Selected metallicities in dex.
    metallicity_type : str
        ``"feh"`` for [Fe/H].
    points : numpy.ndarray
        Loaded (temperature, log g, metallicity) triples, shape (n_models, 3).
    fluxes : dict
        Flux density quantities indexed by ``[teff][logg][metallicity]``.
    meta : dict
        Source library, metallicity axis and any fixed physical selections.
    model_grid : str
        ``"phoenix-aces"``.

    Notes
    -----
    Bounds follow the :doc:`grid alignment rules </user_guide/interpolation>`.
    Each model must cover the passbands. See :func:`apply_filter`.
    """

    def __init__(
        self,
        teff_bds,
        logg_bds,
        metallicity_bds=UNSET,
        filters=None,
        model_grid="phoenix-aces",
    ):
        self.model_grid = _normalize_model_grid(model_grid)
        metallicity_bds = resolve_metallicity(
            metallicity_bds, self.model_grid, parameter="metallicity_bds"
        )
        if filters is None:
            raise TypeError("filters is required")

        if self.model_grid != "phoenix-aces":
            raise NotImplementedError(
                f'"{self.model_grid}" model grid not found. '
                + "Only PHOENIX-ACES (phoenix-aces) is currently supported."
            )

        axes = GRID_POINTS[self.model_grid]
        self.grid_metallicities = axes["grid_metallicities"].copy()
        self.teff_bds, self.teffs = _select_grid_axis(teff_bds, axes["grid_teffs"], "teff_bds")
        self.logg_bds, self.loggs = _select_grid_axis(logg_bds, axes["grid_loggs"], "logg_bds")
        self.metallicity_bds, self.metallicities = _select_grid_axis(
            metallicity_bds, self.grid_metallicities, "metallicity_bds"
        )
        self._set_metallicity_metadata()

        filters = tuple(filters)
        # Load the fluxes
        fluxes = {}
        sed = None
        for teff in self.teffs:
            fluxes[teff] = {}
            for logg in self.loggs:
                fluxes[teff][logg] = {}
                for metallicity in self.metallicities:
                    try:
                        # Load native models only; nearest selection belongs to retrieval.
                        sed = SED.from_grid(teff, logg, metallicity, filters, interpolate=True)
                    except _UnavailableModel:
                        continue

                    fluxes[teff][logg][metallicity] = sed.flux
        if sed is None:
            raise ValueError("No native PHOENIX-ACES models within the requested bounds")
        self.points = np.array([(t, g, m) for t, gravities in fluxes.items()
                                for g, metals in gravities.items() for m in metals]).reshape(-1, 3)
        self.fluxes = fluxes

        # Save the wavelength array
        self.filter_provenance = sed.filter_provenance
        self.wavelength = sed.wavelength

        # Save the bandwidth array
        self.bandwidth = sed.bandwidth

    def get_flux(self, teff, logg, metallicity=UNSET, interpolate=False, *, feh=UNSET):
        """Retrieve independent band flux densities.

        Parameters
        ----------
        teff : float
            Effective temperature in kelvin.
        logg : float
            Base-10 logarithm of surface gravity in cm s⁻².
        metallicity : float
            Native PHOENIX-ACES [Fe/H] in dex.
        interpolate : bool, optional
            Interpolate between available corners when ``True``. The default
            ``False`` selects the nearest loaded model. The grid's first
            substitution emits a ``UserWarning`` naming the requested and
            returned parameters.
        feh : float, optional
            Alternative to ``metallicity``.

        Returns
        -------
        astropy.units.Quantity
            One mean flux density per filter in erg s⁻¹ cm⁻² Å⁻¹, in input order.

        Raises
        ------
        ValueError
            Query outside the grid bounds or missing interpolation corner.
        """
        value = resolve_metallicity(metallicity, self.model_grid, feh=feh)
        return _retrieve_grid_flux(self, (teff, logg, value), interpolate)[1]

    def get_SED(self, teff, logg, metallicity=UNSET, *, feh=UNSET):
        """Deprecated quantity-returning alias for :meth:`get_flux` through 0.1.x."""
        warnings.warn("Use SEDGrid.get_flux(); get_SED() is deprecated through 0.1.x.",
                      DeprecationWarning, stacklevel=2)
        return self.get_flux(teff, logg, metallicity, feh=feh)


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
        and response are preserved. Spectrum uncertainties are not propagated.

    Raises
    ------
    ValueError
        Missing weighted coverage, including masked samples or detector
        gaps in the passband.
    TypeError
        A binned spectrum was supplied.

    Notes
    -----
    The weight is wavelength times throughput for photon-counting
    responses and the tabulated response for energy or preweighted
    curves. See :doc:`/user_guide/photometry` for calibration examples.
    """
    return _integrate_filter(spec, filt)


def band_extinction(spec, filt, *, av=None, ebv=None, rv=3.1, law="G23"):
    r"""Calculate the extinction in a filter for an intrinsic stellar spectrum.

    Parameters
    ----------
    spec : Spectrum
        Sampled intrinsic flux density covering the full response, including
        the wings. Its overall normalization cancels.
    filt : Filter
        Filter with the response convention used by :func:`apply_filter`.
    av, ebv : float or magnitude Quantity, optional
        Supply one of :math:`A_V` or :math:`E(B-V)` in magnitudes.
    rv : float or dimensionless Quantity, optional
        Total-to-selective extinction ratio. Defaults to 3.1.
    law : {"G23", "F99", "CCM89", "O94"}, optional
        Extinction law. See :func:`~speclib.extinction_curve` for limits.

    Returns
    -------
    astropy.units.Quantity
        :math:`-2.5\log_{10}(F_\mathrm{reddened}/F_\mathrm{intrinsic})` in
        magnitudes, using detector-weighted fluxes integrated over the band.

    Raises
    ------
    ValueError
        For incomplete coverage or nonpositive or nonfinite band fluxes.

    Notes
    -----
    As in :func:`apply_filter`, the intrinsic flux per wavelength and the
    response are linear between their respective samples. The transmission
    is evaluated by three-point Gauss-Legendre quadrature on intervals
    no wider than 0.001 in log wavelength (natural log). This resolves
    broad dust features even for a sparsely sampled continuum. Supply a
    spectrum that resolves the stellar features relevant to the band.
    Zero extinction still requires a valid, positive intrinsic band flux.
    """
    model, av, _ = _dust_parameters(av, ebv, rv, law)
    return _integrate_filter(spec, filt, model=model, av=av)


def _integrate_filter(spec, filt, *, model=None, av=None):
    """Share the flux conversion, interpolation intervals and coverage checks."""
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
    knots = band
    if model is not None and av:
        knots = np.concatenate((band, _integration_knots(model, band, trans)))
    mesh = np.union1d(knots, wave[(wave > band[0]) & (wave < band[-1])])
    left, right = mesh[:-1], mesh[1:]
    mid = left + 0.5 * (right - left)
    t = np.interp(mesh, band, trans)
    tmid = 0.5 * (t[:-1] + t[1:])
    photon = filt.response_convention == "photon"
    if photon:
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
    if model is not None:
        use = covered & (weights > 0)
        return _integrate_extinction(
            left[use], right[use], values[:-1][use], values[1:][use],
            band, trans, photon, model, av,
        )
    f0, f1 = values[:-1][covered], values[1:][covered]
    total = widths[covered] * (t[:-1][covered] * f0 + 2 * tmid[covered] * (f0 + f1)
                               + t[1:][covered] * f1)
    return total.sum() / norm * unit


def _integrate_extinction(left, right, f0, f1, band, trans, photon, model, av):
    """Integrate the linear source with and without dust at the same nodes."""
    # Three-point Gauss-Legendre integrates the intrinsic cubic exactly and
    # samples transmission inside each interval, away from piecewise joins.
    x, weights = np.polynomial.legendre.leggauss(3)
    fraction = (x[:, None] + 1) / 2
    width = right - left
    nodes = left + fraction * width
    response = np.interp(nodes, band, trans)
    if photon:
        response *= nodes
    scale = max(np.abs(f0).max(), np.abs(f1).max())
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Band flux must be positive and finite")
    flux = (1 - fraction) * (f0 / scale) + fraction * (f1 / scale)
    weighted = weights[:, None] * width * response * flux
    intrinsic = weighted.sum()
    if not np.isfinite(intrinsic) or intrinsic <= 0:
        raise ValueError("Intrinsic band flux must be positive and finite")
    if av == 0:
        return 0. * u.mag
    transmission = np.power(10., -0.4 * av * _curve(model, nodes * u.AA))
    ratio = np.sum(weighted * transmission) / intrinsic
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Reddened to intrinsic band flux ratio must be positive and finite")
    return -2.5 * np.log10(ratio) * u.mag


def mag_to_flux(mag, filt, mag_err=0):
    """Return mean flux density and standard deviation in native zero-point units.

    Parameters
    ----------
    mag : float
        Pogson magnitude in the filter's selected system.
    filt : Filter
        Filter with the selected Vega, AB or ST Pogson calibration.
    mag_err : float, optional
        Gaussian standard deviation in magnitudes (default 0).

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
