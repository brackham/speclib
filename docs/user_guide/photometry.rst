Synthetic photometry
====================

Measure a band-averaged flux density for a spectrum covering Gaia G and 2MASS J:

.. code-block:: python

   from speclib import Filter, SED, apply_filter, mag_to_flux

   j = Filter("2MASS/2MASS.J")
   g = Filter("GAIA/GAIA3.G")
   j_flux = apply_filter(spectrum, j)
   sed = SED(spectrum, [g, j])
   mean, sigma = mag_to_flux(10.0, j, mag_err=0.03)  # Jy, Vega system

The :doc:`photometry notebook <../tutorials/synthetic_photometry>` includes
a complete spectrum, optical and infrared responses, and an SED plot.

Find and inspect filters
------------------------

.. code-block:: python

   bands = Filter.list_available("JWST", instrument="NIRCam")
   print(bands["filterID", "WavelengthEff", "WidthEff"])
   f = Filter("JWST/NIRCam.F200W", mag_system="AB")
   print(f.response.wavelength, f.response.flux)
   print(f.zeropoint_flux, f.zeropoint_flux_err)
   print(f.meta.get("ProfileReference"), f.meta["provenance"])

Discovery queries Astroquery by facility, with the instrument optional.
Use exact, case-sensitive IDs from the returned table. For wavelength searches
use ``SvoFps.get_filter_index()`` from ``astroquery.svo_fps``.
See the `Astroquery FPS guide <https://astroquery.readthedocs.io/en/latest/svo_fps/svo_fps.html>`_.

Flux densities and wavelengths
------------------------------

:func:`~speclib.apply_filter` returns the mean of :math:`F_\lambda` weighted by
:math:`W(\lambda)`, normalized by :math:`\int W(\lambda)\,d\lambda`. For
photon throughput :math:`T`, :math:`W=\lambda T`. For energy response or a
curve already weighted by wavelength, :math:`W=T`. Overall response scale
cancels. The filter retains its native response. The published effective width
(``bandwidth``) describes the band and does not enter the normalization.

``detector_type`` describes SVO's classification. ``response_convention``
describes the tabulation used in the integral. For example, 2MASS J/H/Ks
tabulate the IPAC relative spectral response with wavelength weighting
already included. SpecLib verifies the identity of these curves before using
them directly. See the `2MASS calibration supplement
<https://www.ipac.caltech.edu/2mass/releases/allsky/doc/sec6_4a.html>`_ and
`synphot photometric definitions <https://synphot.readthedocs.io/en/stable/synphot/formulae.html>`_.

Supply one sampled spectrum in energy flux density per wavelength or frequency.
Per-wavelength inputs retain their unit. Per-frequency samples are converted
at their own wavelengths to :math:`\mathrm{erg\,s^{-1}\,cm^{-2}\,Å^{-1}}`.
SpecLib linearly interpolates those densities and the transmission between
their respective samples, and integrates their product on the union of the
two grids. Resampled spectra supply values at bin centers. Use the original
sampled spectrum for unresolved features or wide bins. Explicit
:class:`~speclib.BinnedSpectrum` inputs are unsupported.

The source must cover all intervals with positive response weight, including
wings outside SVO's nominal limits. Masked or nonfinite flux samples and
explicit detector gaps invalidate the adjacent interpolation intervals.
SpecLib tolerates only roundoff (64 double-precision epsilons in fractional
integrated weight), uses the full-band denominator, and raises on incomplete
coverage. Spacing alone does not identify gaps. Provide an explicit mask or
``valid_intervals`` for missing data. Spectrum uncertainties are not propagated.

Wavelengths must be positive and strictly increasing in the response.
Transmission may have arbitrary normalization or percent units. Negative,
nonfinite, masked or all-zero profiles and unknown detector conventions
raise errors. The integral stops at the tabulated endpoints, including when
they have nonzero transmission. SVO wavelength units are converted to Å.
Check the source references for matching air/vacuum conventions when precision
requires it. SpecLib does not transform between those frames.

Magnitudes and SEDs
-------------------

``j.get_zeropoint("AB")`` returns the alternate zero point as a quantity.
To inspect its provenance and uncertainty use ``Filter(j.filter_id, "AB")``.
The selected system on ``j`` remains Vega. ``mag_to_flux`` returns the mean
and standard deviation of :math:`Z\,10^{-0.4m}` in the calibration's native
unit, commonly Jy. The calculation uses exact moments for independent
magnitude and calibration errors with a Gaussian magnitude uncertainty.
A missing published calibration error is ``None``. In that case the returned
uncertainty is conditional on the tabulated zero point. Missing zero points
and non-Pogson calibrations permit synthetic flux but preclude this magnitude
conversion.

``wl_eff`` is SVO's effective wavelength, used for SED plotting.
``wl_ref`` is the catalog reference wavelength and ``wl_pivot`` the catalog
pivot. These can differ. Keep the native units when reporting a survey zero
point. For example, 2MASS J's specified Vega calibration is 1594 Jy at its
isophotal reference of 12350 Å. SVO's calculated ST zero point in Jy
corresponds to its ST density per wavelength at the SVO pivot of 12393 Å.
A survey reference flux and a flux averaged over a band represent different
measurements. Use the calibration reference for the appropriate conversion.

:class:`~speclib.SED` stores flux, effective wavelength, and bandwidth in
filter order. Unavailable wavelength or width metadata appears as NaN in
these arrays. ``filter_provenance`` identifies each input snapshot, including
repeated bands. ``SED.from_grid`` accepts the model selections of
:meth:`speclib.Spectrum.from_grid`. :class:`~speclib.SEDGrid` precomputes
PHOENIX-ACES photometry. Use ``get_flux()`` to retrieve independent band flux
densities in filter order, from the nearest model or, with
``interpolate=True``, by trilinear interpolation. For an SED
from a supplied spectrum, unknown library identity is ``None``. An explicit
``model_grid`` label must agree with any recorded source identity.

Reproduce an observation offline
--------------------------------

First use downloads a snapshot for the exact filter and magnitude system.
Subsequent construction reads the validated copy under ``filters/svo/``
in the :doc:`configured library root <../installation>`. Discovery and
uncached calibrations need service access. To reproduce a result on another
machine, copy the snapshots with their original filenames:

.. code-block:: python

   from pathlib import Path
   from shutil import copy2
   from speclib.utils import set_library_root

   archive = Path("observation-library")
   destination = archive / "filters" / "svo"
   destination.mkdir(parents=True, exist_ok=True)
   copy2(j.snapshot_path, destination)
   set_library_root(archive)
   restored = Filter(j.filter_id, j.mag_system)
   assert restored.meta["provenance"]["sha256"] == j.meta["provenance"]["sha256"]

Archive each calibration used, plus the SpecLib version. The JSON includes
the native response and metadata, service URL, retrieval time, Astroquery
version and a SHA-256 of the scientific payload. To adopt the current SVO
record use ``Filter(j.filter_id, refresh=True)``. This replaces that
calibration's snapshot after validation. Archive the old file first to keep
both revisions.

Migrating from beta 15
----------------------

* Replace ``Filter("2MASS J")`` with ``Filter("2MASS/2MASS.J")``, and
  ``"Bessell V"`` with ``"Generic/Bessell.V"``. Other catalog families
  include ``Spitzer/IRAC.I1``, ``Kepler/Kepler.K`` and ``TESS/TESS.Red``.
* The old Gaia G, G_BP and G_RP data correspond to ``GAIA/GAIA2r.G``,
  ``GAIA/GAIA2r.Gbp`` and ``GAIA/GAIA2r.Grp``. The revised DR2 G profile
  contains negative samples and fails validation. Select ``GAIA/GAIA3.G``
  specifically for the EDR3/DR3 system.
* Pass the native Filter to each calculation. For an explicitly resampled
  response for display use ``j.response.resample(wavelength)``. Remove calls
  to ``Filter.resample()`` and the ``nsamples`` argument to ``mag_to_flux()``.
* J's published effective width changes from 1624.32 to 1520.26 Å. On a
  well-sampled flat spectrum, beta 15 returned 1.00000277 times the input
  density in J and 1.00002239 in Bessell V. Both now recover unity.
  Differences depend on the response and sampling, especially for spectra
  and filters on different grids of the same length.
