PHOENIX/1D NewEra
=================

Family and version
------------------

NewEra is one PHOENIX/1D family with several derived spectral products.
``speclib`` targets the NewEra V3 spectra in **FDR release 3.5**,
`record 18108 <https://doi.org/10.25592/uhhfdm.18108>`_. V3 denotes the
model/spectral-product version; 3.5 denotes the repository release. The model
grid is described by `Hauschildt et al. (2025)
<https://doi.org/10.1051/0004-6361/202554171>`_. It contains LTE,
spherically symmetric atmospheres computed with updated atomic and molecular
line data.

The published overall coverage is 2300--12000 K, log g = 0.0--6.0, and
[M/H] = -4.0--+0.5. The paper describes a nominal temperature spacing of
100 K below 8000 K and 200 K above. The released V3 inventory instead has a
regular backbone of **2300--7000 K by 100 K, then 7200--12000 K by 200 K**;
``speclib`` uses this released sequence for interpolation/grid construction.
Log g spacing is 0.5 dex and metallicity spacing is 0.5 dex. For
-2.0 <= [M/H] <= 0.0, a subset has [alpha/Fe] from -0.2 to +1.2 in 0.2 dex
steps. The scientific grid is explicitly incomplete because some static
atmospheres are physically unavailable. Check the released inventory for
available parameter combinations.

Sparse native models at 3350, 5770, 6050, and 6060 K are available in the main
reduced products; HSR also includes the named 9602 K Vega model. Exact
``Spectrum.from_grid`` requests consult the selected product's inventory or
headers, including these special models. Interpolation uses the regular
temperature sequence above.

Reduced flavors
---------------

All three selectors read the upstream Gaia-style text format: a header and
one flux row per model, with linear wavelength samples in nm and flux in
``W / (m2 nm)``. The following values come from the V3 files' own headers;
the step gives the spacing between wavelength samples. The headers provide
no verified Gaussian FWHM or resolving power.

.. list-table:: Which NewEra flavor should I use?
   :header-rows: 1
   :widths: 17 22 17 20 24

   * - Selector
     - Wavelength grid
     - V3 archive size
     - Intended use
     - Choose it when
   * - ``newera-gaia``
     - 300--1100 nm, 0.1 nm step (8001 samples)
     - 845.4 MB
     - Gaia DR4 spectral product
     - Your analysis is confined to the Gaia optical/near-IR range and you
       want the smallest archive.
   * - ``newera-jwst``
     - 600--28500 nm, 0.2 nm step (139501 samples)
     - 12.1 GB
     - JWST wavelength range and sampling product
     - You require broad near- to mid-infrared coverage, including JWST bands.
   * - ``newera-lowres``
     - 250--2500 nm, 0.01 nm step (225001 samples)
     - 18.2 GB
     - General reduced optical/near-IR spectra
     - You need UV-to-K-band coverage with denser linear sampling.

The names identify the upstream products. To match an instrument
line-spread function after loading, use :doc:`../user_guide/resolution`.
Choose a target resolution compatible with the model's intrinsic resolution
and wavelength sampling.

Cache and extraction
--------------------

Under the library root, ``newera-hsr`` uses the ``newera`` directory.
The reduced products use ``newera_gaia``, ``newera_jwst``, and
``newera_lowres`` for their archives and extracted files.

.. code-block:: python

   from speclib import Spectrum

   spectrum = Spectrum.from_grid(
       4000, 4.5, metallicity=0.0,
       model_grid="newera-gaia",
       interpolate=False,
   )

To prefetch a reduced product, pass its selector to
:func:`~speclib.download_newera_grid`. By default
the downloader retains the tarball without extraction.
The loader extracts the requested metallicity/alpha text member on demand.
It stores the text file beside the tarball for reuse.
For every NewEra selector, ``metallicity`` is native [M/H] and ``mh`` is a
native alias. No [Fe/H]-to-[M/H] conversion is performed. Returned spectra
record ``meta["metallicity"]`` and ``meta["metallicity_type"] = "mh"``.
The upstream ``Z`` filename label denotes [M/H].

To prefetch a single HSR model, restrict all four coordinates. The
2600 K model below has 13,149,991 wavelength samples spanning 900 Å to
930 µm. The HDF5 files supply wavelengths in Å and flux density per cm
of wavelength. The loader converts the latter to erg s⁻¹ cm⁻² Å⁻¹.

.. code-block:: python

   from speclib import Spectrum
   from speclib.utils import download_newera_hsr_subset

   download_newera_hsr_subset(
       teff_range=(2600, 2600), logg_range=(5.0, 5.0),
       metallicity_range=(0.0, 0.0), alpha_range=(0.0, 0.0),
       verbose=True,
   )
   hsr = Spectrum.from_grid(2600, 5.0, metallicity=0.0, model_grid="newera-hsr")

``download_newera_grid`` downloads a whole reduced archive and does not
filter parameter ranges.
Use ``extract="all"`` only when the extra storage and extraction time are
intentional. Bulk extraction preserves the archive's directory structure.
Extraction raises ``ValueError`` for selected members with unsafe paths,
links, or special file types. ``overwrite=True`` clears that flavor's cache
before fetching a fresh archive.

The ``newera-hsr`` selector loads individual high-sampling-rate
HDF5 models using the download links in ``list_of_available_NewEraV3_models.txt``
from record 18108 (HSR records 16738 and 17670). Native availability also
includes the explicit file catalog of the current
`additional-model record 17936 <https://doi.org/10.25592/uhhfdm.17936>`_. This
replaces the additional-model text list removed in release 3.5; there is no
fallback to an older repository release. Main V3 spectra take precedence
where the two inventories overlap.

The full HSR collection is approximately 4.5 TB. The subset downloader
uses inclusive ranges and includes special models. With ``verbose=True``
it reports failed transfers and continues to the next file. Load the
intended models before going offline to confirm that each is present.

HSR and reduced availability are distinct. The main Gaia/JWST/LowRes archives
share an alpha-zero model set; their archive loaders do not automatically
include the separate ``add001`` reduced files in record 18108. These supplemental
products add [M/H] = +0.5 combinations at existing temperatures. The Gaia
archive filename retains the upstream ``v3.4`` suffix in release 3.5.
``SPECLIB_NEWERA_RECORD_ID`` still overrides the main release record; a custom
record uses its own inventory without merging the canonical supplemental
catalog. Existing unchanged V3 archives can be reused from the cache.

Interpolation and caveats
-------------------------

For reduced grids, interpolation fixes ``alpha`` and is trilinear in
Teff, log g, and metallicity when all corners exist. With
``interpolate=True``, ``Spectrum.from_grid``
loads the required native models on the regular backbone
and raises ``ValueError`` if a corner is missing. Special temperatures remain
available by exact lookup. Grid retrieval also requires all interpolation
corners. The default selects the nearest available model instead, with a
``UserWarning`` if it differs from the request.
The main reduced archives lack 4600 K at [M/H] = +0.5 for log g = 4.0 and 4.5.
The HSR inventory lists both models.
The native one-decimal metallicity labels (including ``Z-0.0`` for solar)
remain part of exact lookup and cache naming.

In interpolated requests, metallicities outside the supported range raise
``FileNotFoundError`` unless the one-decimal lookup selects an exact native
model. In that case, metadata records the selected native metallicity.

Reduced grid loaders warn for nonzero alpha because alpha-enhanced reduced
products are not yet reliably supported. The upstream alpha coverage is only
a subset even within its stated metallicity range. Check the inventory for
available combinations.

For publication, cite Hauschildt et al. (2025) and the FDR data release, in
addition to :doc:`../citation` for ``speclib``.
