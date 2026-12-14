SPHINX II V3
============

Use ``model_grid="sphinx-ii"`` to load a cloudy, disk-integrated M-dwarf spectrum.
For the minimal gray opacity and reduced convective mixing length used by
Iyer et al. (2026), select the following slice:

.. code-block:: python

   from speclib import Spectrum, SpectralGrid

   atmosphere = dict(model_grid="sphinx-ii", cloud_model="gray",
                     mixing_length=0.5, cloud_opacity=-29, co_ratio=0.5)
   spectrum = Spectrum.from_grid(2700, 5.0, mh=0.0, **atmosphere)
   grid = SpectralGrid([2700, 2800], [5.0, 5.0], mh_bds=[0, 0], **atmosphere)
   interpolated = grid.get_spectrum(2750, 5.0, mh=0.0, interpolate=True)

The first request downloads one V3 archive. For the physical condensate
treatment, use ``cloud_model="condensate", co_ratio=0.5`` and omit
``mixing_length`` and ``cloud_opacity``. :doc:`sphinx` describes the separate,
cloud-free SPHINX I V4 models with fixed mixing length 1.

Choosing an atmosphere
----------------------

The condensate models couple cloud sedimentation and convective feedback.
The gray models add a vertically uniform, wavelength-independent opacity.
``cloud_opacity`` is the base-10 logarithm of that opacity in cm²/g.
``mixing_length`` is the ratio of the convective mixing length to the pressure
scale height. Both keywords are required for gray clouds. The condensate
product has no published archive-wide mixing-length label or gray opacity.
All products require the elemental C/O number ratio.

.. list-table:: Archived disk-integrated spectra
   :header-rows: 1

   * - Product
     - Spectra
     - C/O
     - log₁₀ opacity
   * - Condensate
     - 1,739
     - 0.3, 0.5, 0.7, 0.9
     - Inapplicable
   * - Gray, mixing length 1
     - 6,125
     - 0.3, 0.5, 0.7
     - −32, −31, −29, −28
   * - Gray, mixing length 0.5
     - 13,727
     - 0.3, 0.5, 0.7, 0.9
     - −32, −31, −30, −29, −28

Condensate spectra cover 2000–2900 K, log g = 3–5 and [M/H] = −1 to +1.
Gray spectra span 2000–4000 K and log g = 4–5.5, with [M/H] = −0.5 to +1
at mixing length 1 and −1 to +1 at mixing length 0.5. The temperature step
is 100 K. Gravity steps are 0.5 dex for condensates and 0.25 dex for gray
clouds. The native metallicity step is 0.25 dex. Use ``mh`` or
``metallicity`` for the archive's ``logZ`` coordinate.

Individual slices have holes and may cover smaller ranges. For example, the
mixing-length-1 archive contains 41 models at log opacity −32, all at
3700 K or hotter. Inspect the native coordinates and their source files with:

.. code-block:: python

   from speclib import available_sphinx_ii_models

   models = available_sphinx_ii_models("gray", mixing_length=0.5)
   member = models[2700, 5.0, 0.0, 0.5, -29]

``Spectrum.from_grid``, ``SpectralGrid``, and ``BinnedSpectralGrid`` hold the
atmosphere selection fixed. They interpolate only in temperature, gravity,
and [M/H], and raise an error if a native corner is missing.
By default they select an available model using distances in grid-step
units. :class:`~speclib.SED` accepts the same selection through
``SED.from_grid``. See :doc:`../user_guide/photometry`.

Wavelength, flux, and resolution
--------------------------------

The 1,406 native wavelengths descend from 99.01537 to 0.1000553 µm. ``speclib``
returns them in increasing order in Å and converts surface flux density from
W/m²/m to erg/s/cm²/Å. The release does not identify air or vacuum wavelengths,
so the numerical coordinate receives only a unit conversion.

Iyer et al. give a nominal native resolving power of approximately 250.
The midpoint wavelength divided by the adjacent sample spacing is about 250
below 20 µm and about 50 at longer wavelengths. The release provides no
calibrated line-spread function. Instrument matching uses the nominal 250
limit and checks input sampling independently. Gaussian broadening assumes
negligible intrinsic widths. Choose a substantially coarser target and
restrict the wavelength range if the long-wavelength samples undersample it.
Resampling cannot recover finer features. See :doc:`../user_guide/resolution`.

Cache and citation
------------------

:func:`~speclib.download_sphinx_ii_grid` prefetches the selected archive
(26.6 MB for condensates, 93.3 MB or 211.1 MB for gray clouds at mixing
length 1 or 0.5). Under ``<library root>/sphinx-ii/v3/``, speclib retains
the checksum-verified 7z and a random-access cache of its spectra.
Downloads display progress, allow up to 180 seconds of read inactivity,
and retry up to twice after a failed transfer or checksum mismatch.
Initial extraction also needs temporary disk space. The largest product
requires about 1.7 GB during preparation. Use ``overwrite=True`` to refresh
that product. Subsequent requests reuse the completed cache offline.

Spectrum metadata records the physical selection, native metallicity type,
release, dataset DOI, archive, and contributing member paths in
``meta["source_files"]``. Grids record the files within their loaded bounds.

Cite `Iyer et al. (2026) <https://doi.org/10.3847/1538-4357/ae285d>`_
and the `SPHINX II V3 data release <https://doi.org/10.5281/zenodo.18476556>`_.
