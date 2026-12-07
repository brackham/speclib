Model libraries
===============

Model spectra are downloaded from external archives. Each library has its own
physical assumptions, parameter coverage, sampling, completeness, citation,
and storage cost. Read the matching page
before selecting a product or ``model_grid`` value.

.. toctree::
   :maxdepth: 1

   phoenix
   mps_atlas
   kostogryz2026
   smitha2025
   sphinx
   sphinx_ii
   newera

Quick selection
---------------

* Use :doc:`phoenix` for the established PHOENIX-ACES-AGSS-COND-2011
  high-resolution stellar library, with individual FITS files downloaded as
  needed.
* Use :doc:`mps_atlas` for a dense FGK grid and broad SED work on 1221
  nonuniform ODF intervals. Choose ``mps-atlas-set1`` or ``mps-atlas-set2``
  for the corresponding abundance and mixing-length assumptions.
* Use :doc:`kostogryz2026` for center-to-limb specific intensities from 3D
  MURaM simulations at ten native disk positions.
* Use :doc:`smitha2025` for discrete quiet, spot, penumbral, and umbral spectra
  from 3D MHD simulations of G2V, K0V, and M0V stars. These products are not
  interpolated or exposed through ``SpectralGrid``.
* Use :doc:`sphinx` for the low-resolution M-dwarf grid with an explicit C/O
  dimension and a comparatively small single archive.
* Use :doc:`sphinx_ii` for mid-to-late M dwarfs with physical condensates
  or gray clouds at two convective mixing lengths.
* Use :doc:`newera` for PHOENIX/1D NewEra V3. Choose ``newera-hsr`` for
  individual high-sampling-rate spectra, or select ``newera-gaia``,
  ``newera-jwst``, or ``newera-lowres`` by wavelength coverage and sampling.

Flux libraries return :class:`~speclib.Spectrum`. The Kostogryz center-to-limb
library returns :class:`~speclib.SpecificIntensitySpectrum`, preserving the
per-steradian intensity unit.
