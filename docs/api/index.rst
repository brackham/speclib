API reference
=============

Import these classes and functions directly from ``speclib``. The
:doc:`user guide <../user_guide/index>` shows how to combine them.

.. currentmodule:: speclib

* :doc:`spectra` — :class:`Spectrum`, :class:`BinnedSpectrum`,
  :func:`extinction_curve`
* :doc:`spectral_grids` — :class:`SpectralGrid`, :class:`BinnedSpectralGrid`
* :doc:`instruments` — :func:`list_instrument_profiles`, :func:`get_profile`,
  :class:`InstrumentProfile`
* :doc:`specific_intensities` — :class:`SpecificIntensitySpectrum`,
  :class:`SpecificIntensityGrid`, :class:`BinnedSpecificIntensitySpectrum`
* :doc:`photometry` — :class:`Filter`, :func:`apply_filter`,
  :func:`band_extinction`, :func:`mag_to_flux`, :class:`SED`, :class:`SEDGrid`
* :doc:`utilities` — model downloads, native data, cache location and
  wavelength conversions

Signatures use ``<unspecified>`` for parameters that accept alternative
keywords. For example, :meth:`Spectrum.from_grid` defaults to solar
metallicity when all forms are omitted. Grid retrieval requires an
explicit coordinate.

The same objects are available from ``speclib.core`` (spectra and grids),
``speclib.photometry``, ``speclib.extinction`` and ``speclib.instruments``. Import cache settings,
native loaders and wavelength conversions from ``speclib.utils``.
The package-level download functions are also available there.

.. toctree::
   :hidden:
   :maxdepth: 1

   spectra
   spectral_grids
   instruments
   specific_intensities
   photometry
   utilities
