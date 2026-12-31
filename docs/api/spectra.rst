Spectrum and binned spectra
===========================

See :doc:`../user_guide/model_libraries` for grid selectors, native metallicity
coordinates, and source-library metadata.

.. currentmodule:: speclib

Spectrum
--------

.. autoclass:: Spectrum
   :members: valid_intervals, valid_mask, from_grid, from_smitha2025, select_wavelength, redden, deredden, resample, regularize, set_spectral_resolution, set_spectral_resolving_power, set_variable_resolving_power, observed_by, bin
   :show-inheritance:

Extinction curve
----------------

See :doc:`../user_guide/extinction` for examples with stellar spectra and photometry.

.. autofunction:: extinction_curve

BinnedSpectrum
--------------

.. autoclass:: BinnedSpectrum
   :members:
