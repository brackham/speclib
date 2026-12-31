Specific-intensity spectra and grids
=====================================

See :doc:`../user_guide/specific_intensities` for a comparison of
disk positions and :doc:`../models/kostogryz2026` for available models.

.. currentmodule:: speclib

SpecificIntensitySpectrum
-------------------------

.. autoclass:: SpecificIntensitySpectrum
   :members: intensity, from_library, valid_intervals, valid_mask, observed_by, select_wavelength, redden, deredden, resample, regularize,
             set_spectral_resolution, set_spectral_resolving_power,
             set_variable_resolving_power, bin
   :show-inheritance:

SpecificIntensityGrid
---------------------

.. autoclass:: SpecificIntensityGrid
   :members: from_library, available_models, available_magnetic_states, spectra, at_mu

BinnedSpecificIntensitySpectrum
-------------------------------

.. autoclass:: BinnedSpecificIntensitySpectrum
   :members:
