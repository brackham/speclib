Specific-intensity spectra and grids
=====================================

.. currentmodule:: speclib

SpecificIntensitySpectrum
-------------------------

.. autoclass:: SpecificIntensitySpectrum
   :members: intensity, from_library, select_wavelength, redden, deredden, resample, regularize,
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
