Download and cache utilities
============================

For download sizes and offline use, see :doc:`../models/index` and
:doc:`../user_guide/model_libraries`.

Cache location
--------------

.. autofunction:: speclib.utils.get_library_root

.. autofunction:: speclib.utils.set_library_root

Downloading models
------------------

.. currentmodule:: speclib

.. autofunction:: download_phoenix_grid

.. autofunction:: download_sphinx_grid

.. autofunction:: download_sphinx_ii_grid

.. autofunction:: available_sphinx_ii_models

.. autofunction:: download_mps_atlas_grid

.. autofunction:: download_smitha2025_spectra

.. autofunction:: download_kostogryz2026_spectra

.. autofunction:: download_newera_grid

.. autofunction:: download_file

Wavelength conversion
---------------------

.. currentmodule:: speclib.utils

.. autofunction:: vac2air

.. autofunction:: air2vac

Native data and inventories
---------------------------

Use the high-level :meth:`speclib.Spectrum.from_grid` for common units
and increasing wavelengths. The following utilities expose individual
products and their native coordinates.

NewEra
~~~~~~

.. autofunction:: get_newera_record_id

.. autofunction:: load_newera_model_list

.. autofunction:: download_newera_hsr_subset

.. autofunction:: download_newera_file

.. autofunction:: load_newera_wavelength_array

.. autofunction:: load_newera_flux_array

SPHINX I and MPS-ATLAS
~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: load_sphinx_model_list

.. autofunction:: load_sphinx_spectrum

.. autofunction:: load_mps_atlas_model_list

.. autofunction:: load_mps_atlas_spectrum

Surface components and intensities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: load_smitha2025_spectrum

.. autofunction:: available_kostogryz2026_models

.. autofunction:: load_kostogryz2026_intensities

Compatibility utilities
-----------------------

These lower-level helpers remain available in 0.1.x. For stellar model
selection and bounds checking, use :class:`speclib.SpectralGrid`.

.. autofunction:: load_flux_array

.. autofunction:: find_bounds

.. autofunction:: nearest

.. autofunction:: interpolate

.. autofunction:: trilinear_interpolate
