API reference
=============

Classes, methods, and functions, generated from their docstrings.
For examples, start with the :doc:`../user_guide/index` or
:doc:`../tutorials/index`.

The package exports the spectrum and grid classes from ``speclib.core``,
photometry from ``speclib.photometry``, ``extinction_curve`` from
``speclib.extinction``, and profiles from
``speclib.instruments``. Both import paths are supported. Download helpers
are available at package level and through ``speclib.utils``. The utilities
reference lists the supported cache and native-data entry points. Other
existing utility exports remain available for compatibility in 0.1.x.
Underscore-prefixed modules, archive internals and the grid's SciPy
interpolator are implementation details.

.. toctree::
   :maxdepth: 1

   spectra
   specific_intensities
   spectral_grids
   photometry
   utilities
   instruments
