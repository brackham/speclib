Photometry and SEDs
===================

See :doc:`../user_guide/photometry` for examples, integration conventions
and magnitude systems.

.. currentmodule:: speclib

Filter
------

.. autoclass:: Filter
   :members: list_available, get_zeropoint

SED
---

.. autoclass:: SED
   :members: from_grid

SEDGrid
-------

.. autoclass:: SEDGrid
   :members: get_flux, get_SED

Functions
---------

.. autofunction:: apply_filter

.. autofunction:: band_extinction

.. autofunction:: mag_to_flux
