Interpolation and boundaries
============================

Retrieve an interpolated or nearest model from an existing grid:

.. code-block:: python

   interpolated = grid.get_spectrum(3050, 4.25, metallicity=0.0)
   nearest = grid.get_spectrum(3050, 4.25, metallicity=0.0, interpolate=False)

Interpolation is linear at each wavelength in the three axes
:math:`T_\mathrm{eff}`, :math:`\log g`, and metallicity. It assumes that the
corner spectra share a wavelength axis. Both SPHINX libraries hold C/O fixed.
SPHINX II also fixes cloud treatment, opacity, and mixing length. NewEra fixes
alpha enhancement, and MPS-ATLAS fixes the selected model set.

``metallicity`` always means the selected library's native coordinate:
[Fe/H] for PHOENIX-ACES, [M/H] for NewEra, SPHINX, and MPS-ATLAS.
Speclib does not convert between [Fe/H] and [M/H].

Exact, nearest, and interpolated requests
-----------------------------------------

An exact available combination returns the stored model. For an off-grid
request:

* ``interpolate=True`` (the default) uses trilinear interpolation when every
  necessary corner exists;
* ``interpolate=False`` returns a nearest available combination without
  interpolation.

Nearest selection compares available models in units of the typical step on
each parameter axis, within the chosen physical slice. Ties use the first
minimum in model order. A missing interpolation corner raises an error.
Use ``interpolate=False`` to request a discrete model in a sparse region.
Reduced NewEra supports exact special models outside the regular backbone.

Bounds and extrapolation
------------------------

Spectral, binned and SED grids align finite, ordered constructor bounds outward to available axis values.
Only portions beyond the global library range generate a warning; interior
bounds expand to bracket the request. A
retrieval outside the resulting ``teff_bds``, ``logg_bds``, or ``metallicity_bds``
raises ``ValueError``. No grid retrieval extrapolates beyond loaded bounds.

``Spectrum.from_grid`` does not run the constructor clipping step. MPS-ATLAS
and SPHINX II reject values beyond the selected set or slice's indexed axes.
Reduced NewEra rejects metallicities outside its interpolation range with
``FileNotFoundError``, except when an exact one-decimal native lookup succeeds.
Interpolated requests require bracketing temperature and gravity coordinates.
