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
  interpolation. A ``UserWarning`` names the requested and returned parameters
  when they differ.

Nearest selection compares available models in units of the typical step on
each parameter axis, within the chosen physical slice. Ties use the first
minimum in model order. A missing interpolation corner raises an error.
Use ``interpolate=False`` to request a discrete model in a sparse region.
Reduced NewEra supports exact special models outside the regular backbone.

A library can lack a combination even when each value lies on its axes. For
example, the reduced NewEra archives have no model at 4600 K, log g = 4.5, and
[M/H] = +0.5, so ``interpolate=False`` warns and returns the 4500 K model.
``get_spectrum()`` and ``Spectrum.from_grid`` record the returned parameters in
``meta``; ``get_flux()`` returns only the flux. To require the exact model, turn
the warning into an error:

.. code-block:: python

   import warnings

   with warnings.catch_warnings():
       warnings.filterwarnings("error", message="No .* model available at")
       spectrum = Spectrum.from_grid(
           4600, 4.5, metallicity=0.5,
           model_grid="newera-jwst",
           interpolate=False,
       )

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
With ``interpolate=False``, PHOENIX-ACES, NewEra, and SPHINX I select the
nearest available model for a request beyond their axes and warn as above.
