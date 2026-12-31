Interpolation and boundaries
============================

Retrieve the nearest model or an interpolated one from an existing grid:

.. code-block:: python

   nearest = grid.get_spectrum(3050, 4.25, metallicity=0.0)
   interpolated = grid.get_spectrum(3050, 4.25, metallicity=0.0, interpolate=True)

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

* ``interpolate=False`` (the default) returns a nearest available combination
  without interpolation. A ``UserWarning`` names the requested and returned
  parameters when they differ;
* ``interpolate=True`` uses trilinear interpolation when every necessary corner
  exists.

Nearest selection compares available models in units of the typical step on
each parameter axis, within the chosen physical slice. Ties use the first
minimum in model order. A missing interpolation corner raises an error.
Reduced NewEra supports exact special models outside the regular backbone.

A library can lack a combination even when each value lies on its axes. For
example, the reduced NewEra archives have no model at 4600 K, log g = 4.5, and
[M/H] = +0.5, so the default warns and returns the 4500 K model.
``get_spectrum()`` and ``Spectrum.from_grid`` record the returned parameters in
``meta``; ``get_flux()`` returns only the flux. To require the exact model from
``Spectrum.from_grid``, turn the warning into an error:

.. code-block:: python

   import warnings

   with warnings.catch_warnings():
       warnings.filterwarnings("error", message="No .* model available at")
       spectrum = Spectrum.from_grid(
           4600, 4.5, metallicity=0.5, model_grid="newera-jwst",
       )

``Spectrum.from_grid`` warns for each different substitution. A grid warns only
for its first, so that a retrieval can call ``get_flux()`` many times. Later
substitutions by that grid, or by grids derived from it, are silent. Check
``grid.points`` for the models a grid holds.

Nearest selection makes the flux a step function of the stellar parameters. Use
``interpolate=True`` when a fit or sampler must resolve parameters more finely
than the grid spacing.

Bounds and extrapolation
------------------------

Spectral, binned and SED grids align finite, ordered constructor bounds outward to available axis values.
Only portions beyond the global library range generate a warning; interior
bounds expand to bracket the request. A
retrieval outside the resulting ``teff_bds``, ``logg_bds``, or ``metallicity_bds``
raises ``ValueError``. No grid retrieval extrapolates beyond loaded bounds.

``Spectrum.from_grid`` does not run the constructor clipping step. MPS-ATLAS
and SPHINX II reject values beyond the selected set or slice's indexed axes.
By default, PHOENIX-ACES, NewEra, and SPHINX I select the nearest available
model for a request beyond their axes and warn as above.
Interpolated requests require bracketing coordinates. Reduced NewEra then
rejects metallicities outside its interpolation range with
``FileNotFoundError``, except when an exact one-decimal native lookup succeeds.
