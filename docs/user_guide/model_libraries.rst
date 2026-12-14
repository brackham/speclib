Loading and caching stellar models
==================================

Choose a :doc:`model library <../models/index>` and pass its selector to
:meth:`~speclib.Spectrum.from_grid`. For example, load a metal-poor dwarf
and inspect its wavelength range and source.

.. code-block:: python

   from speclib import Spectrum
   from speclib.utils import get_library_root

   star = Spectrum.from_grid(4000, 4.5, metallicity=-0.5, model_grid="phoenix-aces")
   print(star.wavelength[[0, -1]], star.flux.unit)
   print(star.meta["source_library"], star.meta["metallicity_type"])
   print(get_library_root())

The first two coordinates are effective temperature in kelvin and
:math:`\log_{10} g` with :math:`g` in cm s⁻². The result contains ascending
wavelengths in Å and stellar surface flux density in erg s⁻¹ cm⁻² Å⁻¹.
Unit conversion preserves the library's air or vacuum convention. To predict
the flux at distance :math:`d` without extinction, multiply the surface flux
by :math:`(R_\star/d)^2`.

Use ``wl_min`` and ``wl_max`` for an inclusive wavelength cut. An optional
``wavelength`` array then :doc:`resamples <spectra>` the selected region.
For many evaluations in the same parameter range, :doc:`load a grid
<spectral_grids>` once.

Choosing model parameters
-------------------------

``metallicity`` uses the library's native scale in dex. Equal values can imply
different compositions across libraries. ``speclib`` does
not convert between [Fe/H] and [M/H].

.. list-table::
   :header-rows: 1

   * - Flux library
     - Metallicity
     - Fixed selections
   * - :doc:`../models/phoenix`
     - [Fe/H] (``feh``)
     - Solar alpha ratios
   * - :doc:`../models/newera`
     - [M/H] (``mh``)
     - Product and ``alpha`` (default 0)
   * - :doc:`../models/sphinx`
     - [M/H] (``mh``)
     - ``co_ratio``
   * - :doc:`../models/sphinx_ii`
     - [M/H] (``mh``)
     - ``co_ratio`` and ``cloud_model``. Gray clouds also require
       ``mixing_length`` and ``cloud_opacity``.
   * - :doc:`../models/mps_atlas`
     - [M/H] (``mh``)
     - Set 1 or 2 determines abundances and mixing length.

For flux spectra use either ``metallicity`` or the native alias in
parentheses. Mixing forms or using the wrong alias raises ``ValueError``.
Use ``metallicity_bds`` for grids and ``metallicity_range`` for the NewEra HSR downloader. On [M/H]
grids the corresponding aliases are ``mh_bds`` and ``mh_range``.

For exact and nearest models, ``star.meta["metallicity"]`` records the
selected plane, including any filename rounding. For interpolation it records
the requested value. ``metallicity_type`` identifies the scale.

For :doc:`stellar surface components <../models/smitha2025>` select a
stellar type and component with :meth:`~speclib.Spectrum.from_smitha2025`.
For :doc:`specific intensities <specific_intensities>` choose a model,
[M/H], magnetic state and disk position. Both libraries offer discrete
simulations.

Preparing for offline use
-------------------------

Set the :ref:`cache location <library-cache>` before loading models.
Run the intended selections once with network access, including off-grid
queries that need several interpolation corners. Repeat them offline from
the same root. When moving to another machine, copy the library directories
with their indices, archives and wavelength files.

* PHOENIX-ACES and NewEra HSR fetch individual files. A wavelength cut
  reduces the returned spectrum but the full file is cached.
* Run :func:`~speclib.download_sphinx_grid` before loading SPHINX I.
  SPHINX II, reduced NewEra products and MPS-ATLAS fetch whole archives
  on first use. Check the :doc:`archive sizes <../models/index>` before
  choosing a product.
* The :doc:`download helpers <../api/utilities>` can prepare models in
  advance. :doc:`SVO filter snapshots <photometry>` use the same root.

Migrating earlier scripts
-------------------------

Replace ``phoenix``, ``sphinx`` and ``newera`` with ``phoenix-aces``,
``sphinx-i`` and ``newera-hsr``. Use hyphens in ``newera-gaia``,
``newera-jwst`` and ``newera-lowres``. Replace ``z`` and ``zscale``
with ``metallicity`` and ``feh_bds`` with ``metallicity_bds``.
Existing cache directories and saved source labels remain usable.
See also :ref:`legacy-libraries`.
