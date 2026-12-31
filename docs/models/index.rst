Model libraries
===============

Choose a product by wavelength sampling, stellar parameters and the
quantity you need. Models come from external archives. The table gives
the initial download for each choice. See :doc:`../user_guide/model_libraries`
for loading and offline reuse and :doc:`../citation` for references.

.. list-table::
   :header-rows: 1

   * - Scientific task
     - Library and selector
     - Download
   * - Resolve individual stellar lines
     - :doc:`phoenix` (``phoenix-aces``)
     - Individual FITS files
   * - Choose high sampling or a reduced wavelength grid
     - :doc:`newera` (``newera-hsr``, ``newera-gaia``, ``newera-jwst``,
       ``newera-lowres``)
     - Individual HSR files or 0.85–18.2 GB per reduced archive
   * - Compare 1D model SEDs across abundance mixtures
     - :doc:`mps_atlas` (``mps-atlas-set1``, ``mps-atlas-set2``)
     - About 9.5 GB per set
   * - Vary C/O in cloud-free M dwarfs
     - :doc:`sphinx` (``sphinx-i``)
     - 161 MB
   * - Compare cloud models in M dwarfs
     - :doc:`sphinx_ii` (``sphinx-ii``)
     - 27–211 MB per archive
   * - Compare quiet photospheres and spot components
     - :doc:`smitha2025` (``Spectrum.from_smitha2025``)
     - One text file per stellar type
   * - Study center-to-limb variations in specific intensity
     - :doc:`kostogryz2026` (``kostogryz2026``)
     - One HDF5 file per model and metallicity

The Kostogryz library supplies :doc:`specific intensities
<../user_guide/specific_intensities>` per steradian at ten disk positions.
The other libraries supply surface flux densities.

.. toctree::
   :hidden:
   :maxdepth: 1

   phoenix
   mps_atlas
   kostogryz2026
   smitha2025
   sphinx
   sphinx_ii
   newera

.. _legacy-libraries:

Using older local libraries
---------------------------

:meth:`~speclib.Spectrum.from_grid` also reads two legacy formats from
directories named after their selectors. Supply two-column text files
with wavelength in Å and surface flux density in erg s⁻¹ cm⁻² Å⁻¹.

* ``drift-phoenix`` accepts 1000–3000 K in steps of 100 K, log g of
  3–6 in steps of 0.5 and metallicity labels −0.6, −0.3, 0 and +0.3.
  An example filename is ``lte_2500_5.0-0.0.7.dat.txt``. See
  `Witte et al. (2011) <https://doi.org/10.1051/0004-6361/201014105>`_.
* ``nextgen-solar`` accepts 1600–4000 K in steps of 100 K, then up to
  10,000 K in steps of 200 K, log g of 3.5–5.5 in steps of 0.5 and
  solar metallicity. An example is ``lte04000_+4.5_+0.0_NextGen-solar.dat``.
  `Hauschildt et al. (1999) <https://doi.org/10.1086/306745>`_ describe
  the 3000–10,000 K grid.

These are lookup axes. Coverage, composition and wavelength conventions
depend on your files. Cite the release you used. The legacy ``feh`` alias
passes the metallicity label through without assigning a metallicity type.
Interpolation requires all corner files on the same wavelength grid.
