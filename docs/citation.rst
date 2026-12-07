Citation
========

If ``speclib`` contributes to published work, cite both:

#. the archived Zenodo release corresponding to the version used,
   `doi:10.5281/zenodo.7868049 <https://doi.org/10.5281/zenodo.7868049>`_; and
#. Rackham & de Wit (2024), *Toward Robust Corrections for Stellar
   Contamination in JWST Exoplanet Transmission Spectra*,
   `doi:10.3847/1538-3881/ad5833
   <https://doi.org/10.3847/1538-3881/ad5833>`_.

This is the repository's preferred citation guidance as recorded in
``CITATION.cff``. The Zenodo concept DOI resolves to the release archive; cite
the exact version used where your reference manager supports version-specific
metadata.

Model library citations
-----------------------

Also cite the data product underlying your result:

* PHOENIX-ACES-AGSS-COND-2011 (``phoenix-aces``): `Husser et al. (2013)
  <https://doi.org/10.1051/0004-6361/201219058>`_.
* SPHINX I V4 (``sphinx-i``): `Zenodo data record 11392341
  <https://doi.org/10.5281/zenodo.11392341>`_ and `Iyer et al. (2023)
  <https://doi.org/10.3847/1538-4357/acabc2>`_, as requested by the data
  record.
* SPHINX II V3 (``sphinx-ii``): `Iyer et al. (2026)
  <https://doi.org/10.3847/1538-4357/ae285d>`_ and the `V3 spectral archives
  <https://doi.org/10.5281/zenodo.18476556>`_.
* MPS-ATLAS: `Kostogryz et al. (2023)
  <https://doi.org/10.3847/2515-5172/acc180>`_, the `Edmond v3 data release
  <https://doi.org/10.17617/3.NJ56TR>`_, `Witzke et al. (2021)
  <https://doi.org/10.1051/0004-6361/202140275>`_, and `Kostogryz et al.
  (2022) <https://doi.org/10.1051/0004-6361/202243722>`_.
* Smitha et al. stellar surface components: `Smitha et al. (2025)
  <https://doi.org/10.3847/2041-8213/ad9aaa>`_ and the `Edmond v1.0 data
  release <https://doi.org/10.17617/3.HS2EE6>`_.
* Kostogryz et al. specific intensities: `Kostogryz et al. (2026)
  <https://arxiv.org/abs/2606.21912>`_ and the `Kostogryz Edmond V1.0 release
  <https://doi.org/10.17617/3.FBTIYY>`_.
* PHOENIX/1D NewEra V3 (HSR, Gaia, JWST, and LowRes): `Hauschildt et al. (2025)
  <https://doi.org/10.1051/0004-6361/202554171>`_ and `FDR release 3.5
  <https://doi.org/10.25592/uhhfdm.18108>`_ of the V3 spectral products.
  When using supplemental HSR models, also cite the
  `additional-model record 17936 <https://doi.org/10.25592/uhhfdm.17936>`_.

See :doc:`models/index` for the exact product that each selector loads. The
repository's contribution-credit policy is available on :doc:`contributing`.

Filter profiles
---------------

When using SVO profiles, cite the SVO Filter Profile Service
(`Rodrigo et al. 2024 <https://doi.org/10.1051/0004-6361/202449998>`_)
and the survey's response and calibration references. A filter's ``meta``
contains ``ProfileReference`` and ``CalibrationReference`` when SVO supplies
them. Record the exact filter ID and the snapshot hash with the result.
