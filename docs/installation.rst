Installation
============

Use Python 3.11, 3.12, or 3.13 in a dedicated environment:

.. code-block:: console

   python -m venv .venv
   source .venv/bin/activate

On Windows PowerShell, activate it with ``.venv\Scripts\Activate.ps1``.
Install the current development version from GitHub:

.. code-block:: console

   python -m pip install git+https://github.com/brackham/speclib.git@main

After the first PyPI release, install with ``python -m pip install astrospeclib``.
For a reproducible installation, pin the published version with
``astrospeclib==<version>``. In either case, check your installation with:

.. code-block:: console

   python -c "import speclib; print(speclib.__version__)"

Use the Read the Docs version selector to open the documentation for your
release tag. The ``latest`` documentation follows development on ``main``.

To update a development installation at the same package version, rerun the
GitHub install command with ``--force-reinstall``. For a local checkout, run ``python -m pip install .`` from the repository root
(or ``python -m pip install -e .`` for an editable installation).
See :doc:`contributing` for development with Poetry. To run the tutorials
locally, also install Matplotlib and Jupyter with
``python -m pip install matplotlib notebook``.

Migrating a GitHub beta
-----------------------

GitHub releases through v0.1.0b16 installed distribution metadata named
``speclib``. Pip treats ``astrospeclib`` as a separate installation even
though both provide the same Python files. The simplest migration is to
create a fresh environment and install the new distribution there. Your
existing model and filter caches can be reused directly.

To reuse a dedicated beta environment, inspect ``python -m pip show speclib astrospeclib``.
Remove both distributions if present, then reinstall from the desired source:

.. code-block:: console

   python -m pip uninstall speclib astrospeclib
   python -m pip install git+https://github.com/brackham/speclib.git@main
   python -m pip check
   python -c "import speclib; from importlib.metadata import version; assert speclib.__version__ == version('astrospeclib')"

For a Poetry checkout, run ``poetry run python -m pip uninstall speclib astrospeclib``
in the project environment, followed by ``poetry install``. Restart any running
notebook kernels. Update dependency lists and lock files that referenced the
GitHub beta under its old distribution name.

The unrelated `PyPI speclib project <https://pypi.org/project/speclib/>`_
also installs an importable package called ``speclib``. Keep that project in
a separate environment. If both were installed together, uninstalling either
one can remove files used by the other.

Spectral libraries and filter snapshots
---------------------------------------

Constructing a :class:`~speclib.Spectrum` in memory needs no network access.
Loading a library model may fetch data from its upstream archive. By default,
downloaded files live under ``~/.speclib/libraries``. To keep large model data
on another volume, set the environment variable before importing ``speclib``:

.. code-block:: console

   export SPECLIB_LIBRARY_PATH=/data/stellar-models

For the current Python process, the equivalent configuration is:

.. code-block:: python

   from speclib.utils import set_library_root

   set_library_root("/data/stellar-models")

Calling ``set_library_root(None)`` restores selection from the environment
variable or default path. The selected path is returned by
:func:`speclib.utils.get_library_root`.

Downloads range from small individual files to archives of several gigabytes.
The :doc:`model-library reference <models/index>` lists download sizes, cache
behavior, and prefetch helpers for each library.

Photometric filters use Astroquery to download an SVO profile and calibration
on first use. Validated snapshots live under ``filters/svo/`` in the same library
root. See :doc:`user_guide/photometry` for offline reuse and refresh.
