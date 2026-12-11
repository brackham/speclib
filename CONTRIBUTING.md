# Contributing to speclib

Bug reports, ideas, documentation improvements, and code contributions are welcome.
Use [GitHub Issues](https://github.com/brackham/speclib/issues/new/choose) to report a bug or request a feature. For bugs, include a small example, the error message, and your Python and `speclib` versions. Please discuss substantial features or API changes in an issue before starting work.

## Development environment

Fork the repository, clone your fork, and create a branch for your change. Use Python 3.12 and [Poetry](https://python-poetry.org/):

```bash
git clone https://github.com/YOUR_USERNAME/speclib.git
cd speclib
poetry env use python3.12
poetry install
git switch -c your-change
```

Run `poetry install` again after pulling dependency changes. Keep code compatible with Python 3.11, 3.12, and 3.13.

## Tests and documentation

Run the tests relevant to your change while developing, then the full suite:

```bash
poetry run pytest tests/test_core.py
poetry run pytest
```

Run `poetry run tox` to test the installed distribution on Python 3.11, 3.12, and 3.13. Check the summary for missing interpreters. CI runs the suite on Linux for all three versions and on Windows for Python 3.12. The documentation job runs the tutorial download test with its optional dependencies installed.

The suite uses temporary library caches and local model and filter fixtures.
To check against the original calibration files, set `SPECLIB_NIRSPEC_SOURCE_DIR`
to the directory of STScI dispersion FITS files and `SPECLIB_STIS_SOURCE_DIR`
to the directory of STIS line-spread functions. Both checks skip when their
source directory is unspecified. The [instrument conversion guide](https://github.com/brackham/speclib/blob/main/scripts/instruments/README.md)
identifies the pinned files. The [convolution study](https://github.com/brackham/speclib/blob/main/development/convolution-accuracy.md)
and [photometry comparison](https://github.com/brackham/speclib/blob/main/development/svo-photometry.md) give commands,
reference calculations, and accuracy limits for the longer diagnostics.

Build the documentation with warnings treated as errors:

```bash
poetry run sphinx-build -b html -W --keep-going docs docs/_build/html
poetry run sphinx-build -b linkcheck docs docs/_build/linkcheck
```

Open `docs/_build/html/index.html` to review the result. The HTML build executes the five offline tutorials. Link checking needs network access; mention unavailable external sites in your pull request.

## Pull requests

Keep each pull request focused on one change. Explain the problem, describe the result, and list the checks you ran. Include tests for bug fixes and new behavior, and update the relevant documentation. Cite scientific sources and explain any changes to units, model parameters, interpolation, or assumptions.

## Credit

Contributions are acknowledged through GitHub history, release notes, or citation metadata. The maintainer determines release authorship in `CITATION.cff` and Zenodo from the scientific, intellectual, and maintenance contributions to that release.
