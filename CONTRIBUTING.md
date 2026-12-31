# Contributing to Speclib

Bug reports, ideas, documentation improvements, and code contributions are welcome.
Use [GitHub Issues](https://github.com/brackham/speclib/issues/new/choose) to report a bug or request a feature. For bugs, include a small example, the error message, and your Python and Speclib versions. Please discuss substantial features or API changes in an issue before starting work.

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
poetry run sphinx-build -E -b html -W --keep-going \
    -D nb_execution_mode=force docs docs/_build/html
poetry run sphinx-build -b linkcheck docs docs/_build/linkcheck
```

Open `docs/_build/html/index.html` to review the result. The HTML build executes the five offline tutorials. Link checking needs network access; mention unavailable external sites in your pull request.

## Adding an instrument profile

Start with the observing configuration and its wavelength coverage. A
profile needs a resolving-power curve or a documented prescription for
the spectral width, including enough wavelength range for convolution.
Explain how the reference width relates to the adopted Gaussian FWHM.
The [instrument conversion guide](https://github.com/brackham/speclib/blob/main/scripts/instruments/README.md)
describes the source records, checksums, conversion scripts and tests
that make the tables reproducible.

## Pull requests

Keep each pull request focused on one change. Explain the problem, describe the result, and list the checks you ran. Include tests for bug fixes and new behavior, and update the relevant documentation. Cite scientific sources and explain any changes to units, model parameters, interpolation, or assumptions.

## Credit

Contributions are acknowledged through GitHub history, release notes, or citation metadata. The maintainer determines release authorship in `CITATION.cff` and Zenodo from the scientific, intellectual, and maintenance contributions to that release.

## Releasing Speclib

Write Speclib in prose. Use `astrospeclib` for the PyPI distribution and
`speclib` for Python imports, GitHub and Read the Docs identifiers, and cache
paths. Preserve existing citation metadata and `SPECLIB_*` environment variables.
GitHub betas through v0.1.0b16 used the old distribution name. See the
[installation guide](https://speclib.readthedocs.io/en/latest/installation.html)
when reusing a beta environment. If you ran tox before migrating, use
`poetry run tox -r` once to recreate its installed test environments.

### One-time maintainer setup

1. In GitHub **Settings → Environments**, create `testpypi` and `pypi`. In each,
   allow deployments from selected **tags** matching `v*`. Add a required
   reviewer for `pypi` who can approve your release runs. Under **Settings →
   Rules → Rulesets**, protect `v*` tags against updates and deletion and
   restrict tag creation to release maintainers.
2. Sign in to [TestPyPI](https://test.pypi.org/manage/account/publishing/) and
   [PyPI](https://pypi.org/manage/account/publishing/) with 2FA. On each, add a
   pending GitHub publisher for project `astrospeclib`, owner `brackham`,
   repository `speclib`, workflow filename `release.yml`, and the matching
   environment (`testpypi` or `pypi`). If the project is already yours, add
   the publisher in its Publishing settings. Pending publishers take effect on
   the first successful upload. The workflow uses short-lived OIDC credentials.
3. In [Zenodo's GitHub settings](https://zenodo.org/account/settings/github/),
   confirm `brackham/speclib` is enabled under the existing archive. Keep
   `.zenodo.json` and `CITATION.cff` in sync when changing title, credit or
   license. The all-versions DOI is [10.5281/zenodo.7868049](https://doi.org/10.5281/zenodo.7868049).
4. In the Read the Docs project, confirm the GitHub webhook builds `latest`
   from `main`. In **Settings → Automation Rules**, add a tag rule with
   custom match `^v[0-9]` and action **Activate version**. Activate any desired
   existing tags in **Versions**. Check that the first stable release is
   served at `/en/stable/` and its own `/en/v<version>/` URL.

### Each release

1. Prepare a PR with a new, unused PEP 440 version in `pyproject.toml`
   (e.g., `0.1.0rc1`), a dated `## [<version>] - YYYY-MM-DD` changelog section,
   and current README commands for the release tag, PyPI and `@main`.
   Check the lock file, runtime requirements, attribution and citations.
   For the first PyPI release, switch the prospective installation instructions
   in the README and installation guide to the published command.
2. Verify the full suite, `poetry run tox`, the strict documentation build,
   and the installation jobs on the release PR. To repeat the artifact tests
   locally with Poetry 2.1.3, choose an empty output directory:

   ```bash
   export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
   poetry check --lock
   poetry build --output /tmp/speclib-release-dist
   twine check --strict /tmp/speclib-release-dist/*
   python3.12 scripts/release/check_artifacts.py /tmp/speclib-release-dist
   ```

   The checker creates a fresh environment for each artifact. CI runs it on
   Linux (3.11–3.13), macOS and Windows (3.12).
3. Once authorized to publish, tag the reviewed commit on `main`. Use the
   tag annotation's first line for a concise user-facing release summary:

   ```bash
   version=$(poetry version --short)
   git tag -a "v$version" -m "Briefly describe what changed for users"
   git push origin "refs/tags/v$version"
   ```

   The tag starts the release. Actions builds once, tests both files, and
   uploads them first to TestPyPI. Approve the `pypi` deployment after the
   checks pass. The final job creates **speclib v<version>** with the same
   wheel and sdist, pinned installation command and tagged changelog. Betas
   and release candidates are marked as prereleases.
4. Check the two assets on GitHub, the PyPI version page, the tagged docs,
   and Zenodo's version DOI. Zenodo archives the tagged source from the
   GitHub release. Cite the version DOI for a specific analysis.

If a later job fails, rerun the failed jobs from the same Actions run to reuse
the tested artifacts. For a partial upload, compare the index's SHA-256 hashes
with the retained files and complete only the missing upload with the original
bytes. If the release requires changed files, prepare a new version and tag.
