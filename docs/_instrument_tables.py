"""Render registry-backed reference tables during the offline Sphinx build."""
from pathlib import Path

from speclib import get_profile, list_instrument_profiles


def write_tables(directory):
    output = Path(directory) / '_build' / 'instrument_tables'
    output.mkdir(parents=True, exist_ok=True)
    modes = ['.. list-table:: NIRSpec BOTS/S1600A1 coverage (vacuum micrometers)',
             '   :header-rows: 1', '', '   * - Disperser/filter',
             '     - SUB2048', '     - SUB1024A', '     - SUB1024B',
             '     - SUB512 / SUB512S']
    sources = ['.. list-table:: Original STScI dispersion tables',
               '   :header-rows: 1', '',
               '   * - Bundled curve', '     - Original filename',
               '     - FITS creation timestamp (UTC)', '     - Rows']
    seen = set()
    profiles = {mode: get_profile(mode) for mode in list_instrument_profiles()
                if mode.startswith('jwst/nirspec/')}
    for mode, profile in profiles.items():
        if '/bots/' in mode:
            continue
        record = profile.provenance
        suffix = mode.removeprefix('jwst/nirspec/')
        modes.append(f'   * - {suffix.upper()}')
        for subarray in ('sub2048', 'sub1024a', 'sub1024b', 'sub512'):
            selected = (profile if subarray == 'sub2048' else
                        profiles.get(f'jwst/nirspec/bots/s1600a1/{subarray}/{suffix}'))
            coverage = ('Unavailable' if selected is None else '; '.join(
                f'{a:g}–{b:g}' for a, b in selected.valid_intervals.value))
            if subarray == 'sub512':
                small = profiles[f'jwst/nirspec/bots/s1600a1/sub512s/{suffix}']
                assert selected.valid_intervals.value.tolist() == small.valid_intervals.value.tolist()
            modes.append(f'     - {coverage}')
        if record['output_file'] not in seen:
            seen.add(record['output_file'])
            sources += [f'   * - ``{record["output_file"]}``',
                        f'     - `{record["filename"]} <{record["url"]}>`__',
                        f'     - {record["fits_date"]}', f'     - {record["rows"]}']
    (output/'modes.rst').write_text('\n'.join(modes)+'\n')
    (output/'sources.rst').write_text('\n'.join(sources)+'\n')
    _write_phase2_tables(output)
    _write_nircam_tables(output)
    _write_miri_tables(output)


def _write_phase2_tables(output):
    modes = ['.. list-table:: STIS, WFC3 and SOSS (vacuum micrometers)',
             '   :header-rows: 1', '', '   * - Profile identifier',
             '     - Configuration', '     - Valid interval (source)',
             '     - Extended interval', '     - Quality']
    sources = ['.. list-table:: STIS, WFC3 and SOSS resolution prescriptions',
               '   :header-rows: 1', '', '   * - Bundled curve',
               '     - Resolution source', '     - Adopted prescription']
    widths = ['.. list-table:: STIS model LSF half-height checks (52X2)',
              '   :header-rows: 1', '', '   * - Original LSF',
              '     - Wavelength (µm)', '     - Derived FWHM (pixels)',
              '     - Handbook FWHM (pixels)', '     - Width difference (%)']
    for mode in list_instrument_profiles():
        profile = get_profile(mode)
        if not profile.provenance_ref.startswith('phase2_sources.json#'):
            continue
        record = profile.provenance
        coverage = '; '.join(f'{a:g}–{b:g}' for a, b in profile.valid_intervals.value)
        extended = ('; '.join(f'{a:g}–{b:g}' for a, b in profile.extended_intervals.value)
                    if profile.extended_intervals is not None else '—')
        configuration = profile.configuration.replace('/', ' / ')
        modes += [f'   * - ``{mode}``', f'     - {configuration}',
                  f'     - `{coverage} <{profile.coverage_source_url}>`__',
                  f'     - {extended}', f'     - {profile.quality}']
        if 'lsf_sources' in record:
            links = '; '.join(f'`{s["filename"]} <{s["url"]}>`__'
                              for s in record['lsf_sources'])
            anchors = '; '.join(f'{w:g} µm: {p:g} pixels'
                                for w, p in record['handbook_anchors_um_pixels'])
            prescription = (f'LSF half-height width × {record["dispersion_angstrom_per_pixel"]:g}'
                            f' Å/pixel (`dispersion <{record["dispersion_source_url"]}>`__)')
            if anchors:
                prescription += f'; additional `handbook anchors <{record["handbook_source_url"]}>`__: {anchors}'
            checks = dict(record['handbook_comparison_um_pixels'])
            for source, (wave, width) in zip(record['lsf_sources'], record['derived_lsf_anchors_um_pixels']):
                widths += [f'   * - `{source["filename"]} <{source["url"]}>`__',
                           f'     - {wave:g}', f'     - {width:.6f}',
                           f'     - `{checks[wave]:g} <{record["handbook_source_url"]}>`__',
                           f'     - {100 * (width / checks[wave] - 1):+.3f}']
        else:
            c = record['coefficients']
            if 'reference_wavelength_um' in c:
                links = f'`WFC3 Table 8.1 <{record["documentation_url"]}>`__'
                prescription = (f'R = {c["resolving_power"]:g} × λ / {c["reference_wavelength_um"]:g} µm; '
                                f'reference dispersion {c["dispersion_nm_per_pixel"]:g} nm/pixel')
            else:
                links = (f'`Albert et al., Table 2 / §5.3 <{record["publication_url"]}>`__ '
                         f'(`preprint <{record["preprint_url"]}>`__)')
                prescription = (f'R = λ / ({c["resolution_pixels"]:g} × '
                                f'{c["dispersion_nm_per_pixel"]:g} nm); order {c["order"]}')
        sources += [f'   * - ``{record["output_file"]}``',
                    f'     - {links}', f'     - {prescription}']
    for name, lines in [('phase2_modes', modes), ('phase2_sources', sources), ('stis_widths', widths)]:
        (output/f'{name}.rst').write_text('\n'.join(lines)+'\n')


def _write_nircam_tables(output):
    modes = ['.. list-table:: NIRCam Module A Grism R time series (vacuum micrometers)',
             '   :header-rows: 1', '', '   * - Canonical profile identifier',
             '     - Filter', '     - Filter 5% interval',
             '     - Output interval', '     - Coverage source']
    sources = ['.. list-table:: NIRCam nominal resolving-power prescription',
               '   :header-rows: 1', '', '   * - Shared curve',
               '     - Original prescription', '     - Wavelength support']
    seen = set()
    for mode in list_instrument_profiles():
        if not mode.startswith('jwst/nircam/'):
            continue
        p = get_profile(mode)
        record = p.provenance
        coverage = '; '.join(f'{a:g}–{b:g}' for a, b in p.valid_intervals.value)
        name = mode.split('/')[-1]
        a, b = record['filter_5_percent_limits_um'][name]
        modes += [f'   * - ``{mode}``', f'     - {name.upper()}',
                  f'     - {a:g}–{b:g}', f'     - {coverage}',
                  f'     - `STScI coverage <{p.coverage_source_url}>`__']
        if record['output_file'] not in seen:
            seen.add(record['output_file'])
            lo, hi = record['calibration_domain_um']
            sources += [f'   * - ``{record["output_file"]}``',
                        f'     - `Greene et al. (2017), §3.2 / Figure 2 <{record["publication_url"]}>`__ '
                        f'(`original paper <{record["original_publication_url"]}>`__); '
                        f'`STScI Figure 1 <{record["documentation_url"]}>`__',
                        f'     - {lo:g}–{hi:g} µm (see boundary assumption below)']
    (output/'nircam_modes.rst').write_text('\n'.join(modes)+'\n')
    (output/'nircam_sources.rst').write_text('\n'.join(sources)+'\n')


def _write_miri_tables(output):
    modes = ['.. list-table:: MIRI LRS slitless time series (vacuum micrometers)',
             '   :header-rows: 1', '', '   * - Canonical identifier (alias)',
             '     - Supported setup', '     - Output interval', '     - Quality']
    sources = ['.. list-table:: MIRI nominal design prescription',
               '   :header-rows: 1', '', '   * - Bundled curve',
               '     - Resolution authority', '     - Model support / coverage authority']
    for mode in list_instrument_profiles():
        if not mode.startswith('jwst/miri/'):
            continue
        p = get_profile(mode)
        record = p.provenance
        lo, hi = p.valid_intervals.value[0]
        a, b = record['calibration_domain_um']
        modes += [f'   * - ``{mode}`` (``jwst/miri/lrs/slitless``)',
                  f'     - {p.configuration}', f'     - {lo:g}–{hi:g}',
                  f'     - {p.quality}']
        sources += [f'   * - ``{record["output_file"]}``',
                    f'     - `STScI linear trend <{record["documentation_url"]}>`__; '
                    f'`Kendrew et al., Figure 3 <{record["publication_url"]}>`__ '
                    f'(`preprint <{record["preprint_url"]}>`__)',
                    f'     - {a:g}–{b:g} µm nominal design; '
                    f'`STScI useful-coverage caveats <{p.coverage_source_url}>`__']
    (output/'miri_modes.rst').write_text('\n'.join(modes)+'\n')
    (output/'miri_sources.rst').write_text('\n'.join(sources)+'\n')
