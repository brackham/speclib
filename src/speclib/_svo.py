"""Acquire and validate persistent SVO FPS snapshots."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import astropy.units as u
import numpy as np

from . import utils

FLAM = u.erg / (u.cm**2 * u.s * u.AA)
SYSTEMS = ("Vega", "AB", "ST")

# The IPAC All-Sky Release RSRs already include lambda (VI.4.a). SVO labels
# these specific curves as photon counters. Guard against future replacements.
_IPAC_RSR = {
    "2MASS/2MASS.J": "eb9ef0f99986de877aab3cfd4874ef6ff6e7d49634d91ea6306d073ac6a432ef",
    "2MASS/2MASS.H": "621c758ea8b7f94cb63044b25ac2211e676a4d7984f5bdf8cb91b9d20de489eb",
    "2MASS/2MASS.Ks": "696e1a9e0a8c91401818421ca27af350121344ef4b8f42bcb5f9f6a7a81923cc",
}


def _digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _encode(value):
    if isinstance(value, u.Quantity):
        return {"value": value.value.tolist(), "unit": str(value.unit)}
    if isinstance(value, np.generic):
        return value.item()
    return value


def _download(filter_id, system):
    from astroquery.svo_fps import SvoFps

    # ID alone also returns profiles without a Vega calibration. The full
    # metadata call includes get_zeropoint's four fields plus PhotCalID.
    query = {} if system == "Vega" else {"phot_cal_id": f"{filter_id}/{system}"}
    try:
        meta = SvoFps.get_filter_metadata(filter_id, cache=False, **query)
        table = SvoFps.get_transmission_data(filter_id, cache=False, **query)
    except IndexError as exc:
        raise ValueError(f"No SVO profile or {system} calibration for {filter_id!r}") from exc

    wave, response = table["Wavelength"], table["Transmission"]
    if any(np.any(np.ma.getmaskarray(column)) for column in (wave, response)):
        raise ValueError(f"Masked samples in SVO profile {filter_id}")
    payload = {
        "metadata": {key: _encode(value) for key, value in meta.items()},
        "wavelength_unit": str(wave.unit),
        "transmission_unit": str(response.unit or u.one),
        "wavelength": wave.tolist(),
        "transmission": response.tolist(),
    }
    return {
        "schema": 1, "filter_id": filter_id, "mag_system": system,
        "retrieved": datetime.now(timezone.utc).isoformat(),
        "source_url": SvoFps.SVO_MAIN_URL, "astroquery_version": version("astroquery"),
        "sha256": _digest(payload), "payload": payload,
    }


def _validate(record, filter_id, system):
    payload = record["payload"]
    if (record["schema"] != 1 or record["filter_id"] != filter_id
            or record["mag_system"] != system or record["sha256"] != _digest(payload)):
        raise ValueError("Snapshot schema, identity or checksum mismatch")
    meta = {
        key: u.Quantity(value["value"], value["unit"]) if isinstance(value, dict) else value
        for key, value in payload["metadata"].items()
    }
    if meta.get("filterID") != filter_id:
        raise ValueError(f"SVO returned a different filterID for {filter_id!r}")
    cal_id = f"{filter_id}/{system}"
    has_zp = meta.get("ZeroPoint") is not None
    for key, expected in (("PhotCalID", cal_id), ("MagSys", system)):
        if (has_zp or meta.get(key) is not None) and meta.get(key) != expected:
            raise ValueError(f"Unexpected or missing {key} for {cal_id}")
    for key in ("WavelengthEff", "WavelengthPivot", "WavelengthRef", "WidthEff"):
        if meta.get(key) is not None:
            value = meta[key].to_value(u.AA)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key} for {filter_id}")
    if has_zp:
        zp = meta["ZeroPoint"]
        if not isinstance(zp, u.Quantity) or not (
            zp.unit.is_equivalent(u.Jy) or zp.unit.is_equivalent(FLAM)
        ) or not np.isfinite(zp.value) or zp.value <= 0:
            raise ValueError(f"Invalid ZeroPoint or flux-density unit for {cal_id}")
        if u.Unit(meta["ZeroPointUnit"]) != zp.unit:
            raise ValueError(f"Inconsistent ZeroPointUnit for {cal_id}")
        error = meta.get("ZeroPointError")
        if error is not None:
            sigma = error.to_value(zp.unit)
            if not np.isfinite(sigma) or sigma < 0:
                raise ValueError(f"Invalid ZeroPointError for {cal_id}")

    wave = u.Quantity(payload["wavelength"], payload["wavelength_unit"]).to(u.AA)
    trans = u.Quantity(payload["transmission"], payload["transmission_unit"]).to(u.one)
    if (wave.ndim != 1 or wave.shape != trans.shape or wave.size < 2
            or not np.all(np.isfinite(wave.value)) or np.any(wave.value <= 0)
            or not np.all(np.diff(wave.value) > 0)):
        raise ValueError(f"Expected finite, positive, strictly increasing wavelengths for {filter_id}")
    if (not np.all(np.isfinite(trans.value)) or np.any(trans.value < 0)
            or not np.any(trans.value > 0)):
        raise ValueError(f"Invalid transmission for {filter_id}: require finite, nonnegative response with positive weight")
    detector = {"0": "energy", "1": "photon"}.get(str(meta.get("DetectorType")))
    if detector is None:
        raise ValueError(f"Unknown SVO DetectorType for {filter_id}")
    convention = detector
    samples = np.column_stack((wave.value, trans.value)).astype("<f8", copy=False)
    curve_hash = hashlib.sha256(samples.tobytes()).hexdigest()
    if filter_id in _IPAC_RSR and detector == "photon":
        if _IPAC_RSR[filter_id] != curve_hash:
            raise ValueError(f"Changed 2MASS response for {filter_id}: verify its wavelength weighting")
        convention = "preweighted"

    provenance = {key: record[key] for key in (
        "schema", "filter_id", "mag_system", "sha256", "source_url", "retrieved", "astroquery_version"
    )}
    provenance.update(phot_cal_id=meta.get("PhotCalID"), curve_sha256=curve_hash,
                      response_convention=convention, wavelength_unit=payload["wavelength_unit"],
                      transmission_unit=payload["transmission_unit"])
    return wave, trans, meta, provenance, detector


def load_snapshot(filter_id, system, refresh):
    if (not isinstance(filter_id, str) or filter_id != filter_id.strip()
            or "/" not in filter_id or any(part in ("", ".", "..") for part in filter_id.split("/"))):
        raise ValueError("Use an exact SVO filter ID, for example '2MASS/2MASS.J'")
    if system not in SYSTEMS:
        raise ValueError(f"mag_system must be one of {SYSTEMS}")
    directory = utils.get_library_root() / "filters" / "svo"
    path = directory / f"{_digest([filter_id, system])}.json"

    def read():
        try:
            return _validate(json.loads(path.read_bytes()), filter_id, system)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid SVO snapshot {path}. Restore it or use refresh=True: {exc}") from exc

    if not refresh and path.exists():
        return path, read()
    record = _download(filter_id, system)
    data = _validate(record, filter_id, system)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        if refresh:
            os.replace(temporary, path)
        else:
            # Concurrent first downloads all use the first complete snapshot.
            try:
                os.link(temporary, path)
            except FileExistsError:
                return path, read()
    finally:
        temporary.unlink(missing_ok=True)
    return path, data
