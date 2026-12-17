"""Stage 02 — NL flattening; based on original notebook cell 23."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .acquire import read_package, verify_file


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_nl(archive, log):
    """Read the original manifest and verify all NL source bytes before profiling."""
    _, records = read_package(archive, "NL")
    objects = {}
    with ZipFile(archive) as z:
        for r in records:
            content, check = verify_file(z, r)
            if not check["integrity_ok"]:
                raise ValueError(f"Integrity failure: {r['file']}")
            objects[r["file"]] = json.loads(content)
    manifest = pd.DataFrame(records)
    manifest["role"] = np.where(
        manifest.file.str.endswith("catalogue.json"), "catalogue", "observations"
    )
    manifest["n"] = [
        sum(len(g["MetingenLijst"]) for g in objects[f]["WaarnemingenLijst"])
        if role == "observations"
        else 0
        for f, role in zip(manifest.file, manifest.role)
    ]
    log.record(
        "read_verified_snapshot",
        [Path(archive).name, "meuse_data/manifest.jsonl"],
        [],
        {"files": len(records), "verified_sha256": {r["file"]: r["sha256"] for r in records}},
        ["Same course snapshot as acquisition; no download or raw write."],
    )
    return manifest, objects


def flatten_nl(manifest, objects, log):
    """One row per original measurement, preserving native value/unit and source indices."""
    load = objects.__getitem__
    rows = []
    groups = []
    for f in manifest[manifest.role.eq("observations")].itertuples():
        obj = load(f.file)
        assert obj["Succesvol"]
        period = (
            "P1" if f.file.endswith("_P1.json") else "P2" if f.file.endswith("_P2.json") else "OTHER"
        )
        for i, g in enumerate(obj["WaarnemingenLijst"]):
            a, l, ms = g["AquoMetadata"], g["Locatie"], g["MetingenLijst"]
            agg = a["WaardeBewerkingsMethode"]["Code"]
            slot = ms[0]["Tijdstip"][11:16] if agg == "GEM24H" else ""
            t = pd.to_datetime([r["Tijdstip"] for r in ms], utc=True)
            dt = pd.Series(t).sort_values().diff().dropna().dt.total_seconds()
            freq = (
                "snapshot"
                if not len(dt)
                else "daily"
                if (dt == 86400).all()
                else "10min"
                if (dt == 600).all()
                else "irregular"
            )
            sid = "rws:" + l["Code"] + "|" + digest(a) + "|" + slot
            groups.append(
                {
                    "source_file": f.file,
                    "source_group": i,
                    "group_hash": digest(g),
                    "station": l["Code"],
                    "quantity": a["Grootheid"]["Code"],
                    "unit": a["Eenheid"]["Code"],
                    "datum": a["Hoedanigheid"]["Code"],
                    "method": a["WaardeBepalingsMethode"]["Code"],
                    "instrument": a["MeetApparaat"]["Code"],
                    "frequency": freq,
                    "daily_slot": slot,
                    "aggregation": agg,
                    "n": len(ms),
                    "series_id": sid,
                    "metadata_json": json.dumps(a, ensure_ascii=False),
                }
            )
            for j, r in enumerate(ms):
                q = r["WaarnemingMetadata"]
                v = r["Meetwaarde"]
                rows.append(
                    {
                        "source_file": f.file,
                        "source_sha256": f.sha256,
                        "retrieved_at_utc": f.retrieved_at_utc,
                        "source_group": i,
                        "source_row": j,
                        "station_code": l["Code"],
                        "station_name": l["Naam"],
                        "lat_raw": l["Lat"],
                        "lon_raw": l["Lon"],
                        "crs_raw": l["Coordinatenstelsel"],
                        "location_description": l["Omschrijving"],
                        "quantity": a["Grootheid"]["Code"],
                        "unit_raw": a["Eenheid"]["Code"],
                        "datum_raw": a["Hoedanigheid"]["Code"],
                        "reference_raw": q["Referentievlak"],
                        "method": a["WaardeBepalingsMethode"]["Code"],
                        "instrument": a["MeetApparaat"]["Code"],
                        "aggregation": agg,
                        "daily_slot": slot,
                        "frequency": freq,
                        "series_id": sid,
                        "timestamp_raw": r["Tijdstip"],
                        "value_raw": v["Waarde_Numeriek"],
                        "value_text_raw": v["Waarde_Alfanumeriek"],
                        "quality_code_raw": q["Kwaliteitswaardecode"],
                        "status_raw": q["Statuswaarde"],
                        "period": period,
                    }
                )
    raw = pd.DataFrame(rows)
    series = pd.DataFrame(groups)
    raw["datetime_utc"] = pd.to_datetime(raw.timestamp_raw, utc=True, errors="raise")
    assert len(raw) == manifest.n.sum()

    raw_info = log.save(raw, "data/interim/NL/observations_flat.csv")
    series_info = log.save(series, "data/interim/NL/series_metadata.csv")
    log.record(
        "flatten_nl",
        manifest.file.tolist(),
        [raw_info["path"], series_info["path"]],
        {
            "artifacts": [raw_info, series_info],
            "columns": len(raw.columns),
            "groups": len(series),
            "rows": len(raw),
        },
        [
            "All original observations preserved, including copies and sentinels.",
            "UTC is a derived inspection field; original timestamp retained.",
            "Frequency inferred from observed spacing; exact aggregation windows unconfirmed.",
        ],
    )
    return raw, series


def read_be(archive, log):
    """Read verified Belgian JSON files without writing or changing raw data."""
    _, records = read_package(archive, "BE")
    objects = {}
    with ZipFile(archive) as z:
        for r in records:
            content, check = verify_file(z, r)
            if not check["integrity_ok"]:
                raise ValueError(f"Integrity failure: {r['file']}")
            objects[r["file"]] = json.loads(content)
    manifest = pd.DataFrame(records)
    manifest["role"] = np.where(manifest.file.str.contains("/values_"), "observations", "register")
    manifest["n"] = [
        sum(len(s["data"]) for s in objects[f]) if role == "observations" else len(objects[f]) - 1
        for f, role in zip(manifest.file, manifest.role)
    ]
    log.record(
        "read_verified_snapshot",
        [Path(archive).name, "meuse_data/manifest.jsonl"],
        [],
        {"files": len(records), "verified_sha256": {r["file"]: r["sha256"] for r in records}},
        ["Same course snapshot as acquisition; no download or raw write."],
    )
    return manifest, objects


def be_registers(objects):
    """Read the first row as field names, remaining rows as register entries."""

    def read(name):
        data = objects["raw/BE/" + name]
        if any(len(r) != len(data[0]) for r in data[1:]):
            raise ValueError(f"Unexpected register row width: {name}")
        return pd.DataFrame(data[1:], columns=data[0])

    return read("station_list.json"), read("timeseries_list_all.json")


def flatten_be(manifest, objects, log):
    """Belgian notebook cells 11–17: a row is one observation of one series."""
    stations, metadata = be_registers(objects)
    meta = metadata.copy()
    meta["ts_id"] = meta["ts_id"].astype(str)
    if meta.ts_id.duplicated().any():
        raise ValueError("Ambiguous series IDs in register; resolve before flattening")
    meta = meta.set_index("ts_id")
    frames = []
    series = []
    for f in manifest[manifest.role.eq("observations")].itertuples():
        _, station, name, variable, step, period = Path(f.file).stem.split("_")
        for i, s in enumerate(objects[f.file]):
            cols = s["columns"].split(",")
            if (
                cols != ["Timestamp", "Value", "Quality Code"]
                or len(s["data"]) != int(s["rows"])
                or any(len(r) != len(cols) for r in s["data"])
            ):
                raise ValueError(f"Series structure mismatch: {f.file}")
            sid = str(s["ts_id"])
            m = meta.loc[sid]
            if str(m.station_no) != station or m.parametertype_name != variable:
                raise ValueError(f"Series metadata mismatch: {f.file}")
            if not m.ts_unitsymbol or not m.ts_name:
                raise ValueError(f"Missing unit or series name: {sid}")
            # In this snapshot each file has a single series. Refuse ambiguous lineage.
            if len(objects[f.file]) != 1:
                raise ValueError(f"Multiple objects require a source-group field: {f.file}")
            t = pd.DataFrame(s["data"], columns=cols)
            t = t.assign(
                station=station,
                station_name="Visé" if name == "Vise" else name,
                variable=variable,
                time_step=step,
                period=period,
                series_id=sid,
                source_file=f.file,
                source_row=range(len(t)),
                unit=m.ts_unitsymbol,
                series_name=m.ts_name,
            )
            frames.append(t)
            series.append(
                dict(
                    source_file=f.file,
                    source_sha256=f.sha256,
                    source_group=i,
                    series_id=sid,
                    station=station,
                    variable=variable,
                    time_step=step,
                    period=period,
                    unit=m.ts_unitsymbol,
                    series_name=m.ts_name,
                    rows=len(t),
                )
            )
    df = pd.concat(frames, ignore_index=True)
    # Reproduce the original notebook's hourly then daily concatenation.
    df = pd.concat([df[df.time_step.eq("hour")], df[df.time_step.eq("day")]], ignore_index=True)
    assert len(df) == int(manifest.loc[manifest.role.eq("observations"), "n"].sum())
    assert not df.duplicated(["source_file", "source_row"]).any()
    info = [
        log.save(df, "data/interim/BE/observations_flat.csv"),
        log.save(pd.DataFrame(series), "data/interim/BE/series_metadata.csv"),
    ]
    log.record(
        "flatten_be",
        manifest.file.tolist(),
        [a["path"] for a in info],
        {"artifacts": info, "rows": len(df), "columns": len(df.columns), "series_objects": len(series)},
        [
            "Original 13-column layout; Visé display label normalized from Vise.",
            "Units/series names come from unique register ts_id; raw file and row preserved; SHA-256 linked in series metadata.",
            "Hourly and daily values are distinct rows. No conversion, deletion or imputation.",
        ],
    )
    return df, pd.DataFrame(series)


FR_UNITS = {"QmnJ": "L/s", "QIXnJ": "L/s", "HIXnJ": "mm"}


def read_fr(archive, log):
    """Read the 15 French files from the verified course snapshot."""
    _, records = read_package(archive, "FR")
    objects = {}
    with ZipFile(archive) as z:
        for r in records:
            content, check = verify_file(z, r)
            if not check["integrity_ok"]:
                raise ValueError(f"Integrity failure: {r['file']}")
            objects[r["file"]] = json.loads(content)
    manifest = pd.DataFrame(records)
    manifest["role"] = np.where(manifest.file.str.contains("/obs_elab_"), "observations", "register")
    manifest["n"] = [len(objects[f]["data"]) for f in manifest.file]
    log.record(
        "read_verified_snapshot",
        [Path(archive).name, "meuse_data/manifest.jsonl"],
        [],
        {"files": len(records), "verified_sha256": {r["file"]: r["sha256"] for r in records}},
        ["Original snapshot; no download or raw modification."],
    )
    return manifest, objects


def fr_registers(objects):
    """Keep the overlapping Meuse register separate from the two national pages."""
    meuse = pd.DataFrame(objects["raw/FR/stations_meuse.json"]["data"])
    national = pd.concat(
        [pd.DataFrame(objects[f"raw/FR/stations_all_page{i}.json"]["data"]) for i in (1, 2)],
        ignore_index=True,
    )
    return meuse, national


def flatten_fr(manifest, objects, log):
    """Rebuild the original French notebook's 19 fields, plus five traceability fields."""
    meuse, national = fr_registers(objects)
    if meuse.code_station.duplicated().any():
        raise ValueError("Ambiguous station register")
    stations = meuse.set_index("code_station")
    rows = []
    for f in manifest[manifest.role.eq("observations")].itertuples():
        _, _, station, var, period = Path(f.file).stem.split("_")
        for j, r in enumerate(objects[f.file]["data"]):
            if r["code_station"] != station or r["grandeur_hydro_elab"] != var:
                raise ValueError(f"Metadata mismatch: {f.file}")
            rows.append(
                dict(
                    station_id=station,
                    station_name=stations.loc[station, "libelle_station"],
                    country="France",
                    source="Hub'Eau",
                    timestamp=r["date_obs_elab"],
                    variable=var,
                    value=r["resultat_obs_elab"],
                    unit=FR_UNITS[var],
                    frequency="daily",
                    period=period,
                    quality_code=r["code_qualification"],
                    quality_label=r["libelle_qualification"],
                    status_code=r["code_statut"],
                    status_label=r["libelle_statut"],
                    method_code=r["code_methode"],
                    method_label=r["libelle_methode"],
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    original_file=Path(f.file).name,
                    site_code=r["code_site"],
                    date_prod=r["date_prod"],
                    source_row=j,
                    source_sha256=f.sha256,
                    retrieved_at_utc=f.retrieved_at_utc,
                )
            )
    df = pd.DataFrame(rows)
    # A date is not a time of measurement. Keep original date as string in output.
    assert len(df) == manifest.loc[manifest.role.eq("observations"), "n"].sum()
    artifacts = [
        log.save(df, "data/interim/FR/observations_flat.csv"),
        log.save(meuse, "data/interim/FR/stations_meuse.csv"),
        log.save(national, "data/interim/FR/stations_national.csv"),
    ]
    log.record(
        "flatten_fr",
        manifest.file.tolist(),
        [a["path"] for a in artifacts],
        {"artifacts": artifacts, "rows": len(df), "columns": len(df.columns), "unit_mapping": FR_UNITS},
        [
            "Units documented in acquisition source description, not supplied in observation object.",
            "Date kept without timezone or invented measurement hour.",
            "Native values, codes and source row retained; national and Meuse registers overlap.",
        ],
    )
    return df, meuse, national
