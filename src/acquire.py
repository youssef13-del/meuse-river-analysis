"""Stage 01: offline acquisition from the supplied archive. Python 3.11+, stdlib only.
No network calls, no flattening, no cleaning. NL, BE and FR implemented.
"""

import argparse
import csv
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlparse
from zipfile import ZipFile

ROOT = "meuse_data/"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def append_provenance(
    path, operation, country, inputs, outputs, parameters=None, assumptions=None, run_id=None
):
    """Shared JSONL contract for the subsequent modules (one record per operation)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        event_id=str(uuid.uuid4()),
        run_id=run_id,
        stage="01_acquisition",
        recorded_at_utc=utc_now(),
        country=country,
        operation=operation,
        inputs=inputs,
        outputs=outputs,
        parameters=parameters or {},
        assumptions=assumptions or [],
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_package(archive, country="NL"):
    """Read the README and select the original manifest records for one country."""
    if country not in {"NL", "FR", "BE"}:
        raise ValueError(f"Unknown country: {country}")
    prefix = f"raw/{country}/"
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate ZIP member names")
        readme = z.read(ROOT + "README.md").decode("utf-8")
        records = [
            json.loads(line) for line in z.read(ROOT + "manifest.jsonl").splitlines() if line.strip()
        ]
        selected = [r for r in records if r["file"].startswith(prefix)]
        files = [r["file"] for r in selected]
        members = {
            n[len(ROOT) :] for n in z.namelist() if n.startswith(ROOT + prefix) and not n.endswith("/")
        }
        if not files or len(set(files)) != len(files) or set(files) != members:
            raise ValueError("Manifest and ZIP member names do not match")
    return readme, selected


def verify_file(archive_handle, record):
    """Compare raw bytes, not a re-serialized JSON object."""
    path = PurePosixPath(record["file"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe member: {path}")
    content = archive_handle.read(ROOT + record["file"])
    actual = sha256(content)
    return content, dict(
        expected_sha256=record["sha256"],
        actual_sha256=actual,
        expected_bytes=record["bytes"],
        actual_bytes=len(content),
        integrity_ok=(actual == record["sha256"] and len(content) == record["bytes"]),
    )


def describe_nl_file(record, obj):
    """Count raw observations without flattening or modifying them."""
    if obj.get("Succesvol") is not True:
        raise ValueError(f"API success not true: {record['file']}")
    body = record["body"]
    file = record["file"]
    if file.endswith("/catalogue.json"):
        return dict(
            role="catalogue",
            station="",
            quantity="",
            period="",
            expected_content="Catalogue des lieux, grandeurs, unités et références",
            groups=0,
            observations=0,
            units="",
            catalogue_locations=len(obj["LocatieLijst"]),
        )
    groups = obj["WaarnemingenLijst"]
    if "Locatie" in body:
        station = body["Locatie"]["Code"]
        quantity = body["AquoPlusWaarnemingMetadata"]["AquoMetadata"]["Grootheid"]["Code"]
    else:
        station = body["LocatieLijst"][0]["Code"]
        quantity = body["AquoPlusWaarnemingMetadataLijst"][0]["AquoMetadata"]["Grootheid"]["Code"]
    period = "P1" if file.endswith("_P1.json") else "P2" if file.endswith("_P2.json") else "OTHER"
    label = {"Q": "Débit", "WATHTE": "Hauteur d’eau", "GELDHD": "Conductivité"}[quantity]
    for g in groups:
        if g["Locatie"]["Code"] != station or g["AquoMetadata"]["Grootheid"]["Code"] != quantity:
            raise ValueError(f"Unexpected station or quantity: {file}")
    return dict(
        role="observations",
        station=station,
        quantity=quantity,
        period=period,
        expected_content=f"{label} — {station} — {period if period != 'OTHER' else 'dernière observation disponible'}",
        groups=len(groups),
        observations=sum(len(g["MetingenLijst"]) for g in groups),
        units=", ".join(sorted({g["AquoMetadata"]["Eenheid"]["Code"] for g in groups})),
        catalogue_locations=0,
    )


def be_register(obj):
    """KiWIS registers are matrices: first row = header, then records."""
    header, *rows = obj
    if len(set(header)) != len(header) or any(len(r) != len(header) for r in rows):
        raise ValueError("Invalid KiWIS register matrix")
    return [dict(zip(header, row)) for row in rows]


def describe_be_file(record, obj, series_index):
    """Inventory only: count records, identify request and native metadata."""
    name = PurePosixPath(record["file"]).name
    params = parse_qs(urlparse(record["url"]).query)
    request = params["request"][0]
    base = dict(
        station="",
        quantity="",
        period="",
        groups=0,
        observations=0,
        units="",
        catalogue_locations=0,
        catalogue_series=0,
        series_id="",
        frequency="",
        series_name="",
    )
    if name in ("station_list.json", "timeseries_list_all.json"):
        rows = be_register(obj)
        if name == "station_list.json":
            return dict(
                base,
                role="catalogue",
                expected_content="Registre des stations wallonnes",
                catalogue_locations=len(rows),
            )
        return dict(
            base,
            role="catalogue",
            expected_content="Registre des séries publiées",
            catalogue_series=len(rows),
        )
    _, station, label, quantity, step, period = PurePosixPath(name).stem.split("_")
    if request != "getTimeseriesValues":
        raise ValueError(f"Unexpected request: {name}")
    ts_id = params["ts_id"][0]
    meta = series_index[ts_id]
    if str(meta["station_no"]) != station or meta["parametertype_name"] != quantity:
        raise ValueError(f"Series metadata mismatch: {name}")
    if not obj:
        raise ValueError(f"Empty response: {name}")
    for group in obj:
        columns = group["columns"].split(",")
        if str(group["ts_id"]) != ts_id or int(group["rows"]) != len(group["data"]):
            raise ValueError(f"Series ID or row count mismatch: {name}")
        if columns != ["Timestamp", "Value", "Quality Code"] or any(
            len(r) != len(columns) for r in group["data"]
        ):
            raise ValueError(f"Unexpected observation structure: {name}")
    frequency = {"day": "daily", "hour": "hourly"}[step]
    kind = {"Q": "Débit", "H": "Hauteur d’eau"}[quantity]
    return dict(
        base,
        role="observations",
        station=station,
        quantity=quantity,
        period=period,
        expected_content=f"{kind} — {label} — {frequency} — {period}",
        groups=len(obj),
        observations=sum(len(g["data"]) for g in obj),
        units=meta["ts_unitsymbol"],
        series_id=ts_id,
        frequency=frequency,
        series_name=meta["ts_name"],
    )


def describe_fr_file(record, obj):
    """Inventory of Hub'Eau responses, without flattening or converting values."""
    name = PurePosixPath(record["file"]).name
    params = parse_qs(urlparse(record["url"]).query)
    rows = obj["data"]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Unexpected response structure: {name}")
    base = dict(
        station="",
        quantity="",
        period="",
        groups=0,
        observations=0,
        units="",
        catalogue_locations=0,
        catalogue_series=0,
        frequency="",
        api_version=obj["api_version"],
        response_count=obj["count"],
        next_page=obj.get("next") or "",
    )
    if name.startswith("stations_"):
        if not all("code_station" in row for row in rows):
            raise ValueError(f"Missing station identifier: {name}")
        label = {
            "stations_meuse.json": "Stations de la Meuse",
            "stations_all_page1.json": "Registre national — page 1",
            "stations_all_page2.json": "Registre national — page 2",
        }[name]
        return dict(base, role="catalogue", expected_content=label, catalogue_locations=len(rows))
    _, _, station, quantity, period = PurePosixPath(name).stem.split("_")
    if params["code_entite"][0] != station or params["grandeur_hydro_elab"][0] != quantity:
        raise ValueError(f"Request and filename disagree: {name}")
    if obj["count"] != len(rows) or obj.get("next"):
        raise ValueError(f"Incomplete observation response: {name}")
    for row in rows:
        if row["code_station"] != station or row["grandeur_hydro_elab"] != quantity:
            raise ValueError(f"Unexpected station or quantity: {name}")
        if (
            not params["date_debut_obs_elab"][0]
            <= row["date_obs_elab"]
            <= params["date_fin_obs_elab"][0]
        ):
            raise ValueError(f"Observation outside requested period: {name}")
    labels = {
        "QmnJ": "Débit moyen journalier",
        "QIXnJ": "Débit maximal journalier",
        "HIXnJ": "Hauteur maximale journalière",
    }
    # Native units from official Hub'Eau documentation; absent from observation rows.
    units = {"QmnJ": "L/s", "QIXnJ": "L/s", "HIXnJ": "mm"}
    return dict(
        base,
        role="observations",
        station=station,
        quantity=quantity,
        period=period,
        expected_content=f"{labels[quantity]} — {station} — {period}",
        observations=len(rows),
        units=units[quantity],
        frequency="daily",
    )


def verify_fr_pagination(verified):
    """Check national register pages, without conflating the Meuse subset with extra stations."""
    objects = {PurePosixPath(r["file"]).name: obj for r, _, _, obj, _ in verified}
    a, b = objects["stations_all_page1.json"], objects["stations_all_page2.json"]
    if a["count"] != b["count"] or len(a["data"]) + len(b["data"]) != a["count"]:
        raise ValueError("French national register pages do not cover the declared count")
    if not a.get("next") or b.get("next") or parse_qs(urlparse(a["next"]).query).get("page") != ["2"]:
        raise ValueError("Unexpected national register pagination")
    ids = [row["code_station"] for obj in (a, b) for row in obj["data"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate station codes across national register pages")
    subset = {row["code_station"] for row in objects["stations_meuse.json"]["data"]}
    if not subset.issubset(ids):
        raise ValueError("Meuse register is not a subset of national register")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def acquire(archive, project_dir=".", country="NL"):
    """Verify the supplied national snapshot, copy identical raw bytes, export inventory and log.

    The original manifest is never rewritten. The provenance log is append-only, with
    a distinct run ID for each invocation.
    """
    if country not in {"NL", "BE", "FR"}:
        raise ValueError(f"Unknown country: {country}")
    archive, project = Path(archive), Path(project_dir)
    readme, records = read_package(archive, country)
    run_id = str(uuid.uuid4())
    archive_hash = sha256(archive.read_bytes())
    verified = []
    # All checks happen before writing any raw file.
    with ZipFile(archive) as z:
        for r in records:
            content, check = verify_file(z, r)
            if not check["integrity_ok"]:
                raise ValueError(f"Integrity check failed: {r['file']}")
            obj = json.loads(content)
            description = obj
            dst = project / "data" / r["file"]
            if dst.exists() and sha256(dst.read_bytes()) != r["sha256"]:
                raise ValueError(f"Refusing to overwrite modified raw file: {dst}")
            verified.append((r, content, check, description, dst))
    if country == "BE":
        register = next(
            obj for r, _, _, obj, _ in verified if r["file"].endswith("/timeseries_list_all.json")
        )
        series_index = {}
        for meta in be_register(register):
            key = str(meta["ts_id"])
            if key in series_index and series_index[key] != meta:
                raise ValueError(f"Conflicting series metadata: {key}")
            series_index[key] = meta
        verified = [
            (r, content, check, describe_be_file(r, obj, series_index), dst)
            for r, content, check, obj, dst in verified
        ]
    elif country == "FR":
        verify_fr_pagination(verified)
        verified = [
            (r, content, check, describe_fr_file(r, obj), dst)
            for r, content, check, obj, dst in verified
        ]
    else:
        verified = [
            (r, content, check, describe_nl_file(r, obj), dst)
            for r, content, check, obj, dst in verified
        ]
    reports = project / "reports" / "acquisition" / country
    reports.mkdir(parents=True, exist_ok=True)
    log = project / "logs" / "provenance.jsonl"
    manifest_path = reports / "source_manifest.jsonl"
    inventory_path = reports / "inventory.csv"
    write_jsonl(manifest_path, records)
    rows = []

    def log_event(operation, inputs, outputs, parameters=None, assumptions=None):
        return append_provenance(
            log, operation, country, inputs, outputs, parameters, assumptions, run_id
        )

    log_event(
        "select_manifest",
        [archive.name, ROOT + "manifest.jsonl", ROOT + "README.md"],
        [str(manifest_path.relative_to(project))],
        {"archive_sha256": archive_hash, "country_filter": f"raw/{country}/", "records": len(records)},
        ["Original package is the reference snapshot; no API request is sent."],
    )
    for r, content, check, description, dst in verified:
        file = r["file"]
        log_event(
            "historical_request",
            [ROOT + "manifest.jsonl"],
            [ROOT + file],
            {"original_manifest_record": r},
            ["Request recorded by the package creator; not executed during this run."],
        )
        log_event(
            "verify_integrity",
            [ROOT + file, ROOT + "manifest.jsonl"],
            [file + "#integrity"],
            check,
            ["SHA-256 and byte size check integrity, not scientific validity."],
        )
        existed = dst.exists()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not existed:
            with dst.open("xb") as f:
                f.write(content)
        if sha256(dst.read_bytes()) != r["sha256"]:
            raise ValueError(f"Raw copy failed: {dst}")
        log_event(
            "materialize_raw",
            [ROOT + file],
            [str(dst.relative_to(project))],
            {"sha256": r["sha256"], "bytes": r["bytes"], "already_present": existed},
            ["Byte-for-byte copy; no cleaning or conversion."],
        )
        rows.append(
            dict(
                country=country,
                source={"NL": "Rijkswaterstaat", "BE": "SPW — KiWIS", "FR": "Hub'Eau"}[country],
                file=file,
                method=r["method"],
                url=r["url"],
                request_body=json.dumps(r["body"], ensure_ascii=False),
                retrieved_at_utc=r["retrieved_at_utc"],
                http_status=r["http_status"],
                **check,
                **description,
            )
        )
    with inventory_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log_event(
        "build_inventory",
        [str(manifest_path.relative_to(project))] + [r["file"] for r in records],
        [str(inventory_path.relative_to(project))],
        {
            "files": len(rows),
            "raw_observations": sum(r["observations"] for r in rows),
            "groups": sum(r["groups"] for r in rows),
            "inventory_sha256": sha256(inventory_path.read_bytes()),
        },
        [
            "Counts include duplicate groups and unavailable measurements; catalogue entries are not observations.",
            "For BE, units and series names come from the original timeseries register."
            if country == "BE"
            else "For NL, units come from AquoMetadata."
            if country == "NL"
            else "For FR, units come from https://www.data.gouv.fr/dataservices/hubeau-hydrometrie; date-only values remain unchanged. National register pages are checked separately from the Meuse subset.",
        ],
    )
    return dict(
        readme=readme,
        records=records,
        inventory=rows,
        run_id=run_id,
        provenance_path=log,
        inventory_path=inventory_path,
        manifest_path=manifest_path,
    )


def combine_inventories(project_dir=".", countries=("NL", "BE", "FR")):
    """Combine only the inventories (never the hydrological observations)."""
    project = Path(project_dir)
    reports = project / "reports" / "acquisition"
    paths = [reports / c / "inventory.csv" for c in countries]
    rows = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    output = reports / "inventory.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    append_provenance(
        project / "logs" / "provenance.jsonl",
        "combine_inventories",
        "ALL",
        [str(p.relative_to(project)) for p in paths],
        [str(output.relative_to(project))],
        {"countries": list(countries), "files": len(rows), "sha256": sha256(output.read_bytes())},
        ["Only metadata inventories are concatenated; no measurement integration."],
        str(uuid.uuid4()),
    )
    return output


def acquire_all(archive, project_dir=".", countries=("NL", "BE", "FR")):
    results = {c: acquire(archive, project_dir, c) for c in countries}
    combine_inventories(project_dir, countries)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="Meuse_data_package.zip")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--country", default="ALL", choices=["NL", "BE", "FR", "ALL"])
    args = parser.parse_args()
    results = (
        acquire_all(args.archive, args.project_dir)
        if args.country == "ALL"
        else {args.country: acquire(args.archive, args.project_dir, args.country)}
    )
    for country, result in results.items():
        print(
            f"{country}: {len(result['inventory'])} files verified; {sum(r['observations'] for r in result['inventory'])} raw observations."
        )
    print(f"Provenance: {Path(args.project_dir) / 'logs/provenance.jsonl'}")
