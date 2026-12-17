"""Schéma commun extrait du notebook 03_harmonisation(1).ipynb."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

FILES = {
    "BE": "belgique_clean",
    "FR": "france_hydrological_data",
    "NL": "meuse_NL_harmonized",
}

FR_VARIABLES = {
    "HIXnJ": ("water_level", "max"),
    "QIXnJ": ("discharge", "max"),
    "QmnJ": ("discharge", "mean"),
}

RENAMES = {
    "BE": {"station": "station_id_source", "series_id": "series_id_source", "status": "status_source"},
    "FR": {
        "station_id": "station_id_source",
        "frequency": "time_step",
        "river_label": "river_name",
        "timestamp": "observation_date",
        "status_label": "status_source",
        "method_label": "method",
        "original_file": "source_file",
    },
    "NL": {
        "station_id": "station_id_source",
        "series_id": "series_id_source",
        "frequency": "time_step",
        "statistic": "aggregation",
        "datetime_utc": "timestamp",
        "interval_definition": "interval_reference",
        "vertical_datum": "height_reference",
        "quality_code_raw": "quality_code",
        "quality_flag": "status_source",
        "lat": "latitude",
        "lon": "longitude",
    },
}

SCHEMA = {
    "station_id": "string",
    "station_id_source": "string",
    "station_name": "string",
    "country": "string",
    "source": "string",
    "series_id": "string",
    "series_id_source": "string",
    "physical_station_id": "string",
    "variable": "string",
    "variable_source": "string",
    "aggregation": "string",
    "time_step": "string",
    "timestamp": "datetime64[ns, UTC]",
    "observation_date": "string",
    "time_precision": "string",
    "timestamp_raw": "string",
    "interval_reference": "string",
    "period": "string",
    "value": "Float64",
    "unit": "string",
    "target_unit": "string",
    "conversion_factor": "Float64",
    "value_raw": "Float64",
    "unit_raw": "string",
    "height_reference": "string",
    "status": "string",
    "status_source": "string",
    "quality_code": "string",
    "quality_label": "string",
    "status_code": "string",
    "method_code": "string",
    "method": "string",
    "instrument": "string",
    "latitude": "Float64",
    "longitude": "Float64",
    "river_km": "Float64",
    "river_name": "string",
    "river_branch": "string",
    "source_file": "string",
    "source_sha256": "string",
    "source_group": "Int64",
    "source_row": "Int64",
    "input_file": "string",
    "input_row": "Int64",
    "retrieved_at_utc": "datetime64[ns, UTC]",
}

TARGET = {"discharge": "m3/s", "water_level": "m", "conductivity": "mS/m"}

FACTORS = {
    ("discharge", "m3/s"): 1.0,
    ("discharge", "L/s"): 0.001,
    ("water_level", "m"): 1.0,
    ("water_level", "mm"): 0.001,
    ("water_level", "cm"): 0.01,
    ("conductivity", "mS/m"): 1.0,
}

QUALITY = {
    "VALID": "Mesure considérée valide",
    "SUSPECT": "Mesure suspecte ou provisoire",
    "MISSING": "Mesure manquante",
    "UNKNOWN": "Qualité non confirmée",
}


def resolve_inputs(root, selected=None):
    """Find one CSV per country, using the uploaded names if supplied."""
    root = Path(root)
    candidates = (
        [root / name for name in selected]
        if selected is not None
        else [
            p
            for folder in (root, root / "data/01-raw", root / "data/input", root / "data/raw")
            for p in folder.glob("*.csv")
        ]
    )
    paths = {}
    for country, prefix in FILES.items():
        matches = [p for p in candidates if p.name.startswith(prefix) and p.suffix.lower() == ".csv"]
        if len(matches) != 1:
            raise ValueError(f"{country}: sélectionner exactement un CSV commençant par {prefix}.")
        paths[country] = matches[0]
    return paths


def read_input(path):
    """Read codes as text first so identifiers and leading zeros are safe."""
    return pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])


def describe_measurements(out, raw, country):
    """Separate the measured quantity, statistic and time precision."""
    if country == "FR":
        out["variable"] = raw["variable"].map({k: v[0] for k, v in FR_VARIABLES.items()})
        out["aggregation"] = raw["variable"].map({k: v[1] for k, v in FR_VARIABLES.items()})
        out["timestamp_raw"] = raw["timestamp"]
        out["timestamp"] = pd.NaT  # A date alone does not determine a UTC hour.
        out["time_precision"] = "date"
    elif country == "BE":
        out["observation_date"] = raw["timestamp_raw"].str[:10]
        out["time_precision"] = "timestamp"
    return out


def define_units(out):
    """Validate the supplied value and associate the factor with its raw unit."""
    out["target_unit"] = out["variable"].map(TARGET)
    for raw_col, supplied_col in [("value_raw", "value"), ("unit_raw", "unit")]:
        if raw_col not in out:
            out[raw_col] = out[supplied_col]
    for unit_col, factor_col in [("unit_raw", "conversion_factor"), ("unit", "_input_factor")]:
        out[factor_col] = [FACTORS.get((v, u), pd.NA) for v, u in zip(out["variable"], out[unit_col])]
        if out[factor_col].isna().any():
            bad = out.loc[out[factor_col].isna(), ["variable", unit_col]].drop_duplicates()
            raise ValueError(f"Unsupported variable/unit: {bad.to_dict('records')}")
    # The NL inputs already contain converted values. The input factor applies
    # to that supplied value, while conversion_factor always applies to value_raw.
    out["value"] = pd.to_numeric(out["value"]).astype("Float64") * out.pop("_input_factor")
    out["unit"] = out["target_unit"]
    return out


def define_quality(out, country):
    """Preserve uncertainty and never promote undocumented codes to VALID."""
    flags = out["status_source"].str.strip().str.upper()
    if country == "FR":
        out["status"] = flags.map({"DONNÉE VALIDÉE": "VALID", "DONNÉE PRÉ-VALIDÉE": "SUSPECT"}).fillna(
            "UNKNOWN"
        )
        out.loc[out["quality_label"].eq("Douteuse") | out["method"].eq("Reconstituée"), "status"] = (
            "SUSPECT"
        )
    elif country == "NL":
        out["status"] = flags.map(
            {"VALID": "VALID", "SUSPECT": "SUSPECT", "PROVISIONAL": "SUSPECT", "MISSING": "MISSING"}
        ).fillna("UNKNOWN")
    else:
        missing = flags.eq("MISSING") | out["quality_code"].eq("-1")
        out["status"] = pd.Series("UNKNOWN", index=out.index).mask(missing.fillna(False), "MISSING")
    out.loc[out["value"].isna(), "status"] = "MISSING"
    out.loc[out["status"].eq("MISSING"), "value"] = pd.NA
    return out


def define_identifiers(out, country):
    """Namespace source identifiers, without matching physical gauges."""
    out["station_id"] = country + ":" + out["station_id_source"]
    if country == "FR":
        out["series_id"] = out["station_id"] + "|" + out["variable_source"] + "|" + out["time_step"]
    else:
        out["series_id"] = country + ":" + out["series_id_source"]
    return out


def rename_columns(raw, country):
    """Copy existing information into the new column names."""
    renamed = raw.rename(columns=RENAMES[country])
    out = renamed[[c for c in renamed if c in SCHEMA]].copy()
    out["variable_source"] = raw["variable"]
    out["country"] = country
    # Harmoniser le nom de la rivière sans modifier river_branch.
    if country == "FR" and "river_name" in out:
        out["river_name"] = out["river_name"].str.strip().replace({"La Meuse": "Meuse"})
    elif country == "BE":
        out["river_name"] = out["river_branch"].map(
            {
                "Basse Meuse": "Meuse",
                "Meuse moyenne": "Meuse",
                "Haute Meuse (aval Dinant)": "Meuse",
                "Haute Meuse (amont Dinant)": "Meuse",
            }
        )
    elif country == "NL":
        # Hypothèse : ces stations du fichier meuse_NL_harmonized sont sur la Meuse.
        inferred = out["station_id_source"].map(
            {
                "rws:eijsden.grens": "Meuse",
                "rws:maastricht.sintpieter": "Meuse",
                "rws:borgharen.boven": "Meuse",
            }
        )
        if "river_name" in out:
            out["river_name"] = out["river_name"].fillna(inferred)
        else:
            out["river_name"] = inferred
    return out


def describe_references(out):
    """Keep known vertical datums; do not guess absent reference metadata."""
    for col in ["interval_reference", "height_reference"]:
        if col not in out:
            out[col] = "unknown"
        out[col] = out[col].fillna("unknown")
    out.loc[out["variable"].ne("water_level"), "height_reference"] = "not_applicable"
    return out


def add_input_trace(out, path):
    """Trace every output row to its input CSV and zero-based row number."""
    out["input_file"] = Path(path).name
    out["input_row"] = out.index
    return out


def apply_types(out):
    """Add absent optional columns, enforce types, and use one column order."""
    for col, dtype in SCHEMA.items():
        if col not in out:
            out[col] = pd.NA
        if dtype == "datetime64[ns, UTC]":
            out[col] = pd.to_datetime(out[col], format="mixed", utc=True, errors="raise")
        elif dtype in ("Float64", "Int64"):
            out[col] = pd.to_numeric(out[col], errors="raise").astype(dtype)
        else:
            out[col] = out[col].astype(dtype)
    return out[list(SCHEMA)]


def verify_result(raw, out):
    """Check structure, values after conversion and Belgian metadata."""
    assert len(out) == len(raw), "Row count changed"
    assert list(out.columns) == list(SCHEMA), "Schema mismatch"
    assert out["station_id"].notna().all() and out["series_id"].notna().all()
    assert out["variable"].notna().all() and out["target_unit"].notna().all()
    assert out["status"].isin(QUALITY).all()
    expected = (out["value_raw"] * out["conversion_factor"]).where(out["status"].ne("MISSING"))
    pd.testing.assert_series_equal(
        out["value"], expected, check_names=False, check_exact=False, rtol=1e-9, atol=1e-9
    )
    assert out["unit"].eq(out["target_unit"]).all()
    if out["country"].eq("FR").all() and "river_label" in raw:
        expected_river = raw["river_label"].str.strip().replace({"La Meuse": "Meuse"})
        pd.testing.assert_series_equal(out["river_name"], expected_river, check_names=False)
    if "river_branch" in raw:
        pd.testing.assert_series_equal(out["river_branch"], raw["river_branch"], check_names=False)
    if out["country"].eq("BE").all():
        for col in [
            "latitude",
            "longitude",
            "river_name",
            "river_branch",
            "source_sha256",
            "retrieved_at_utc",
            "height_reference",
            "interval_reference",
        ]:
            assert out[col].notna().all(), f"Utiliser le CSV belge enrichi : {col} absent"
        assert out["conversion_factor"].eq(1).all(), "Belgian units must be unchanged"


def standardise_schema(path, country, provenance_path=None):
    """Run Task 2 for one country; the notebook calls this reusable function."""
    raw = read_input(path)
    country_codes = raw["country"].str.strip().str.upper().replace({"FRANCE": "FR"})
    if not country_codes.eq(country).fillna(False).all():
        raise ValueError(f"{path}: unexpected country for {country}")
    out = rename_columns(raw, country)
    out = describe_measurements(out, raw, country)
    out = describe_references(out)
    out = define_units(out)
    out = define_quality(out, country)
    out = define_identifiers(out, country)
    out = add_input_trace(out, path)
    out = apply_types(out)
    verify_result(raw, out)
    if provenance_path is not None:
        record_steps(provenance_path, country, path, raw, out)
    return out


def append_provenance(path, record):
    """Write a single JSON record for one operation."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), **record}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_operation(log, country, path, operation, inputs, outputs, parameters, assumptions):
    """Use the teacher's required provenance fields consistently."""
    append_provenance(
        log,
        {
            "stage": "task2",
            "country": country,
            "operation": operation,
            "source_csv": Path(path).name,
            "inputs": inputs,
            "outputs": outputs,
            "parameters": parameters,
            "assumptions": assumptions,
        },
    )


def source_records(country, path, raw, out):
    return [
        (
            "read_input",
            [Path(path).name],
            ["raw"],
            {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "rows": len(raw)},
            ["CSV is a previous notebook output; not a new provider request."],
        ),
        (
            "rename_columns",
            ["raw"],
            ["named_columns"],
            RENAMES[country],
            [
                "Copy matching metadata; country codes are BE, FR, NL.",
                "FR: river_label La Meuse normalized to Meuse; BE: four Meuse branch labels mapped to Meuse; original river_branch retained.",
                "NL: Meuse inferred for three known station IDs from the Meuse dataset scope; not a river label supplied by the CSV.",
            ],
        ),
        (
            "describe_measurements",
            ["named_columns"],
            ["measurement_metadata"],
            {"french_codes": FR_VARIABLES if country == "FR" else {}},
            ["French dates have no confirmed UTC hour; existing BE/NL timestamps retained."],
        ),
    ]


def metadata_records(country, path, raw, out):
    return [
        (
            "describe_references",
            ["measurement_metadata"],
            ["reference_metadata"],
            {},
            ["Unknown intervals and height references remain unknown; NAP and TAW stay distinct."],
        ),
        (
            "define_units",
            ["reference_metadata"],
            ["unit_metadata"],
            TARGET,
            [
                "The recorded factor converts unit_raw to the target; already converted NL values are not converted twice."
            ],
        ),
        (
            "define_quality",
            ["unit_metadata"],
            ["quality_metadata"],
            {"vocabulary": QUALITY},
            [
                "BE 40/80 unconfirmed; retain source flag. FR and NL provisional/suspect grouped as SUSPECT; unknown NL flags remain UNKNOWN; original flags retained."
            ],
        ),
        (
            "define_identifiers",
            ["quality_metadata"],
            ["identified_rows"],
            {"country_prefix": country},
            ["FR series key uses station, source variable and frequency; no physical matching."],
        ),
    ]


def result_records(country, path, raw, out):
    return [
        (
            "add_input_trace",
            ["identified_rows"],
            ["traceable_rows"],
            {},
            ["CSV row index is zero-based; source provenance retained when supplied."],
        ),
        (
            "apply_types",
            ["traceable_rows"],
            [country + "_standard"],
            {"schema": SCHEMA, "rows": len(out), "columns": len(out.columns)},
            ["Absent metadata is nullable; no fabricated measurement values."],
        ),
        (
            "verify_result",
            ["raw", country + "_standard"],
            ["validation_checks"],
            {
                "rows_preserved": True,
                "conversion_verified": True,
                "target_units_verified": True,
                "missing_values": int(out["value"].isna().sum()),
            },
            ["Task 2 verifies structure, not physical validity of every observation."],
        ),
    ]


def record_steps(log, country, path, raw, out):
    if log is None:
        return
    steps = source_records(country, path, raw, out)
    steps += metadata_records(country, path, raw, out)
    steps += result_records(country, path, raw, out)
    for operation, inputs, outputs, parameters, assumptions in steps:
        record_operation(log, country, path, operation, inputs, outputs, parameters, assumptions)


def run_schema(inputs, root, provenance_path):
    """Write national standardised CSVs; journal for this execution only."""
    standardised = Path(root) / "data/interim/standardised"
    standardised.mkdir(parents=True, exist_ok=True)
    log = Path(provenance_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        raise FileExistsError(f"Journal de run déjà présent : {log}")
    outputs = {}
    for country, source in inputs.items():
        data = standardise_schema(source, country, provenance_path=log)
        target = standardised / f"{country}_standardised.csv"
        data.to_csv(target, index=False, lineterminator="\n")
        record_operation(
            log,
            country,
            source,
            "write_csv",
            [country + "_standard"],
            [target.name],
            {"rows": len(data)},
            [],
        )
        outputs[country] = target
    return outputs
