"""Stage 02: reusable NL profiling functions, native units, no repairs.
Original national notebook cells 9–113 supply the core calculations.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .flatten import (
    be_registers,
    flatten_be,
    flatten_fr,
    flatten_nl,
    fr_registers,
    read_be,
    read_fr,
    read_nl,
)
from .provenance import Provenance

RAW = "data/interim/NL/observations_flat.csv"
SERIES = "data/interim/NL/series_metadata.csv"
REPORT = "reports/profiling/NL/"


def _save(log, operation, inputs, tables, parameters=None, assumptions=()):
    artifacts = [log.save(table, REPORT + name + ".csv") for name, table in tables.items()]
    log.record(
        operation,
        inputs,
        [a["path"] for a in artifacts],
        dict(parameters or {}, artifacts=artifacts),
        assumptions,
    )


def profile_structure(objects, log):
    levels = defaultdict(list)
    for f, obj in objects.items():
        if f.endswith("catalogue.json"):
            continue
        levels["racine"].append(obj)
        for g in obj["WaarnemingenLijst"]:
            levels["groupe"].append(g)
            for k in ("Locatie", "AquoMetadata"):
                levels[k].append(g[k])
            for m in g["MetingenLijst"]:
                levels["mesure"].append(m)
                for k in ("Meetwaarde", "WaarnemingMetadata"):
                    levels[k].append(m[k])
    rows = []
    for level, items in levels.items():
        for k in sorted(set().union(*(o.keys() for o in items))):
            vals = [o[k] for o in items if k in o]
            codes = [v.get("Code") if isinstance(v, dict) else v for v in vals]
            rows.append(
                dict(
                    niveau=level,
                    champ=k,
                    objets=len(items),
                    presents=len(vals),
                    nvt=sum(isinstance(v, str) and v == "NVT" for v in codes),
                    vides=sum(v is None or (isinstance(v, str) and v == "") for v in codes),
                    presence_pct=100 * len(vals) / len(items),
                )
            )
    fields = pd.DataFrame(rows)
    catalogue = objects["raw/NL/catalogue.json"]
    catalogue_counts = pd.DataFrame(
        [{"champ": k, "entrees": len(v)} for k, v in catalogue.items() if isinstance(v, list)]
    )
    _save(
        log,
        "profile_structure",
        list(objects),
        {"field_presence": fields, "catalogue_counts": catalogue_counts},
        {"levels": len(levels)},
        ["NVT is non-applicable; not equivalent to a missing measurement."],
    )
    return fields, catalogue_counts


def profile_columns(raw, log):
    roles = {
        "source_file": "fichier JSON original",
        "source_sha256": "empreinte du fichier",
        "retrieved_at_utc": "date de téléchargement du fichier",
        "source_group": "position du groupe JSON (0-based)",
        "source_row": "position de la mesure dans son groupe (0-based)",
        "station_code": "identifiant station du producteur",
        "station_name": "nom de station",
        "lat_raw": "latitude source",
        "lon_raw": "longitude source",
        "crs_raw": "système de coordonnées source",
        "location_description": "description du lieu",
        "quantity": "code grandeur",
        "unit_raw": "unité de la mesure",
        "datum_raw": "condition/référence AQUO",
        "reference_raw": "référence de l’observation",
        "method": "code méthode",
        "instrument": "code appareil",
        "aggregation": "traitement AQUO",
        "daily_slot": "heure du libellé journalier",
        "frequency": "pas temporel déduit",
        "series_id": "identifiant de série construit",
        "timestamp_raw": "date et heure originales",
        "value_raw": "valeur numérique non modifiée",
        "value_text_raw": "valeur textuelle originale",
        "quality_code_raw": "code qualité de la source",
        "status_raw": "statut de la source",
        "period": "fenêtre de collecte selon le fichier",
        "datetime_utc": "instant converti en UTC",
    }
    assert set(raw.columns) == set(roles)
    result = pd.DataFrame(
        [
            {
                "colonne": k,
                "rôle": roles[k],
                "type": str(raw[k].dtype),
                "distinctes": raw[k].nunique(dropna=True),
                "nulles": int(raw[k].isna().sum()),
                "exemple": str(raw[k].dropna().iloc[0])[:65] if raw[k].notna().any() else "—",
            }
            for k in roles
        ]
    )
    _save(
        log,
        "profile_columns",
        [RAW],
        {"column_profile": result},
        assumptions=["Examples truncated only for reporting."],
    )
    return result


def inspect_values(raw, log):
    raw = raw.copy()
    raw["sentinel_flag"] = raw.value_raw.isin([999999999, 9.99999e37])
    raw["value_eda"] = pd.to_numeric(raw.value_raw, errors="coerce").mask(raw.sentinel_flag)
    raw["negative_flag"] = raw.quantity.eq("Q") & raw.value_eda.lt(0)
    sentinels = (
        raw[raw.sentinel_flag]
        .groupby(["value_raw", "quality_code_raw"])
        .size()
        .rename("n")
        .reset_index()
    )
    quality = (
        raw.groupby(["quality_code_raw", "status_raw"], dropna=False).size().rename("n").reset_index()
    )
    stats = (
        raw.groupby(["quantity", "unit_raw", "period", "frequency", "method", "datum_raw"], dropna=False)
        .agg(
            rows=("value_raw", "size"),
            available=("value_eda", "count"),
            min_raw=("value_raw", "min"),
            max_raw=("value_raw", "max"),
            min_physical=("value_eda", "min"),
            median_physical=("value_eda", "median"),
            max_physical=("value_eda", "max"),
        )
        .reset_index()
    )
    negative = (
        raw[raw.negative_flag]
        .groupby(["station_name", "method", "period"])
        .value_eda.agg(nombre="size", minimum="min", maximum="max")
        .reset_index()
    )
    _save(
        log,
        "profile_values",
        [RAW],
        {
            "sentinels": sentinels,
            "quality_status": quality,
            "native_statistics": stats,
            "negative_discharge": negative,
        },
        {
            "sentinel_values": [999999999, 9.99999e37],
            "sentinels": int(raw.sentinel_flag.sum()),
            "negative_discharge": int(raw.negative_flag.sum()),
        },
        [
            "Sentinels masked only in temporary value_eda; source values unchanged.",
            "Negative discharge is a candidate anomaly, not a confirmed error.",
        ],
    )
    return raw, quality, stats


def inspect_duplicates(raw, series, manifest, objects, log):
    load = objects.__getitem__
    proof_rows = []
    kept_rows = []
    for fichier in manifest.loc[manifest.role == "observations", "file"]:
        groupes = load(fichier)["WaarnemingenLijst"]
        kept = []
        for i, groupe in enumerate(groupes):
            original = next((j for j in kept if groupes[j] == groupe), None)
            if original is None:
                kept.append(i)
                original = i
            else:
                a, b = groupes[original], groupe
                proof_rows.append(
                    dict(
                        source_file=fichier,
                        source_group=i,
                        kept_group=original,
                        n=len(b["MetingenLijst"]),
                        method=b["AquoMetadata"]["WaardeBepalingsMethode"]["Code"],
                        station_equal=a["Locatie"] == b["Locatie"],
                        metadata_equal=a["AquoMetadata"] == b["AquoMetadata"],
                        measurements_equal=a["MetingenLijst"] == b["MetingenLijst"],
                    )
                )
            kept_rows.append(dict(source_file=fichier, source_group=i, kept_group=original))
    proof = pd.DataFrame(proof_rows)
    mapping = pd.DataFrame(kept_rows)
    raw = raw.merge(mapping, on=["source_file", "source_group"], validate="many_to_one")
    copy = raw.source_group.ne(raw.kept_group)
    lineage = raw.loc[
        copy, ["source_file", "source_sha256", "source_group", "source_row", "kept_group"]
    ].copy()
    lineage["kept_source_row"] = lineage.source_row
    lineage["reason"] = "Identical full JSON group in same file — candidate exclusion in stage 03"
    clean = raw.loc[~copy].copy()  # temporary diagnostic view ONLY
    naive = int(clean.duplicated(["station_code", "quantity", "datetime_utc"]).sum())
    conflicts = clean[clean.duplicated(["series_id", "datetime_utc"], keep=False)]
    assert len(lineage) == int(proof.n.sum())
    _save(
        log,
        "inspect_duplicate_groups",
        [RAW, SERIES],
        {
            "duplicate_evidence": proof,
            "duplicate_lineage_candidates": lineage,
            "scientific_key_conflicts": conflicts,
        },
        {
            "raw_rows": len(raw),
            "candidate_copies": len(lineage),
            "diagnostic_view_rows": len(clean),
            "naive_extra_loss": naive,
            "scientific_conflict_rows": len(conflicts),
        },
        [
            "Exact equality of full JSON objects in the same file; retain originals in flattened output.",
            "Temporary view excludes proven copies only to avoid double-counting in diagnostics; actual harmonisation deferred.",
        ],
    )
    return raw, clean, proof, lineage, conflicts


def inspect_missing(clean, log):
    clean = clean.copy()
    coverage_rows = []
    for (sid, period), g in clean.groupby(["series_id", "period"]):
        freq = g.frequency.iloc[0]
        dates = g.datetime_utc
        if freq in ["10min", "daily"]:
            step = {"10min": "10min", "daily": "D"}[freq]
            expected = pd.date_range(dates.min(), dates.max(), freq=step)
            gaps = len(expected.difference(dates))
        else:
            gaps = np.nan  # cadence non vérifiable
        coverage_rows.append(
            dict(
                station=g.station_name.iloc[0],
                quantity=g.quantity.iloc[0],
                method=g.method.iloc[0],
                datum=g.datum_raw.iloc[0],
                frequency=freq,
                slot=g.daily_slot.iloc[0],
                period=period,
                rows=len(g),
                missing_timestamps=gaps,
                missing_values=g.value_eda.isna().sum(),
                missing_pct=100 * g.value_eda.isna().mean(),
            )
        )
    coverage = pd.DataFrame(coverage_rows)
    clean["missing_indicator"] = clean.value_eda.isna()
    mg = clean.groupby(
        ["series_id", "station_code", "method", "datum_raw", "frequency", "period"], as_index=False
    ).agg(n=("missing_indicator", "size"), missing=("missing_indicator", "sum"))
    mg = mg.rename(columns={"station_code": "station", "datum_raw": "datum"})
    mg["missing_pct"] = 100 * mg.missing / mg.n
    missing_runs = []
    for (sid, period), g in clean.groupby(["series_id", "period"]):
        if g.frequency.iloc[0] != "10min":
            continue
        g = g.sort_values("datetime_utc")
        missing = g.missing_indicator
        block = (
            missing.ne(missing.shift()) | g.datetime_utc.diff().ne(pd.Timedelta(minutes=10))
        ).cumsum()
        for _, run in g.loc[missing].groupby(block[missing]):
            missing_runs.append(
                dict(
                    series_id=sid,
                    station=g.station_code.iloc[0],
                    method=g.method.iloc[0],
                    datum=g.datum_raw.iloc[0],
                    period=period,
                    start_utc=run.datetime_utc.min(),
                    end_utc=run.datetime_utc.max(),
                    missing_slots=len(run),
                    slot_duration_hours=len(run) / 6,
                )
            )
    runs = pd.DataFrame(missing_runs)
    _save(
        log,
        "inspect_missingness",
        [RAW, REPORT + "duplicate_lineage_candidates.csv"],
        {"coverage_by_series": coverage, "missing_by_series": mg, "missing_runs": runs},
        {
            "missing_values": int(coverage.missing_values.sum()),
            "missing_timestamps_in_checkable_bounds": int(coverage.missing_timestamps.sum()),
            "max_block_slots": int(runs.missing_slots.max()),
        },
        [
            "Diagnostic view excludes only identical full groups; grid bounded by observed timestamps.",
            "Irregular and snapshot series have no verified grid. Block duration counts slots, not elapsed time between first and last.",
        ],
    )
    return clean, coverage, mg, runs


def inspect_missing_proxy(clean, log):
    proxy_stats = []
    proxy_quartiles = []
    for station, quantity, field, target, proxy in [
        ("maastricht.sintpieter", "Q", "method", "other:F128", "other:F103"),
        ("eijsden.grens", "WATHTE", "datum_raw", "TAW", "NAP"),
    ]:
        sub = clean[
            (clean.station_code == station) & (clean.quantity == quantity) & (clean.frequency == "10min")
        ]
        for period, g in sub.groupby("period"):
            a = g[g[field] == target][["datetime_utc", "value_eda"]].rename(
                columns={"value_eda": "target_value"}
            )
            b = g[g[field] == proxy][["datetime_utc", "value_eda"]].rename(
                columns={"value_eda": "proxy_value"}
            )
            j = a.merge(b, on="datetime_utc", how="left", validate="one_to_one")
            j["missing"] = j.target_value.isna()
            paired = j.dropna(subset=["proxy_value"]).copy()
            for flag, part in paired.groupby("missing"):
                proxy_stats.append(
                    dict(
                        station=station,
                        period=period,
                        target=target,
                        proxy=proxy,
                        proxy_unit="m3/s" if quantity == "Q" else "cm",
                        target_missing=bool(flag),
                        n=len(part),
                        proxy_median=part.proxy_value.median(),
                        proxy_coverage=len(paired) / len(j),
                    )
                )
            paired["quartile"] = pd.qcut(paired.proxy_value, 4, duplicates="drop")
            for q, part in paired.groupby("quartile", observed=True):
                proxy_quartiles.append(
                    dict(
                        station=station,
                        period=period,
                        target=target,
                        proxy=proxy,
                        quartile=str(q),
                        n=len(part),
                        missing=int(part.missing.sum()),
                        missing_pct=100 * part.missing.mean(),
                    )
                )
    ps = pd.DataFrame(proxy_stats)
    pq = pd.DataFrame(proxy_quartiles)

    _save(
        log,
        "analyse_missingness_proxy",
        [RAW, REPORT + "missing_by_series.csv"],
        {"missing_proxy_stats": ps, "missing_proxy_quartiles": pq},
        {"pairs": ["F128/F103", "TAW/NAP"], "quartiles": 4},
        [
            "Association with observed proxy is descriptive; temporal confounding and autocorrelation remain. MCAR/MAR/MNAR not proven."
        ],
    )
    return ps, pq


def summarise(raw, clean, proof, lineage, conflicts, coverage, runs, pq, log):
    naive = int(clean.duplicated(["station_code", "quantity", "datetime_utc"]).sum())
    summary = pd.DataFrame(
        {
            "indicateur": [
                "Observations brutes",
                "Groupes copiés",
                "Observations dans les copies",
                "Vue diagnostique (non exportée comme table nettoyée)",
                "Sentinelles brutes",
                "Valeurs indisponibles (vue diagnostique)",
                "Débits négatifs (vue diagnostique)",
                "Perte supplémentaire avec clé naïve",
                "Conflits série + instant (vue diagnostique)",
                "Trous internes des grilles vérifiables",
                "Observations hors P1/P2",
                "Plus long bloc absent (créneaux de 10 min)",
            ],
            "valeur": [
                len(raw),
                len(proof),
                len(lineage),
                len(clean),
                int(raw.sentinel_flag.sum()),
                int(clean.value_eda.isna().sum()),
                int(clean.negative_flag.sum()),
                naive,
                len(conflicts),
                int(coverage.missing_timestamps.sum()),
                int(raw.period.eq("OTHER").sum()),
                int(runs.missing_slots.max()),
            ],
        }
    )
    examples = pd.DataFrame(
        [
            [
                "Copies techniques",
                f"{len(lineage)} lignes / {len(proof)} groupes",
                "Eijsden Q P1/P2",
                "Égalité JSON complète; décider en harmonisation",
            ],
            [
                "Valeurs sentinelles",
                str(int(clean.value_eda.isna().sum())),
                "Maastricht F128 et Eijsden TAW",
                "Masquer dans EDA uniquement; confirmer les codes",
            ],
            [
                "Débits négatifs",
                str(int(clean.negative_flag.sum())),
                "Maastricht",
                "Vérifier convention et méthode",
            ],
            [
                "Répétitions significatives",
                str(naive) + " pertes potentielles",
                "NAP/TAW, F103/F128, agrégations",
                "Conserver les séries distinctes",
            ],
            [
                "Bloc manquant",
                str(int(runs.missing_slots.max())) + " créneaux",
                "Maastricht F128 P1",
                "Pas d’imputation à ce stade",
            ],
            [
                "Conductivité hors période",
                str(int(raw.period.eq("OTHER").sum())),
                "Borgharen",
                "Pas de série temporelle P1/P2",
            ],
            [
                "Référentiels / fenêtres non confirmés",
                "NAP / TAW ; horaires journaliers distincts",
                "Eijsden",
                "Ne pas convertir les datums ni supposer les fenêtres identiques",
            ],
            [
                "Métadonnées non applicables",
                "NVT et codes vides",
                "AquoMetadata",
                "Distinguer absence et non-applicabilité",
            ],
        ],
        columns=["anomalie_ou_limite", "preuve", "exemple", "suite"],
    )
    _save(
        log,
        "summarise_profiling",
        [
            RAW,
            REPORT + "duplicate_evidence.csv",
            REPORT + "missing_runs.csv",
            REPORT + "missing_proxy_quartiles.csv",
        ],
        {"summary": summary, "anomalies_NL": examples},
        assumptions=["No repair or imputation."],
    )
    return summary, examples


def _run_nl(archive, project_dir=".", country="NL"):
    """Standalone callable for the future project-wide pipeline."""
    if country != "NL":
        raise NotImplementedError("FR and BE profiling will be added later.")
    log = Provenance(project_dir, country)
    manifest, objects = read_nl(archive, log)
    profile_structure(objects, log)
    raw, series = flatten_nl(manifest, objects, log)
    profile_columns(raw, log)
    raw, quality, stats = inspect_values(raw, log)
    raw, clean, proof, lineage, conflicts = inspect_duplicates(raw, series, manifest, objects, log)
    clean, coverage, mg, runs = inspect_missing(clean, log)
    ps, pq = inspect_missing_proxy(clean, log)
    return summarise(raw, clean, proof, lineage, conflicts, coverage, runs, pq, log)


# Belgium — reusable calculations from Belgique_corrige.ipynb, cells 7–52.
BE_RAW = "data/interim/BE/observations_flat.csv"
BE_REPORT = "reports/profiling/BE/"


def _save_be(log, operation, inputs, tables, parameters=None, assumptions=()):
    artifacts = [log.save(t, BE_REPORT + n + ".csv") for n, t in tables.items()]
    log.record(
        operation,
        inputs,
        [a["path"] for a in artifacts],
        dict(parameters or {}, artifacts=artifacts),
        assumptions,
    )


def profile_structure_be(objects, log):
    stations, meta = be_registers(objects)
    entries = [s for f, obj in objects.items() if Path(f).name.startswith("values_") for s in obj]
    rows = []
    for k in sorted(set().union(*(s.keys() for s in entries))):
        vals = [s[k] for s in entries if k in s]
        rows.append(
            dict(
                level="series object (depth 1)",
                field=k,
                total=len(entries),
                present=len(vals),
                empty=sum(v is None or v == "" for v in vals),
            )
        )
    # A positional field can be present while its value is null.
    for i, k in enumerate(["Timestamp", "Value", "Quality Code"]):
        lines = [r for s in entries for r in s["data"]]
        vals = [r[i] for r in lines if len(r) > i]
        rows.append(
            dict(
                level="measurement fields (depth 3)",
                field=k,
                total=len(lines),
                present=len(vals),
                empty=sum(v is None or v == "" for v in vals),
            )
        )
    for name, table in [("station register", stations), ("series register", meta)]:
        for k in table.columns:
            s = table[k]
            empty = s.isna() | s.astype(str).str.strip().eq("")
            rows.append(
                dict(level=name, field=k, total=len(table), present=len(table), empty=int(empty.sum()))
            )
    fields = pd.DataFrame(rows)
    fields["presence_pct"] = 100 * fields.present / fields.total
    _save_be(
        log,
        "profile_structure",
        list(objects),
        {"field_presence": fields},
        {
            "series_objects": len(entries),
            "station_register_rows": len(stations),
            "series_register_rows": len(meta),
        },
        ["Register headers define positional fields. Empty strings and nulls are not absent positions."],
    )
    return fields, stations, meta


def profile_columns_be(df, log):
    roles = {
        "Timestamp": "horodatage original",
        "Value": "mesure native",
        "Quality Code": "code qualité SPW",
        "station": "code station",
        "station_name": "nom station",
        "variable": "Q ou H",
        "time_step": "hour ou day",
        "period": "P1 ou P2",
        "series_id": "identifiant ts_id",
        "source_file": "fichier JSON",
        "source_row": "position dans data (base 0)",
        "unit": "unité du registre",
        "series_name": "nom de série du registre",
    }
    cols = pd.DataFrame(
        [
            dict(
                column=c,
                dtype=str(df[c].dtype),
                meaning=roles[c],
                missing=int(df[c].isna().sum()),
                distinct=int(df[c].nunique()),
            )
            for c in df.columns
        ]
    )
    _save_be(log, "profile_columns", [BE_RAW], {"column_profile": cols})
    return cols


def inspect_values_be(df, log):
    keys = ["station_name", "variable", "unit", "period", "time_step"]
    stats = (
        df.groupby(keys, as_index=False)
        .Value.agg(["size", "count", "min", "median", "max", "mean"])
        .reset_index(drop=True)
    )
    native = (
        df.groupby(["variable", "unit", "time_step"], as_index=False)
        .Value.agg(["size", "count", "min", "median", "max", "mean"])
        .reset_index(drop=True)
    )
    quality = (
        df.assign(missing=df.Value.isna())
        .groupby(["time_step", "Quality Code", "missing"])
        .size()
        .rename("n")
        .reset_index()
    )
    _save_be(
        log,
        "profile_values",
        [BE_RAW],
        {"native_statistics": stats, "native_statistics_by_variable": native, "quality_codes": quality},
        {"missing_values": int(df.Value.isna().sum())},
        [
            "Nulls represented by NaN in pandas; no substitution.",
            "Quality codes are raw; equivalence/meaning of 40 and 80 not confirmed.",
        ],
    )
    return stats, native, quality


def inspect_integrity_be(df, log):
    eda = df.assign(date=pd.to_datetime(df.Timestamp, utc=True, errors="raise"))
    duplicate = eda[eda.duplicated(["series_id", "date"], keep=False)]
    negative = eda[(eda.variable == "Q") & (eda.Value < 0)]
    coverage = []
    runs = []
    for (sid, period), g in eda.groupby(["series_id", "period"]):
        g = g.sort_values("date")
        step = g.time_step.iloc[0]
        freq = "h" if step == "hour" else "D"
        expected = pd.date_range(g.date.min(), g.date.max(), freq=freq)
        missing = g.Value.isna()
        delta = pd.Timedelta(hours=1 if step == "hour" else 24)
        coverage.append(
            dict(
                series_id=sid,
                station=g.station_name.iloc[0],
                period=period,
                time_step=step,
                rows=len(g),
                missing_values=int(missing.sum()),
                missing_timestamps=len(expected.difference(g.date)),
                missing_pct=100 * missing.mean(),
            )
        )
        block = (missing.ne(missing.shift()) | g.date.diff().ne(delta)).cumsum()
        for _, r in g.loc[missing].groupby(block[missing]):
            runs.append(
                dict(
                    series_id=sid,
                    station=g.station_name.iloc[0],
                    period=period,
                    time_step=step,
                    start_utc=r.date.min(),
                    end_utc=r.date.max(),
                    missing_slots=len(r),
                    slot_duration_hours=len(r) * (1 if step == "hour" else 24),
                )
            )
    coverage = pd.DataFrame(coverage)
    runs = pd.DataFrame(runs)
    _save_be(
        log,
        "inspect_integrity_missingness",
        [BE_RAW],
        {
            "coverage_by_series": coverage,
            "missing_runs": runs,
            "duplicate_candidates": duplicate,
            "negative_discharge": negative,
        },
        {
            "duplicate_key_rows": len(duplicate),
            "negative_discharge": len(negative),
            "missing_values": int(df.Value.isna().sum()),
            "internal_gaps": int(coverage.missing_timestamps.sum()),
        },
        [
            "UTC is derived for inspection; raw timestamp retained. Gaps checked only between observed bounds.",
            "Block durations count slots, not elapsed times. Hourly/daily blocks may overlap.",
            "MCAR independent dispersed missingness is implausible for Namur; MAR/MNAR remain hypotheses.",
        ],
    )
    return eda, coverage, runs, duplicate, negative


def inspect_iqr_be(df, log):
    g = df.groupby(["series_id", "period"]).Value
    q1 = g.transform("quantile", 0.25)
    q3 = g.transform("quantile", 0.75)
    iqr = q3 - q1
    flag = (df.Value < q1 - 1.5 * iqr) | (df.Value > q3 + 1.5 * iqr)
    alerts = df.loc[flag].assign(
        q1=q1[flag], q3=q3[flag], lower=(q1 - 1.5 * iqr)[flag], upper=(q3 + 1.5 * iqr)[flag]
    )
    counts = alerts.groupby(["station_name", "period", "time_step"], as_index=False).size()
    _save_be(
        log,
        "inspect_iqr",
        [BE_RAW],
        {"iqr_alerts": alerts, "iqr_counts": counts},
        {"threshold_multiplier": 1.5, "alerts": len(alerts), "group_key": ["series_id", "period"]},
        ["Original notebook IQR rule. Statistical candidates are not confirmed errors."],
    )
    return alerts, counts


def summarise_be(df, fields, coverage, runs, duplicate, negative, alerts, log):
    m = int(df.Value.isna().sum())
    n = len(df)
    summary = pd.DataFrame(
        {
            "indicateur": [
                "Observations brutes",
                "Valeurs disponibles",
                "Valeurs manquantes",
                "Doublons sur série + instant (lignes concernées)",
                "Débits négatifs",
                "Trous internes",
                "Alertes IQR",
                "Alertes horaires",
                "Alertes journalières",
            ],
            "valeur": [
                n,
                n - m,
                m,
                len(duplicate),
                len(negative),
                int(coverage.missing_timestamps.sum()),
                len(alerts),
                int(alerts.time_step.eq("hour").sum()),
                int(alerts.time_step.eq("day").sum()),
            ],
        }
    )
    nam = coverage[(coverage.station == "Namur") & (coverage.period == "P1")]
    am = coverage[coverage.station == "Amay"]
    station_fields = fields[fields.level.eq("station register")].set_index("field")["empty"]
    examples = pd.DataFrame(
        [
            [
                "Absences concentrées",
                f"{int(nam.missing_values.sum())} valeurs absentes à Namur P1 ; {int(am.missing_values.sum())} à Amay",
                "Namur et Amay",
                "Ne pas imputer sans évaluation",
            ],
            [
                "Alertes statistiques IQR",
                str(len(alerts)) + " valeurs",
                "Par série et période",
                "Vérifier le contexte hydrologique",
            ],
            [
                "Qualité non documentée",
                "Codes 40, 80, -1",
                "Registre SPW",
                "Confirmer la signification des codes",
            ],
            [
                "Métadonnées du catalogue incomplètes",
                f"{station_fields['river_name']} cours d’eau vides ; {station_fields['station_latitude']} latitudes et {station_fields['station_longitude']} longitudes vides",
                "station_list.json",
                "Limiter/contrôler le matching",
            ],
            [
                "Agrégations non équivalentes",
                "Horaire et journalier ; Amay : agrégats journaliers présents malgré les absences horaires",
                "Moyennes SPW",
                "Vérifier les fenêtres et la complétude",
            ],
            [
                "Référentiel vertical non confirmé",
                "Hauteur en mètres à Namur",
                "Séries H",
                "Documenter le zéro avant comparaison",
            ],
            [
                "Couverture limitée",
                "Deux périodes, quatre stations, aucune observation de qualité de l’eau",
                "Package BE",
                "Limiter les conclusions",
            ],
        ],
        columns=["anomalie_ou_limite", "preuve", "exemple", "suite"],
    )
    _save_be(
        log,
        "summarise_profiling",
        [
            BE_RAW,
            BE_REPORT + "field_presence.csv",
            BE_REPORT + "missing_runs.csv",
            BE_REPORT + "iqr_alerts.csv",
        ],
        {"summary": summary, "anomalies_BE": examples},
        assumptions=["No repair or imputation."],
    )
    return summary, examples


def _run_be(archive, project_dir):
    log = Provenance(project_dir, "BE")
    manifest, objects = read_be(archive, log)
    fields, _, _ = profile_structure_be(objects, log)
    df, _ = flatten_be(manifest, objects, log)
    profile_columns_be(df, log)
    inspect_values_be(df, log)
    eda, coverage, runs, duplicate, negative = inspect_integrity_be(df, log)
    alerts, counts = inspect_iqr_be(df, log)
    return summarise_be(df, fields, coverage, runs, duplicate, negative, alerts, log)


FR_RAW = "data/interim/FR/observations_flat.csv"
FR_REPORT = "reports/profiling/FR/"
FR_KEYS = ["station_id", "variable", "period"]
FR_BOUNDS = {"P1": ("2021-07-01", "2021-07-31"), "P2": ("2022-07-01", "2022-08-31")}


def _save_fr(log, operation, inputs, tables, parameters=None, assumptions=()):
    artifacts = [log.save(t, FR_REPORT + n + ".csv") for n, t in tables.items()]
    log.record(
        operation,
        inputs,
        [a["path"] for a in artifacts],
        dict(parameters or {}, artifacts=artifacts),
        assumptions,
    )


def profile_structure_fr(objects, log):
    """Presence differs from non-nullness. Include nested geometry paths, not just headers."""
    obs = [o for f, o in objects.items() if "/obs_elab_" in f]
    regs = [o for f, o in objects.items() if "/stations_" in f]

    def walk(obj, prefix="", depth=0):
        out = {}
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            out[path] = (depth + 1, v)
            if isinstance(v, dict):
                out.update(walk(v, path, depth + 1))
        return out

    rows = []
    for label, entries, depth in [
        ("observation response", obs, 0),
        ("register response", regs, 0),
        ("observation data[]", [r for o in obs for r in o["data"]], 2),
        (
            "national register data[]",
            [r for i in (1, 2) for r in objects[f"raw/FR/stations_all_page{i}.json"]["data"]],
            2,
        ),
        ("Meuse register data[]", objects["raw/FR/stations_meuse.json"]["data"], 2),
    ]:
        paths = [walk(e, depth=depth) for e in entries]
        for k in sorted(set().union(*(p.keys() for p in paths))):
            vals = [p[k] for p in paths if k in p]
            values = [v for _, v in vals]
            empty = sum(v is None or v == "" or v == [] or v == {} for v in values)
            placeholders = sum(
                isinstance(v, str) and v.strip().upper() in {"NVT", "N/A", "NULL", "UNKNOWN"}
                for v in values
            )
            rows.append(
                dict(
                    level=label,
                    field=k,
                    depth=vals[0][0],
                    total=len(entries),
                    present=len(vals),
                    empty=empty,
                    placeholder=placeholders,
                    presence_pct=100 * len(vals) / len(entries),
                )
            )
    fields = pd.DataFrame(rows)
    meuse, nat = fr_registers(objects)
    reg = pd.DataFrame(
        [
            {
                "register": "Meuse",
                "entries": len(meuse),
                "unique_station_ids": meuse.code_station.nunique(),
            },
            {
                "register": "National",
                "entries": len(nat),
                "unique_station_ids": nat.code_station.nunique(),
            },
        ]
    )
    _save_fr(
        log,
        "profile_structure",
        list(objects),
        {"field_presence": fields, "register_summary": reg},
        {"overlap_station_ids": len(set(meuse.code_station) & set(nat.code_station))},
        ["Presence counts keys even if null. Nested dictionaries audited; arrays treated as fields."],
    )
    return fields, reg


def profile_columns_fr(df, log):
    cols = pd.DataFrame(
        [
            dict(
                column=c,
                dtype=str(df[c].dtype),
                missing=int(df[c].isna().sum()),
                distinct=df[c].nunique(),
            )
            for c in df
        ]
    )
    _save_fr(log, "profile_columns", [FR_RAW], {"column_profile": cols})
    return cols


def inspect_values_fr(df, log):
    stats = (
        df.groupby(FR_KEYS + ["unit"])
        .value.agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    native = (
        df.groupby(["variable", "period", "unit"])
        .value.agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    quality = (
        df.groupby(
            [
                "station_id",
                "period",
                "quality_code",
                "quality_label",
                "status_code",
                "status_label",
                "method_code",
                "method_label",
            ]
        )
        .size()
        .rename("n")
        .reset_index()
    )
    _save_fr(
        log,
        "profile_values",
        [FR_RAW],
        {
            "native_statistics": stats,
            "native_statistics_by_period": native,
            "quality_status_method": quality,
        },
        assumptions=["Do not pool units or equate status and qualification."],
    )
    return stats, native, quality


def inspect_integrity_fr(df, log):
    eda = df.assign(timestamp=pd.to_datetime(df.timestamp, format="%Y-%m-%d", errors="raise"))
    dup = eda[eda.duplicated(["station_id", "variable", "timestamp"], keep=False)]
    negative = eda[eda.value < 0]
    zero = eda[eda.value == 0]
    rows = []
    for keys, g in eda.groupby(FR_KEYS):
        period = keys[2]
        expected = pd.date_range(*FR_BOUNDS[period], freq="D")
        actual = pd.DatetimeIndex(g.timestamp)
        rows.append(
            dict(
                zip(FR_KEYS, keys),
                rows=len(g),
                expected=len(expected),
                missing_values=int(g.value.isna().sum()),
                missing_dates=len(expected.difference(actual)),
                outside_dates=len(actual.difference(expected)),
            )
        )
    coverage = pd.DataFrame(rows)
    # Same nominal day, not a proof that windows are identical.
    pairs = eda.pivot_table(
        index=["station_id", "period", "timestamp"], columns="variable", values="value", aggfunc="first"
    ).reset_index()
    pairs["max_below_mean"] = pairs.QIXnJ < pairs.QmnJ
    _save_fr(
        log,
        "inspect_integrity_missingness",
        [FR_RAW],
        {
            "coverage_by_series": coverage,
            "duplicate_candidates": dup,
            "negative_values": negative,
            "zero_values": zero,
            "daily_consistency": pairs,
        },
        {
            "missing_values": int(df.value.isna().sum()),
            "missing_dates": int(coverage.missing_dates.sum()),
            "duplicate_key_rows": len(dup),
            "negative_values": len(negative),
            "zero_values": len(zero),
            "max_below_mean": int(pairs.max_below_mean.sum()),
        },
        [
            "Calendar coverage checked against requested P1/P2 bounds, not continuous 2021–2022.",
            "The daily maximum/mean check assumes comparable nominal windows, not yet confirmed.",
            "No MCAR/MAR/MNAR inference when no missing measurements observed.",
        ],
    )
    return eda, coverage, dup, negative, pairs


def inspect_iqr_fr(df, log):
    """Replicate original FR cell 31 (IQR 1.5, Z 3) by station/variable/period."""
    g = df.groupby(FR_KEYS).value
    q1 = g.transform("quantile", 0.25)
    q3 = g.transform("quantile", 0.75)
    spread = q3 - q1
    z = (df.value - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    iqr = (df.value < q1 - 1.5 * spread) | (df.value > q3 + 1.5 * spread)
    zf = z.abs() > 3
    scores = df.assign(
        iqr_flag=iqr, z_flag=zf, z_score=z, lower=q1 - 1.5 * spread, upper=q3 + 1.5 * spread
    )
    alerts = scores[iqr | zf].copy()
    counts = (
        scores.groupby(FR_KEYS).agg(n_iqr=("iqr_flag", "sum"), n_zscore=("z_flag", "sum")).reset_index()
    )
    _save_fr(
        log,
        "inspect_iqr_zscore",
        [FR_RAW],
        {"statistical_scores": scores, "statistical_alerts": alerts, "alert_counts": counts},
        {
            "iqr_k": 1.5,
            "z_threshold": 3,
            "iqr_alerts": int(iqr.sum()),
            "z_alerts": int(zf.sum()),
            "intersection": int((iqr & zf).sum()),
        },
        [
            "Thresholds reproduce original exploratory notebook, not calibrated error probabilities. Serial dependence and flood context limit inference."
        ],
    )
    return alerts, counts


def summarise_fr(df, fields, coverage, dup, negative, pairs, alerts, log):
    summary = pd.DataFrame(
        {
            "indicateur": [
                "Observations brutes",
                "Colonnes aplaties",
                "Valeurs manquantes",
                "Dates manquantes dans P1/P2",
                "Doublons (lignes concernées)",
                "Valeurs négatives",
                "Maximum inférieur à la moyenne (jour nominal)",
                "Alertes IQR",
                "Alertes Z-score",
                "Alertes communes IQR et Z",
            ],
            "valeur": [
                len(df),
                len(df.columns),
                int(df.value.isna().sum()),
                int(coverage.missing_dates.sum()),
                len(dup),
                len(negative),
                int(pairs.max_below_mean.sum()),
                int(alerts.iqr_flag.sum()),
                int(alerts.z_flag.sum()),
                int((alerts.iqr_flag & alerts.z_flag).sum()),
            ],
        }
    )
    nat = fields[fields.level.eq("national register data[]")].set_index("field")["empty"]
    examples = pd.DataFrame(
        [
            [
                "Alertes statistiques",
                f"{int(alerts.iqr_flag.sum())} IQR ; {int(alerts.z_flag.sum())} Z-score",
                "Chooz, crue et sécheresse",
                "Vérifier le contexte, ne pas supprimer les pics",
            ],
            [
                "Qualification douteuse",
                f"{int(df.quality_label.eq('Douteuse').sum())} lignes",
                "Chooz P2, statut validé",
                "Conserver qualification et statut",
            ],
            [
                "Méthode différente",
                f"{int(df.method_label.eq('Reconstituée').sum())} lignes",
                "Stenay P2, pré-validées",
                "Comparer la sensibilité aux méthodes",
            ],
            [
                "Métadonnées de registre incomplètes",
                f"{nat['libelle_cours_eau']} noms de cours d’eau vides ; {nat['altitude_ref_alti_station']} altitudes vides",
                "Registre national",
                "Contrôler le matching et les références",
            ],
            [
                "Résolution temporelle",
                "Date seule, trois agrégats journaliers",
                "QmnJ, QIXnJ, HIXnJ",
                "Ne pas inventer une heure",
            ],
            [
                "Référentiel vertical",
                "Codes 3 et 2 dans le registre Meuse",
                "Stenay, Chooz",
                "Confirmer les repères avant comparaison",
            ],
            [
                "Couverture limitée",
                "2 stations avec mesures sur 23 entrées Meuse ; 93 jours",
                "P1/P2 ; aucune variable chimique",
                "Limiter les conclusions",
            ],
            [
                "Révision des données",
                "date_prod distincte de date_obs_elab",
                "Snapshot 2026",
                "Ne pas assimiler à la publication initiale",
            ],
        ],
        columns=["anomalie_ou_limite", "preuve", "exemple", "suite"],
    )
    _save_fr(
        log,
        "summarise_profiling",
        [FR_RAW, FR_REPORT + "statistical_alerts.csv", FR_REPORT + "field_presence.csv"],
        {"summary": summary, "anomalies_FR": examples},
        assumptions=["No repair, deletion, conversion or imputation."],
    )
    return summary, examples


def _run_fr(archive, project_dir):
    log = Provenance(project_dir, "FR")
    manifest, objects = read_fr(archive, log)
    fields, reg = profile_structure_fr(objects, log)
    df, meuse, national = flatten_fr(manifest, objects, log)
    profile_columns_fr(df, log)
    inspect_values_fr(df, log)
    eda, coverage, dup, negative, pairs = inspect_integrity_fr(df, log)
    alerts, counts = inspect_iqr_fr(eda, log)
    return summarise_fr(df, fields, coverage, dup, negative, pairs, alerts, log)


def run_profiling(archive, project_dir=".", country="NL"):
    """Dispatch to one country; old NL API remains compatible."""
    if country == "NL":
        return _run_nl(archive, project_dir, country)
    if country == "BE":
        return _run_be(archive, project_dir)
    if country == "FR":
        return _run_fr(archive, project_dir)
    raise ValueError(f"Unknown country: {country}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--project-dir", default=".")
    p.add_argument("--country", choices=["NL", "BE", "FR", "all"], default="all")
    args = p.parse_args()
    for country in ["NL", "BE", "FR"] if args.country == "all" else [args.country]:
        summary, _ = run_profiling(args.archive, args.project_dir, country)
        print(country + "\n" + summary.to_string(index=False))
