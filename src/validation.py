import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    display = print

ROOT = Path.cwd()
MATCHING = ROOT / "data/04-matched"
VALIDATION = ROOT / "data/05-validation"
IMPUTATION = ROOT / "data/06-Final"
QUESTIONS = ROOT / "data/07-questions"
LOGS = ROOT / "logs"


def read_measurements(path):
    """Lire les mesures sans perdre les codes et les valeurs originales."""
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"row_id", "station_id", "station_name", "variable", "time_step", "period", "value"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    data["value_num"] = pd.to_numeric(data["value"].replace({"": np.nan}), errors="coerce")
    data["time_utc"] = pd.to_datetime(
        data.get("time_utc", data.get("timestamp", "")), format="mixed", errors="coerce", utc=True
    )
    return data


def write_provenance(operation, inputs, outputs, parameters, assumptions, run_id=None):
    """Ajouter une trace JSONL au journal commun du projet."""

    def relative_path(path):
        path = Path(path)
        try:
            return path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def file_info(path):
        path = Path(path)
        with path.open("rb") as handle:
            fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        return {"file": path.name, "sha256": fingerprint}

    record = {
        "event_id": str(uuid.uuid4()),
        "run_id": run_id or str(uuid.uuid4()),
        "stage": "05_validation",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "country": "BE|FR|NL",
        "operation": operation,
        "inputs": [relative_path(p) for p in inputs],
        "outputs": [relative_path(p) for p in outputs],
        "parameters": parameters,
        "assumptions": assumptions,
        "source_csv": file_info(inputs[0]),
        "record_origin": "pipeline",
        "output_files": [file_info(p) for p in outputs],
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    journal = LOGS / "provenance.jsonl"
    with journal.open("a+", encoding="utf-8") as handle:
        handle.seek(0)
        existing = handle.read()
        if existing and not existing.endswith("\n"):
            handle.write("\n")
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_stage(input_path=None):
    for folder in (VALIDATION, IMPUTATION, QUESTIONS, LOGS):
        folder.mkdir(parents=True, exist_ok=True)

    if input_path is None:
        source = MATCHING / "measurements_station_matched.csv"
        # Si le fichier n'est pas dans le dossier cible, on regarde s'il est à la racine
        if not source.exists():
            fallback = ROOT / "measurements_station_matched.csv"
            if fallback.exists():
                source = fallback
            else:
                raise FileNotFoundError(
                    f"Fichier absent : {source} (et introuvable à la racine {fallback})"
                )

    else:
        source = Path(input_path)

    df = read_measurements(source)
    return source, df


VIOLATION_COLUMNS = [
    "row_id",
    "station_id",
    "station_name",
    "time_utc",
    "period",
    "rule_family",
    "rule",
    "observed_value",
    "reference_value",
    "decision",
    "reason",
]


def violation_rows(data, mask, family, rule, reference=""):
    """Transformer un masque vrai/faux en tableau de violations lisible."""
    mask = pd.Series(mask, index=data.index).fillna(False).astype(bool)
    if not mask.any():
        return pd.DataFrame(columns=VIOLATION_COLUMNS)
    return pd.DataFrame(
        {
            "row_id": data.loc[mask, "row_id"].astype(str),
            "station_id": data.loc[mask, "station_id"].astype(str),
            "station_name": data.loc[mask, "station_name"].astype(str),
            "time_utc": data.loc[mask, "time_utc"].astype(str),
            "period": data.loc[mask, "period"].astype(str),
            "rule_family": family,
            "rule": rule,
            "observed_value": data.loc[mask, "value"].astype(str),
            "reference_value": reference,
            "decision": "review",
            "reason": "Violation à examiner avant toute modification.",
        }
    )[VIOLATION_COLUMNS]


def validate_values(data):
    """Contrôler les valeurs, les unités, les coordonnées et les identifiants."""
    checks = []
    non_empty = data["value"].astype(str).str.strip().ne("")
    checks.append(
        violation_rows(data, non_empty & data["value_num"].isna(), "value_domain", "value_numeric")
    )
    discharge = data["variable"].eq("discharge") & data["value_num"].notna()
    checks.append(
        violation_rows(
            data, discharge & data["value_num"].lt(0), "value_domain", "discharge_non_negative"
        )
    )
    expected = {"discharge": "m3/s", "water_level": "m", "conductivity": "mS/m"}
    bad_unit = pd.Series(False, index=data.index)
    for variable, unit in expected.items():
        bad_unit |= data["variable"].eq(variable) & data["value_num"].notna() & data["unit"].ne(unit)
    checks.append(violation_rows(data, bad_unit, "value_domain", "unit_common_model"))
    lat = pd.to_numeric(data.get("latitude", ""), errors="coerce")
    lon = pd.to_numeric(data.get("longitude", ""), errors="coerce")
    checks.append(
        violation_rows(
            data,
            (lat.notna() & ~lat.between(-90, 90)) | (lon.notna() & ~lon.between(-180, 180)),
            "metadata",
            "coordinates_valid",
        )
    )
    checks.append(
        violation_rows(
            data, data["station_id"].astype(str).str.strip().eq(""), "metadata", "station_id_present"
        )
    )
    return pd.concat(checks, ignore_index=True)


def validate_metadata(data):
    """Signaler un identifiant portant plusieurs noms ou coordonnées."""
    rows = []
    for station, group in data.groupby("station_id", dropna=False):
        names = sorted({x.strip() for x in group["station_name"].astype(str) if x.strip()})
        lats = sorted(
            {
                x.strip()
                for x in group.get("latitude", pd.Series(index=group.index)).astype(str)
                if x.strip()
            }
        )
        lons = sorted(
            {
                x.strip()
                for x in group.get("longitude", pd.Series(index=group.index)).astype(str)
                if x.strip()
            }
        )
        if len(names) > 1 or len(lats) > 1 or len(lons) > 1:
            rows.append(
                {
                    "row_id": str(group.iloc[0].row_id),
                    "station_id": str(station),
                    "station_name": " | ".join(names),
                    "time_utc": "",
                    "period": "",
                    "rule_family": "metadata",
                    "rule": "station_metadata_consistent",
                    "observed_value": f"names={names}; lat={lats}; lon={lons}",
                    "reference_value": "une fiche stable",
                    "decision": "review",
                    "reason": "Métadonnées contradictoires pour un même code.",
                }
            )
    return pd.DataFrame(rows, columns=VIOLATION_COLUMNS)


def build_daily_hourly_comparison(data):
    """Compare les moyennes par jour fournisseur; contrôle la grille horaire belge."""
    work = data[
        data.variable.eq("discharge")
        & data.aggregation.eq("mean")
        & data.unit.eq("m3/s")
        & data.in_study_period.str.lower().eq("true")
    ].copy()
    work["comparison_date"] = pd.to_datetime(work.observation_date, errors="coerce").dt.date
    work = work.dropna(subset=["comparison_date"])
    keys = ["station_id", "period", "comparison_date"]
    daily = work[work.time_step.eq("daily") & work.country.eq("BE")]
    hourly = work[work.time_step.eq("hourly") & work.country.eq("BE")]
    rows = []
    for key, day in daily.groupby(keys):
        station, period, date = key
        h = hourly[
            (hourly.station_id == station) & (hourly.period == period) & (hourly.comparison_date == date)
        ]
        if h.empty:
            continue
        # Les périodes P1/P2 sont estivales; grille locale Europe/Brussels,
        # avec conversion UTC. Le sens exact des intervalles reste inconnu.
        start = pd.Timestamp(date).tz_localize("Europe/Brussels")
        end = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize("Europe/Brussels")
        expected = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
        valid = h[h.value_num.notna() & h.value_num.ge(0)]
        times = pd.DatetimeIndex(valid.time_utc.dropna())
        missing = len(expected.difference(times))
        unexpected = len(times.difference(expected))
        duplicate = int(times.duplicated().sum())
        complete = (
            len(h) == len(expected)
            and len(valid) == len(expected)
            and missing == 0
            and unexpected == 0
            and duplicate == 0
            and h.series_id.nunique() == 1
            and len(times) == len(valid)
        )
        daily_ok = len(day) == 1 and day.value_num.notna().all() and day.value_num.ge(0).all()
        dv = float(day.value_num.iloc[0]) if daily_ok else np.nan
        hv = float(valid.value_num.mean())
        diff = dv - hv
        tol = max(1.0, abs(dv) * 0.10) if daily_ok else np.nan
        comparable = bool(complete and daily_ok)
        within = bool(abs(diff) <= tol) if comparable else None
        decision = (
            "pass"
            if within is True
            else ("unresolved_anomaly" if comparable else "not_evaluated_incomplete")
        )
        reason = (
            "Écart dans la tolérance exploratoire; fenêtres exactes non confirmées."
            if within is True
            else "Écart hors tolérance; séries distinctes et fenêtres exactes non confirmées; cause non établie."
            if comparable
            else "Grille horaire incomplète, non unique ou moyenne journalière indisponible; comparaison non évaluée."
        )
        rows.append(
            dict(zip(keys, key))
            | {
                "daily_value_m3_s": dv,
                "daily_series_id": "|".join(sorted(day.series_id.unique())),
                "daily_aggregation": "mean",
                "hourly_mean_m3_s": hv,
                "hourly_series_id": "|".join(sorted(h.series_id.unique())),
                "hourly_aggregation": "mean",
                "hourly_count": len(valid),
                "hourly_total_rows": len(h),
                "expected_hourly_count": len(expected),
                "missing_hourly_slots": missing,
                "unexpected_hourly_slots": unexpected,
                "duplicate_hourly_slots": duplicate,
                "comparable": comparable,
                "difference_m3_s": diff,
                "tolerance_m3_s": tol,
                "within_tolerance": within,
                "decision": decision,
                "reason": reason,
            }
        )
    return pd.DataFrame(
        rows,
        columns=keys
        + [
            "daily_value_m3_s",
            "daily_series_id",
            "daily_aggregation",
            "hourly_mean_m3_s",
            "hourly_series_id",
            "hourly_aggregation",
            "hourly_count",
            "hourly_total_rows",
            "expected_hourly_count",
            "missing_hourly_slots",
            "unexpected_hourly_slots",
            "duplicate_hourly_slots",
            "comparable",
            "difference_m3_s",
            "tolerance_m3_s",
            "within_tolerance",
            "decision",
            "reason",
        ],
    )


def validate_daily_hourly(data):
    """Signaler seulement les différences après le bon alignement de date et de période."""
    joined = build_daily_hourly_comparison(data)
    bad = (
        joined[joined["comparable"] & joined["within_tolerance"].eq(False)].copy()
        if not joined.empty
        else joined
    )
    if bad.empty:
        return pd.DataFrame(columns=VIOLATION_COLUMNS)
    return pd.DataFrame(
        {
            "row_id": "daily/hourly:"
            + bad["station_id"].astype(str)
            + ":"
            + bad["period"].astype(str)
            + ":"
            + bad["comparison_date"].astype(str),
            "station_id": bad["station_id"].astype(str),
            "station_name": "",
            "time_utc": bad["comparison_date"].astype(str),
            "period": bad["period"].astype(str),
            "rule_family": "aggregate_consistency",
            "rule": "daily_mean_matches_hourly_mean",
            "observed_value": bad["daily_value_m3_s"].astype(str),
            "reference_value": bad["hourly_mean_m3_s"].astype(str),
            "decision": bad["decision"].astype(str),
            "reason": bad["reason"].astype(str),
        }
    )[VIOLATION_COLUMNS]


# Contrôles de cohérence : aucune réparation automatique des alertes.
RIVER_ORDER = [
    ("FR:B315002001", "Stenay"),
    ("FR:B720000002", "Chooz FR"),
    ("BE:8702", "Chooz BE"),
    ("BE:8001", "Namur"),
    ("BE:7132", "Amay"),
    ("BE:5451", "Visé"),
    ("NL:rws:eijsden.grens", "Eijsden"),
    ("NL:rws:maastricht.sintpieter", "Maastricht Sint Pieter"),
]
FLOW_LINKS = [(0, 1), (2, 4), (4, 5), (5, 6), (6, 7)]
RANGE_IQR_FACTOR = 3.0
MATCH_ABS_TOL = 2.0
MATCH_REL_TOL = 0.10


def _valid_work(data):
    work = data.copy()
    work["date"] = pd.to_datetime(work["observation_date"], errors="coerce").dt.normalize()
    return work[
        work["in_study_period"].str.lower().eq("true")
        & work.value_num.notna()
        & ~(work.variable.eq("discharge") & work.value_num.lt(0))
    ].copy()


def _comparison_violation(table, mask, family, rule, observed, reference, reason):
    bad = table.loc[mask].copy()
    if bad.empty:
        return pd.DataFrame(columns=VIOLATION_COLUMNS)
    return pd.DataFrame(
        {
            "row_id": bad["comparison_id"],
            "station_id": bad["station_id"],
            "station_name": bad.get("station_name", ""),
            "time_utc": bad.get("date", "").astype(str) if "date" in bad else "",
            "period": bad.get("period", ""),
            "rule_family": family,
            "rule": rule,
            "observed_value": bad[observed].astype(str),
            "reference_value": bad[reference].astype(str),
            "decision": "review",
            "reason": reason,
        }
    )[VIOLATION_COLUMNS]


def validate_plausible_ranges(data):
    """Empirical screening bounds per station and series; not physical design limits."""
    work = _valid_work(data)
    keys = [
        "station_id",
        "series_id",
        "variable",
        "unit",
        "height_reference",
        "time_step",
        "aggregation",
        "period",
    ]
    ranges = (
        work.groupby(keys, dropna=False)
        .value_num.agg(
            n="size",
            minimum="min",
            maximum="max",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
        )
        .reset_index()
    )
    iqr = ranges.q3 - ranges.q1
    ranges["lower"] = ranges.q1 - RANGE_IQR_FACTOR * iqr
    ranges["upper"] = ranges.q3 + RANGE_IQR_FACTOR * iqr
    ranges.loc[ranges.variable.eq("discharge"), "lower"] = ranges.loc[
        ranges.variable.eq("discharge"), "lower"
    ].clip(lower=0)
    ranges["evaluable"] = ranges.n.ge(20) & iqr.gt(0)
    ranges.loc[~ranges.evaluable, ["lower", "upper"]] = np.nan
    ranges["method"] = "separate P1/P2; Q1-3*IQR to Q3+3*IQR; screening only; n>=20 and IQR>0"
    joined = work.merge(
        ranges[keys + ["lower", "upper", "evaluable"]], on=keys, how="left", validate="many_to_one"
    )
    mask = joined.evaluable & ~joined.value_num.between(joined.lower, joined.upper)
    v = violation_rows(joined, mask, "value_domain", "station_empirical_range")
    v["reference_value"] = (
        joined.loc[mask, "lower"].round(6).astype(str)
        + " to "
        + joined.loc[mask, "upper"].round(6).astype(str)
    ).to_numpy()
    v["reason"] = (
        "Seuil empirique 3 IQR; une crue ou une sécheresse réelle peut dépasser ce seuil; aucune réparation."
    )
    return v, ranges, int(joined.evaluable.sum())


def _daily(data):
    return (
        _valid_work(data)
        .query("variable == 'discharge' and time_step == 'daily' and unit == 'm3/s'")
        .dropna(subset=["date"])
    )


def validate_daily_max_mean(data):
    work = _daily(data)
    keys = ["station_id", "period", "date"]
    work = work[work.country.eq("FR")]
    a = work[work.aggregation.eq("max")][keys + ["value_num", "series_id", "row_id"]].rename(
        columns={"value_num": "daily_max", "series_id": "max_series", "row_id": "max_row_id"}
    )
    b = work[work.aggregation.eq("mean")][keys + ["value_num", "series_id", "row_id"]].rename(
        columns={"value_num": "daily_mean", "series_id": "mean_series", "row_id": "mean_row_id"}
    )
    t = a.merge(b, on=keys, validate="one_to_one")
    t["comparison_id"] = "daily_max_mean:" + t.max_row_id
    t["within_rule"] = t.daily_max.ge(t.daily_mean)
    t["window_assumption"] = "same French provider day label; exact UTC bounds unavailable"
    v = _comparison_violation(
        t,
        ~t.within_rule,
        "aggregate_consistency",
        "daily_max_ge_mean",
        "daily_max",
        "daily_mean",
        "Maximum inférieur à la moyenne; vérifier la fenêtre et les séries.",
    )
    return v, t


def build_neighbour_comparison(data):
    # Only flood P1; daily means, no averaging of distinct provider series.
    w = _daily(data).query("period == 'P1' and aggregation == 'mean'")
    rows = []
    for i, j in FLOW_LINKS:
        upstream, downstream = RIVER_ORDER[i][0], RIVER_ORDER[j][0]
        a = w[w.station_id.eq(upstream)]
        b = w[w.station_id.eq(downstream)]
        for asid, ag in a.groupby("series_id"):
            for bsid, bg in b.groupby("series_id"):
                left = ag.set_index("date").value_num
                right = bg.set_index("date").value_num
                if not left.index.is_unique or not right.index.is_unique:
                    raise ValueError(
                        "Duplicate daily values within a series; review before neighbour comparisons"
                    )
                for day in left.index.intersection(right.index):
                    u, d = float(left[day]), float(right[day])
                    prev = left.get(day - pd.Timedelta(days=1), np.nan)
                    rows.append(
                        {
                            "comparison_id": f"neighbour:{upstream}:{downstream}:{day.date()}:{asid}:{bsid}",
                            "station_id": upstream + "|" + downstream,
                            "period": "P1",
                            "date": day,
                            "upstream_series": asid,
                            "downstream_series": bsid,
                            "upstream_m3_s": u,
                            "downstream_m3_s": d,
                            "upstream_previous_day_m3_s": prev,
                            "lower_same_day": d < u,
                            "lower_previous_day": (d < prev) if pd.notna(prev) else None,
                            "window_assumption": "provider day labels; unknown exact windows; previous-day sensitivity only, no travel time estimate",
                        }
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "comparison_id",
            "station_id",
            "period",
            "date",
            "upstream_series",
            "downstream_series",
            "upstream_m3_s",
            "downstream_m3_s",
            "upstream_previous_day_m3_s",
            "lower_same_day",
            "lower_previous_day",
            "window_assumption",
        ],
    )


def validate_neighbours(data):
    t = build_neighbour_comparison(data)
    return _comparison_violation(
        t,
        t.lower_same_day.eq(True),
        "neighbour_consistency",
        "downstream_discharge_not_lower",
        "downstream_m3_s",
        "upstream_m3_s",
        "Ordre hydrologique schématique; jour fournisseur, propagation et variations locales peuvent expliquer un écart; aucune réparation.",
    )


def validate_matched_gauges(data):
    w = _daily(data).query("aggregation == 'mean' and site_matching_status == 'provisional_match'")
    keys = ["site_id_provisional", "period", "date"]
    w = w[w.site_id_provisional.ne("")]
    a = w[w.station_id.eq("FR:B720000002")][keys + ["station_id", "value_num", "row_id"]].rename(
        columns={"station_id": "fr_station", "value_num": "fr_m3_s", "row_id": "fr_row_id"}
    )
    b = w[w.station_id.eq("BE:8702")][keys + ["station_id", "value_num", "row_id"]].rename(
        columns={"station_id": "be_station", "value_num": "be_m3_s", "row_id": "be_row_id"}
    )
    t = a.merge(b, on=keys, validate="one_to_one")
    t["station_id"] = t.fr_station + "|" + t.be_station
    t["comparison_id"] = "matched:" + t.fr_row_id + ":" + t.be_row_id
    t["absolute_difference_m3_s"] = (t.fr_m3_s - t.be_m3_s).abs()
    t["tolerance_m3_s"] = np.maximum(
        MATCH_ABS_TOL, MATCH_REL_TOL * (t.fr_m3_s.abs() + t.be_m3_s.abs()) / 2
    )
    t["within_tolerance"] = t.absolute_difference_m3_s.le(t.tolerance_m3_s)
    t["matching_status"] = "provisional_match"
    t["window_assumption"] = "same observation_date; provider UTC windows not established"
    v = _comparison_violation(
        t,
        ~t.within_tolerance,
        "matched_consistency",
        "matched_discharge_tolerance",
        "absolute_difference_m3_s",
        "tolerance_m3_s",
        "Tolérance de dépistage max(2 m3/s, 10% de la moyenne des deux); matching provisoire et fenêtres inconnues; aucune réparation.",
    )
    return v, t


def discover_constraints(data):
    """Discover candidate functional dependencies on P1; test against P2 without refitting."""
    pairs = [("station_id", x) for x in ["country", "station_name", "source", "latitude", "longitude"]]
    pairs += [
        ("series_id", x)
        for x in [
            "station_id",
            "variable",
            "unit",
            "time_step",
            "aggregation",
            "height_reference",
            "method",
        ]
    ]
    work = data.copy()
    work["station_prefix"] = work.station_id.str.split(":").str[0]
    pairs.append(("station_prefix", "country"))
    train = work[work.period.eq("P1") & work.in_study_period.str.lower().eq("true")]
    test = work[work.period.eq("P2") & work.in_study_period.str.lower().eq("true")]
    records, violations = [], []
    for lhs, rhs in pairs:
        a = train[train[lhs].ne("") & train[rhs].ne("")]
        b = test[test[lhs].ne("") & test[rhs].ne("")]
        unique = a.groupby(lhs)[rhs].nunique()
        discovered = len(unique) > 0 and unique.le(1).all()
        mapping = a.drop_duplicates(lhs).set_index(lhs)[rhs] if discovered else pd.Series(dtype=str)
        expected = b[lhs].map(mapping)
        mask = expected.notna() & b[rhs].ne(expected)
        if discovered:
            v = violation_rows(b, mask, "discovered_constraint", f"fd_{lhs}_to_{rhs}")
            v["observed_value"] = b.loc[mask, rhs].to_numpy()
            v["reference_value"] = expected.loc[mask].to_numpy()
            v["reason"] = (
                "Dépendance empirique découverte en P1; changement P2 à examiner, pas nécessairement une erreur."
            )
            violations.append(v)
        records.append(
            {
                "determinant": lhs,
                "dependent": rhs,
                "discovered": discovered,
                "training_rows": len(a),
                "training_keys": len(unique),
                "conflicting_training_keys": int(unique.gt(1).sum()),
                "test_rows": int(expected.notna().sum()),
                "untested_nonempty_rows": int(expected.isna().sum()),
                "test_missing_rows": len(test) - len(b),
                "violation_count": int(mask.sum()),
                "status": "empirical_candidate" if discovered else "not_discovered",
            }
        )
    return pd.DataFrame(records), pd.concat(
        violations, ignore_index=True
    ) if violations else pd.DataFrame(columns=VIOLATION_COLUMNS)


def validate_series_and_scope(data):
    # Additional review only; outside-period snapshot is intentionally retained for Q6.
    outside = data.in_study_period.str.lower().eq("false")
    v = violation_rows(data, outside, "scope", "outside_study_period", "P1/P2")
    v["reason"] = (
        "Hors période; conserver pour traçabilité, exclure des analyses P1/P2. Le snapshot de conductivité peut être utile à Q6."
    )
    v["decision"] = "exclude_from_period_analysis"
    w = _valid_work(data).query(
        "station_id == 'NL:rws:maastricht.sintpieter' and time_step == '10min' and variable == 'discharge'"
    )
    keys = ["period", "time_utc"]
    a = (
        w[w.method.eq("other:F103")]
        .dropna(subset=["time_utc"])[keys + ["row_id", "value_num"]]
        .rename(columns={"row_id": "f103_row_id", "value_num": "f103_m3_s"})
    )
    b = (
        w[w.method.eq("other:F128")]
        .dropna(subset=["time_utc"])[keys + ["row_id", "value_num"]]
        .rename(columns={"row_id": "f128_row_id", "value_num": "f128_m3_s"})
    )
    t = a.merge(b, on=keys, validate="one_to_one")
    t["station_id"] = "NL:rws:maastricht.sintpieter"
    t["comparison_id"] = "methods:" + t.f103_row_id + ":" + t.f128_row_id
    t["date"] = t.time_utc
    t["absolute_difference_m3_s"] = (t.f103_m3_s - t.f128_m3_s).abs()
    t["tolerance_m3_s"] = np.maximum(
        MATCH_ABS_TOL, MATCH_REL_TOL * (t.f103_m3_s.abs() + t.f128_m3_s.abs()) / 2
    )
    t["within_tolerance"] = t.absolute_difference_m3_s.le(t.tolerance_m3_s)
    v2 = _comparison_violation(
        t,
        ~t.within_tolerance,
        "series_consistency",
        "f103_f128_tolerance",
        "absolute_difference_m3_s",
        "tolerance_m3_s",
        "Méthodes distinctes; tolérance exploratoire, pas de fusion ni de réparation.",
    )
    return pd.concat([v, v2], ignore_index=True), t


def run_validation(data, return_details=False):
    ranges_v, ranges, nrange = validate_plausible_ranges(data)
    max_v, max_t = validate_daily_max_mean(data)
    neighbours = build_neighbour_comparison(data)
    neigh_v = _comparison_violation(
        neighbours,
        neighbours.lower_same_day.eq(True),
        "neighbour_consistency",
        "downstream_discharge_not_lower",
        "downstream_m3_s",
        "upstream_m3_s",
        "Jour fournisseur, propagation et variations locales; aucune réparation.",
    )
    match_v, match_t = validate_matched_gauges(data)
    constraints, cv = discover_constraints(data)
    other_v, methods = validate_series_and_scope(data)
    dh = build_daily_hourly_comparison(data)
    result = (
        pd.concat(
            [
                validate_values(data),
                validate_metadata(data),
                validate_daily_hourly(data),
                ranges_v,
                max_v,
                neigh_v,
                match_v,
                cv,
                other_v,
            ],
            ignore_index=True,
        )
        .drop_duplicates(subset=["row_id", "rule"])
        .reset_index(drop=True)
    )
    details = {
        "plausible_ranges": ranges,
        "daily_max_mean_comparisons": max_t,
        "neighbour_comparisons": neighbours,
        "matched_gauge_comparisons": match_t,
        "discovered_constraints": constraints,
        "constraint_violations": cv,
        "f103_f128_comparisons": methods,
    }
    checks = [
        ("value_domain", "value_numeric", int(data.value.str.strip().ne("").sum()), "nonempty values"),
        (
            "value_domain",
            "discharge_non_negative",
            int((data.variable.eq("discharge") & data.value_num.notna()).sum()),
            "negative discharge domain rule",
        ),
        (
            "value_domain",
            "unit_common_model",
            int(
                (
                    data.variable.isin(["discharge", "water_level", "conductivity"])
                    & data.value_num.notna()
                ).sum()
            ),
            "numeric values",
        ),
        (
            "metadata",
            "coordinates_valid",
            int(
                (
                    pd.to_numeric(data.latitude, errors="coerce").notna()
                    | pd.to_numeric(data.longitude, errors="coerce").notna()
                ).sum()
            ),
            "at least one numeric coordinate",
        ),
        ("metadata", "station_id_present", len(data), "rows"),
        ("metadata", "station_metadata_consistent", data.station_id.nunique(), "station IDs"),
        (
            "aggregate_consistency",
            "daily_mean_matches_hourly_mean",
            int(dh.comparable.sum()),
            "complete Belgian hourly grid; provider day alignment; exact windows not established",
        ),
        (
            "value_domain",
            "station_empirical_range",
            nrange,
            "empirical 3 IQR bounds per period; not physical limits",
        ),
        ("aggregate_consistency", "daily_max_ge_mean", len(max_t), "same provider day; FR only"),
        (
            "neighbour_consistency",
            "downstream_discharge_not_lower",
            len(neighbours),
            "P1 daily means; same-day comparison only; previous-day sensitivity in output",
        ),
        (
            "matched_consistency",
            "matched_discharge_tolerance",
            len(match_t),
            "provisional Chooz pair; max(2,10% symmetric mean)",
        ),
        ("scope", "outside_study_period", len(data), "scope flag; retained, not repaired"),
        (
            "series_consistency",
            "f103_f128_tolerance",
            len(methods),
            "same UTC; nonnegative numeric values; exploratory tolerance",
        ),
    ]
    for r in constraints.itertuples():
        if r.discovered:
            checks.append(
                (
                    "discovered_constraint",
                    f"fd_{r.determinant}_to_{r.dependent}",
                    r.test_rows,
                    "P1 discovery / P2 test; seen keys only",
                )
            )
    coverage = pd.DataFrame(checks, columns=["rule_family", "rule", "tested_count", "scope"])
    counts = result.groupby(["rule_family", "rule"]).size().rename("violation_count").reset_index()
    coverage = coverage.merge(counts, on=["rule_family", "rule"], how="left")
    coverage["violation_count"] = coverage.violation_count.fillna(0).astype(int)
    coverage["status"] = np.where(
        coverage.tested_count.eq(0),
        "not_evaluated",
        np.where(coverage.violation_count.gt(0), "alerts", "no_violation_detected"),
    )
    details["validation_coverage"] = coverage
    return (result, details, dh) if return_details else result


def validate_stage(df):
    VALIDATION.mkdir(parents=True, exist_ok=True)
    violations, details, daily_hourly_comparisons = run_validation(df, return_details=True)
    summary = details["validation_coverage"].copy()
    violations.to_csv(VALIDATION / "validation_violations.csv", index=False)
    summary.to_csv(VALIDATION / "validation_summary.csv", index=False)
    for name, table in details.items():
        table.to_csv(VALIDATION / (name + ".csv"), index=False)
    daily_hourly_comparisons.to_csv(VALIDATION / "daily_hourly_comparisons.csv", index=False)
    daily_hourly_comparisons[
        daily_hourly_comparisons.decision.isin(["unresolved_anomaly", "not_evaluated_incomplete"])
    ].to_csv(VALIDATION / "daily_hourly_review.csv", index=False)
    daily_hourly_comparisons[daily_hourly_comparisons.decision.eq("legitimate_exception")].to_csv(
        VALIDATION / "daily_hourly_exceptions.csv", index=False
    )
    return violations, summary, daily_hourly_comparisons


def repair_obvious_errors(data):
    """Mettre les débits négatifs en valeur manquante et garder une trace."""
    out = data.copy()
    out["is_repaired"] = False
    out["repair_reason"] = ""
    log = []
    bad = out.variable.eq("discharge") & out.value_num.notna() & out.value_num.lt(0)
    for index in out.index[bad]:
        old = str(out.at[index, "value"])
        out.at[index, "value"] = ""
        out.at[index, "value_num"] = np.nan
        out.at[index, "status"] = "MISSING"
        out.at[index, "quality_flag"] = "repaired_missing"
        out.at[index, "is_repaired"] = True
        out.at[index, "repair_reason"] = (
            "Débit négatif exclu selon la règle du projet (valeur suspecte dans les données étudiées) ; sens du signe non confirmé auprès du fournisseur."
        )
        log.append(
            {
                "row_id": str(out.at[index, "row_id"]),
                "rule": "discharge_non_negative",
                "old_value": old,
                "new_value": "",
                "reason": out.at[index, "repair_reason"],
            }
        )
    return out, pd.DataFrame(log, columns=["row_id", "rule", "old_value", "new_value", "reason"])


def repair_stage(df, violations):
    validated, repair_log = repair_obvious_errors(df)
    decisions = violations.copy()
    for rule in decisions.rule.unique():
        category, rationale = decision_for_rule(rule)
        mask = decisions.rule.eq(rule)
        decisions.loc[mask, "decision"] = category
        if rule == "discharge_non_negative":
            decisions.loc[mask, "reason"] = rationale
    decisions.to_csv(VALIDATION / "validation_decisions.csv", index=False)
    repair_log.to_csv(VALIDATION / "repair_log.csv", index=False)
    validated.drop(columns=["value_num"], errors="ignore").to_csv(
        VALIDATION / "measurements_validated.csv", index=False
    )
    return validated, repair_log, decisions


def decision_for_rule(rule):
    """Politique explicite par règle; une alerte ne suffit pas à réparer."""
    policies = {
        "discharge_non_negative": (
            "repair_applied",
            "Non-conformité à la règle du projet; débit négatif suspect mis en manque, sens du signe non confirmé auprès du fournisseur.",
        ),
        "station_empirical_range": (
            "statistical_alert",
            "Seuil empirique par période; un événement réel peut dépasser les bornes.",
        ),
        "outside_study_period": (
            "legitimate_scope_exception",
            "Observation conservée pour traçabilité mais exclue de P1/P2.",
        ),
        "daily_mean_matches_hourly_mean": (
            "unresolved_anomaly",
            "Écart au-delà de la tolérance sur grille complète; fenêtres et séries fournisseur non confirmées.",
        ),
        "daily_max_ge_mean": (
            "unresolved_anomaly",
            "Fenêtres des agrégats à confirmer avant réparation.",
        ),
        "downstream_discharge_not_lower": (
            "unresolved_anomaly",
            "Propagation et variations locales possibles; pas de causalité démontrée.",
        ),
        "matched_discharge_tolerance": (
            "unresolved_anomaly",
            "Correspondance provisoire et fenêtres inconnues; tolérance exploratoire.",
        ),
        "f103_f128_tolerance": (
            "unresolved_anomaly",
            "Méthodes distinctes; ne pas fusionner ni corriger sans confirmation.",
        ),
    }
    if rule.startswith("fd_"):
        return (
            "empirical_constraint_alert",
            "Dépendance empirique P1 testée en P2; changement potentiellement légitime.",
        )
    return policies.get(
        rule, ("unresolved_anomaly", "Vérifier la source et les métadonnées avant toute correction.")
    )


def verify_after_repair(validated, summary, repair_log, daily_hourly_comparisons):
    """Réexécuter toutes les règles; comparer la couverture et documenter les limites."""
    post, detail, dh = run_validation(validated, return_details=True)
    keys = ["rule_family", "rule"]
    before = summary[keys + ["tested_count", "violation_count"]]
    after = detail["validation_coverage"][keys + ["tested_count", "violation_count"]]
    comparison = before.merge(
        after, on=keys, how="outer", suffixes=("_before", "_after"), validate="one_to_one"
    )
    comparison["violation_change"] = comparison.violation_count_after - comparison.violation_count_before
    comparison["post_status"] = np.where(
        comparison.tested_count_after.eq(0),
        "not_evaluated",
        np.where(comparison.violation_count_after.eq(0), "no_violation_detected", "alerts_remaining"),
    )
    negative = comparison[comparison.rule.eq("discharge_non_negative")].iloc[0]
    assert negative.violation_count_after == 0
    assert negative.violation_count_before == len(repair_log)
    repaired = validated[validated.is_repaired]
    assert (
        len(repaired) == len(repair_log)
        and repaired.value_num.isna().all()
        and repaired.value.eq("").all()
    )
    assert set(repaired.row_id) == set(repair_log.row_id)
    assert repaired.status.eq("MISSING").all()
    policy = comparison.copy()
    policy[["decision_if_violation", "justification"]] = pd.DataFrame(
        [decision_for_rule(r) for r in policy.rule], index=policy.index
    )
    policy["outcome"] = np.where(
        policy.tested_count_before.eq(0),
        "not_evaluated",
        np.where(
            policy.violation_count_before.eq(0), "no_violation_detected", policy.decision_if_violation
        ),
    )
    remaining = policy[policy.violation_count_after.gt(0) | policy.tested_count_after.eq(0)][
        [
            "rule_family",
            "rule",
            "violation_count_after",
            "post_status",
            "decision_if_violation",
            "justification",
        ]
    ].copy()
    remaining = remaining.rename(columns={"violation_count_after": "affected_count"})
    extra = [
        {
            "rule_family": "aggregate_consistency",
            "rule": "incomplete_daily_hourly_grid",
            "affected_count": int((~dh.comparable).sum()),
            "post_status": "not_evaluated",
            "decision_if_violation": "not_evaluated_incomplete",
            "justification": "Journées non comparables; lacunes à étudier en imputation.",
        },
        {
            "rule_family": "value_domain",
            "rule": "empirical_range_insufficient_support",
            "affected_count": int((~detail["plausible_ranges"].evaluable).sum()),
            "post_status": "not_evaluated",
            "decision_if_violation": "not_evaluated",
            "justification": "Nombre de groupes série/période avec n<20 ou IQR nul.",
        },
    ]
    remaining = pd.concat([remaining, pd.DataFrame(extra)], ignore_index=True)
    comparison.to_csv(VALIDATION / "validation_before_after.csv", index=False)
    policy.to_csv(VALIDATION / "validation_rule_decisions.csv", index=False)
    remaining.to_csv(VALIDATION / "validation_remaining_issues.csv", index=False)
    return comparison, policy, remaining


def finish_stage(source):
    """Tracer les opérations exécutées, avec leurs paramètres et les fichiers produits."""
    run_id = str(uuid.uuid4())
    operations = [
        (
            "validate_station_ranges",
            ["plausible_ranges"],
            {
                "iqr_factor": RANGE_IQR_FACTOR,
                "minimum_n": 20,
                "pool": "separate P1 and P2",
                "grouping": "station, series, variable, unit, reference, time step, aggregation, period",
            },
            ["Seuils empiriques de dépistage, pas des limites physiques; IQR nul non évalué."],
        ),
        (
            "validate_aggregates",
            [
                "daily_hourly_comparisons",
                "daily_hourly_review",
                "daily_hourly_exceptions",
                "daily_max_mean_comparisons",
            ],
            {
                "daily_hourly_tolerance": "max(1 m3/s, 10% of daily value)",
                "max_mean": "FR provider day",
                "hourly_completeness": "unique numeric nonnegative observations on expected Europe/Brussels hourly UTC grid",
            },
            [
                "Les fenêtres UTC exactes ne sont pas établies; les jours incomplets sont non évalués, les écarts non résolus."
            ],
        ),
        (
            "validate_neighbours",
            ["neighbour_comparisons"],
            {
                "river_order": RIVER_ORDER,
                "flow_links": FLOW_LINKS,
                "period": "P1",
                "aggregation": "daily mean",
                "sensitivity": "previous upstream day",
            },
            [
                "Ordre hydrologique schématique des stations étudiées; Namur ne fournit pas de débit; pas de temps de propagation estimé."
            ],
        ),
        (
            "validate_matched_gauges",
            ["matched_gauge_comparisons"],
            {
                "absolute_floor_m3_s": MATCH_ABS_TOL,
                "relative_tolerance": MATCH_REL_TOL,
                "relative_reference": "symmetric mean",
                "pair": ["FR:B720000002", "BE:8702"],
            },
            [
                "Tolérance exploratoire non calibrée; match provisoire, dates fournisseur, aucune réparation."
            ],
        ),
        (
            "discover_constraints",
            ["discovered_constraints", "constraint_violations"],
            {
                "train": "P1",
                "test": "P2",
                "type": "candidate functional dependencies",
                "unseen_keys": "not evaluated",
            },
            ["Dépendances empiriques, pas des lois métier; changements de méthode à examiner."],
        ),
        (
            "validate_series_and_scope",
            ["f103_f128_comparisons"],
            {
                "absolute_floor_m3_s": MATCH_ABS_TOL,
                "relative_tolerance": MATCH_REL_TOL,
                "alignment": "UTC",
                "outside_period": "retain, exclude from P1/P2 analysis",
            },
            ["Méthodes F103 et F128 distinctes; pas de fusion ou correction automatique."],
        ),
        (
            "validation_summary",
            [
                "validation_summary",
                "validation_coverage",
                "validation_violations",
                "validation_decisions",
            ],
            {"rules": "all validation rules", "zero_tested": "not_evaluated"},
            [
                "Les alertes ne constituent pas des erreurs confirmées; plusieurs règles peuvent signaler une même ligne."
            ],
        ),
        (
            "repair_negative_discharge",
            ["repair_log", "measurements_validated"],
            {"negative_discharge": "missing", "other_violations": "review_only"},
            [
                "Débits négatifs exclus selon la règle du projet; sens du signe non confirmé auprès du fournisseur; valeur brute conservée, autres valeurs non modifiées."
            ],
        ),
        (
            "verify_after_repair",
            ["validation_before_after", "validation_rule_decisions", "validation_remaining_issues"],
            {
                "rules": "all rules rerun",
                "assertions": "zero negative discharge; repaired row IDs and missing status verified",
            },
            [
                "Absence de violation détectée ne signifie pas qualité garantie; anomalies non résolues conservées."
            ],
        ),
    ]
    for operation, names, parameters, assumptions in operations:
        inputs = [source]
        if operation == "verify_after_repair":
            inputs += [
                VALIDATION / "measurements_validated.csv",
                VALIDATION / "repair_log.csv",
                VALIDATION / "validation_summary.csv",
            ]
        write_provenance(
            operation,
            inputs,
            [VALIDATION / (name + ".csv") for name in names],
            parameters,
            assumptions,
            run_id=run_id,
        )


def main(input_path=None):
    source, df = load_stage(input_path)
    print(f"{len(df):,} mesures chargées depuis {source.name}")
    display(df[["row_id", "station_id", "variable", "time_step", "period", "value"]].head())
    violations, summary, daily_hourly_comparisons = validate_stage(df)
    display(summary)
    validated, repair_log, decisions = repair_stage(df, violations)
    print(f"{len(repair_log):,} réparations documentées")
    display(repair_log.head())
    comparison, policy, remaining = verify_after_repair(
        validated, summary, repair_log, daily_hourly_comparisons
    )
    display(comparison)
    finish_stage(source)
    print("Résultats de validation dans", VALIDATION)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Étape 05 : validation et réparation")
    parser.add_argument("--input", type=Path, default=None)
    main(parser.parse_args().input)
