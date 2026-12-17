"""Appariement des stations à partir d'un CSV, sans modifier les mesures."""

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
STANDARDISED = ROOT / "data/interim/standardised"
HARMONISED = ROOT / "data/interim/harmonised"
MATCHED = ROOT / "data/04-matched"
DOCUMENTATION = ROOT / "logs"


def compter_propositions(paires):
    return paires[MATCHERS].sum().rename("Propositions")


def tracer_ecarts(q4):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3))
    for period, group in q4.groupby("period"):
        ax.hist(group["difference"], bins=12, alpha=0.6, label=period)
    ax.set(xlabel="Débit SPW moins débit Hub’Eau (m³/s)", ylabel="Nombre de jours")
    if len(q4):
        ax.legend()
    return fig


KEY = ["country", "source", "station_id_source"]

MATCHERS = ["distance", "name", "combined"]

FR = "FR|Hub'Eau|B720000002"

BE = "BE|SPW - KiWIS|8702"


def load_measurements(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = set(
        KEY
        + [
            "station_name",
            "latitude",
            "longitude",
            "river_name",
            "river_branch",
            "variable",
            "aggregation",
            "time_step",
            "unit",
            "period",
            "time_utc",
            "observation_date",
            "value",
            "quality_flag",
        ]
    )
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    if df[KEY].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Clé station incomplète.")
    return df


def normalize_name(name):
    text = unicodedata.normalize("NFKD", str(name).casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def place_name(name, country):
    bracket = re.search(r"\[([^]]+)\]", name)
    if country == "FR":
        name = bracket[1] if bracket else re.split(r"\s+(?:à|au|aux|en)\s+", name, maxsplit=1)[-1]
    return normalize_name(name)


def build_station_inventory(df):
    meta = ["station_name", "latitude", "longitude"]
    inventory_input = df.copy()
    for c in meta:
        inventory_input[c] = inventory_input[c].str.strip().replace("", np.nan)
    inventory_input[["latitude", "longitude"]] = inventory_input[["latitude", "longitude"]].apply(
        pd.to_numeric, errors="coerce"
    )
    groups = inventory_input.groupby(KEY, sort=True, dropna=False)
    s = groups[meta].first().reset_index()
    s["measurement_count"] = groups.size().to_numpy()
    s["metadata_conflict"] = groups[meta].nunique().gt(1).any(axis=1).to_numpy()
    s["station_key"] = s[KEY].agg("|".join, axis=1)
    s[["latitude", "longitude"]] = s[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    s["name"] = s.apply(lambda r: place_name(r.station_name, r.country), axis=1)
    # La rivière est normalisée uniquement dans l'inventaire, jamais dans les mesures.
    river = (
        df["river_name"]
        .map(normalize_name)
        .replace(
            {
                "": np.nan,
                "unknown": np.nan,
                "inconnu": np.nan,
                "na": np.nan,
                "nan": np.nan,
                "none": np.nan,
                "not applicable": np.nan,
            }
        )
    )
    river_groups = df.assign(_river=river).groupby(KEY, sort=True, dropna=False)
    s["river_name"] = (
        groups["river_name"].agg(lambda x: next((v for v in x if str(v).strip()), "")).to_numpy()
    )
    s["river_normalised"] = river_groups["_river"].first().fillna("").to_numpy()
    s["river_branch"] = (
        groups["river_branch"]
        .agg(lambda x: "; ".join(sorted({v for v in x if str(v).strip()})))
        .to_numpy()
    )
    s["river_conflict"] = river_groups["_river"].nunique().gt(1).to_numpy()
    return s


def select_candidates(s):
    valid = (
        s.latitude.between(-90, 90)
        & s.longitude.between(-180, 180)
        & ~s.metadata_conflict
        & ~s.river_conflict
    )
    fr = s.country.eq("FR") & s.latitude.ge(49.4) & s.longitude.between(2, 7)
    be = s.country.eq("BE")
    nl = s.country.eq("NL") & s.latitude.lt(51.5)
    return s[valid & (fr | be | nl)].copy()


def compare_names(a, b):
    x, y = set(a.split()), set(b.split())
    return len(x & y) / len(x | y) if x and y else 0.0


def haversine_m(a, b):
    lat1, lon1, lat2, lon2 = np.radians([a.latitude, a.longitude, b.latitude, b.longitude])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(2 * 6371000 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def river_relation(a, b):
    """Même rivière, rivière différente ou information manquante."""
    if not a or not b:
        return "unknown"
    return "same" if a == b else "different"


def compare_pairs(stations, distance_limit=100, name_limit=0.3, combined_limit=1000):
    rows = []
    for a, b in combinations(stations.itertuples(index=False), 2):
        d, n = haversine_m(a, b), compare_names(a.name, b.name)
        river = river_relation(a.river_normalised, b.river_normalised)
        compatible = river != "different"
        rows.append(
            dict(
                a=a.station_key,
                b=b.station_key,
                name_a=a.station_name,
                name_b=b.station_name,
                distance_m=d,
                name_similarity=n,
                same_register=(a.country, a.source) == (b.country, b.source),
                river_a=a.river_name,
                river_b=b.river_name,
                river_relation=river,
                river_compatible=compatible,
                distance=d <= distance_limit,
                name=n >= name_limit,
                combined=d <= combined_limit and n >= name_limit,
            )
        )
    p = pd.DataFrame(
        rows,
        columns=[
            "a",
            "b",
            "name_a",
            "name_b",
            "distance_m",
            "name_similarity",
            "same_register",
            "river_a",
            "river_b",
            "river_relation",
            "river_compatible",
        ]
        + MATCHERS,
    )
    p["matcher_count"] = p[MATCHERS].sum(axis=1)
    return p


def review_pool(pairs, df):
    """Les indices viennent du CSV ; ils ne prouvent pas l'identité des jauges."""
    pool = pairs[pairs.matcher_count.gt(0)].copy()
    pool["label"], pool["evidence"] = "pending", ""
    for i, r in pool.iterrows():
        q = compare_daily(df, r.a, r.b)
        evidence = f"Distance : {r.distance_m:.2f} m ; score nom : {r.name_similarity:.2f} ; rivière : {r.river_relation}."
        if len(q):
            evidence += (
                f" {len(q)} dates publiées communes ; corrélation : {q.value_a.corr(q.value_b):.5f}."
            )
        if {r.a, r.b} == {BE, FR}:
            evidence += (
                " Registre SPW fourni : 8702 = CHOOZ. HydroPortail : B720000002 = Île Graviat. "
                "La Commission internationale de la Meuse distingue Île Graviat et Trou-du-Diable."
            )
        pool.loc[i, "evidence"] = evidence + " Identité de la jauge à confirmer."
    return pool


def chooz_scenario(pool):
    """Hypothèse de travail, distincte des labels vérifiés."""
    scenario = pool.copy()
    for i, r in scenario.iterrows():
        if {r.a, r.b} == {BE, FR} and r.label == "pending":
            scenario.loc[i, "label"] = "same gauge"
            scenario.loc[i, "evidence"] += " Hypothèse : même jauge, non vérifiée."
    return scenario


def evaluate_matchers(pool):
    rows = []
    complete = bool(len(pool)) and pool.label.isin(["same gauge", "distinct"]).all()
    truth = pool.label.eq("same gauge")
    for m in MATCHERS:
        tp = int((pool[m] & truth).sum())
        fp = int((pool[m] & pool.label.eq("distinct")).sum())
        fn = int((~pool[m] & truth).sum())
        rows.append(
            dict(
                matcher=m,
                TP=tp,
                FP=fp,
                FN=fn,
                precision=tp / (tp + fp) if complete and tp + fp else np.nan,
                relative_recall=tp / (tp + fn) if complete and tp + fn else np.nan,
                review_complete=complete,
            )
        )
    return pd.DataFrame(rows)


def build_crosswalk(pool):
    # Une ligne par groupe connecté confirmé, jamais de fusion de mesures.
    groups = []
    confirmed = pool[pool.label.eq("same gauge")]
    for r in confirmed.itertuples():
        members = {r.a, r.b}
        touched = [g for g in groups if g & members]
        for g in touched:
            members |= g
            groups.remove(g)
        groups.append(members)
    rows = []
    for g in groups:
        edges = confirmed[confirmed.a.isin(g) & confirmed.b.isin(g)]
        conflict = pool[pool.a.isin(g) & pool.b.isin(g) & pool.label.eq("distinct")]
        if len(conflict):
            continue
        row = {
            "station_id_common": "ST_" + hashlib.sha256("|".join(sorted(g)).encode()).hexdigest()[:10],
            "members": "; ".join(sorted(g)),
            "label": "same gauge",
            "matchers": ", ".join(m for m in MATCHERS if edges[m].any()),
            "evidence": " ; ".join(edges.evidence),
        }
        for c, code in [("France", "FR"), ("Belgium", "BE"), ("Netherlands", "NL")]:
            row[c] = "; ".join(k.split("|")[-1] for k in sorted(g) if k.startswith(code + "|"))
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "station_id_common",
            "France",
            "Belgium",
            "Netherlands",
            "members",
            "label",
            "matchers",
            "evidence",
        ],
    )


def station_report(inventory, crosswalk, provisional):
    ids = {k: r.station_id_common for r in crosswalk.itertuples() for k in r.members.split("; ")}
    report = inventory.copy()
    report["station_id_common"] = report.station_key.map(
        lambda k: ids.get(k, "ST_" + hashlib.sha256(k.encode()).hexdigest()[:10])
    )
    report["matching_status"] = np.where(report.station_key.isin(ids), "same gauge", "unmatched")
    site_ids = {k: r.station_id_common for r in provisional.itertuples() for k in r.members.split("; ")}
    report["site_id_provisional"] = report.station_key.map(
        lambda k: site_ids.get(k, ids.get(k, "ST_" + hashlib.sha256(k.encode()).hexdigest()[:10]))
    )
    report["site_matching_status"] = np.where(
        report.station_key.isin(ids),
        "confirmed",
        np.where(report.station_key.isin(site_ids), "provisional_match", "unmatched"),
    )
    return report


def attach_station_ids(df, report):
    ids = report[KEY + ["station_id_common", "site_id_provisional", "site_matching_status"]]
    result = df.merge(ids, on=KEY, how="left", sort=False, validate="many_to_one")
    assert result[df.columns].equals(df) and result.station_id_common.notna().all()
    return result


def compare_daily(df, a, b):
    """Align daily means by published dates without assuming equal intervals."""
    keys = df[KEY].agg("|".join, axis=1)
    mask = (
        keys.isin([a, b])
        & df.variable.eq("discharge")
        & df.aggregation.eq("mean")
        & df.time_step.eq("daily")
        & df.unit.eq("m3/s")
        & df.period.isin(["P1", "P2"])
    )
    if "in_study_period" in df:
        mask &= df["in_study_period"].astype("string").str.lower().eq("true").fillna(False)
    date_column = "study_date" if "study_date" in df else "observation_date"
    x = df.loc[mask, ["period", date_column, "value", "quality_flag"]].copy()
    x["station"] = keys[mask]
    x["value"] = pd.to_numeric(x["value"], errors="coerce")
    x["date"] = pd.to_datetime(x.pop(date_column), format="%Y-%m-%d", errors="coerce")
    x = x[x["value"].notna() & x["date"].notna() & x["quality_flag"].ne("missing")]
    # Multiple daily series without a verified preference are ambiguous.
    x = x.loc[~x.duplicated(["station", "period", "date"], keep=False)]
    left = x[x["station"].eq(a)].drop(columns="station")
    right = x[x["station"].eq(b)].drop(columns="station")
    result = left.merge(right, on=["period", "date"], suffixes=("_a", "_b"), validate="one_to_one")
    result["difference"] = result["value_a"] - result["value_b"]
    result["a"], result["b"], result["alignment"] = a, b, "published_date"
    return result


def q4_summary(q):
    rows = []
    for (a, b, alignment, period), g in q.groupby(["a", "b", "alignment", "period"]):
        z = g.difference
        rows.append(
            dict(
                a=a,
                b=b,
                alignment=alignment,
                period=period,
                n=len(g),
                mean=z.mean(),
                median=z.median(),
                std=z.std(),
                min=z.min(),
                max=z.max(),
                MAE=z.abs().mean(),
                correlation=g.value_a.corr(g.value_b),
                suspect_days=int(
                    (g.quality_flag_a.eq("suspect") | g.quality_flag_b.eq("suspect")).sum()
                ),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "a",
            "b",
            "alignment",
            "period",
            "n",
            "mean",
            "median",
            "std",
            "min",
            "max",
            "MAE",
            "correlation",
            "suspect_days",
        ],
    )


def compare_matched_series(df, pool):
    pairs = pool[pool.label.eq("same gauge")]
    tables = [
        compare_daily(df, r.a, r.b)
        for r in pairs.itertuples()
        if r.a.split("|")[:2] != r.b.split("|")[:2]
    ]
    return (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(columns=["a", "b", "alignment", "period", "difference"])
    )


def export_results(results, path, output):
    """Exporter le dataset complet et deux rapports complémentaires."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = load_measurements(path)
    matched = results["measurements_station_matched"]
    assert len(matched) == len(original)
    assert matched[original.columns].equals(original)
    matched.to_csv(output, index=False, lineterminator="\n")
    # Vérifier également le fichier effectivement écrit.
    exported = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert exported.equals(matched)
    # Rapport 1 : une ligne par station.
    results["station_matching_report"].to_csv(
        output.parent / "station_matching_report.csv", index=False, lineterminator="\n"
    )
    # Rapport 2 : toutes les paires et les éléments de vérification.
    review = results["verified_pool"][["a", "b", "label", "evidence"]]
    comparisons = results["all_pairs"].merge(review, on=["a", "b"], how="left", validate="one_to_one")
    comparisons["label"] = comparisons["label"].fillna("not_candidate")
    comparisons["evidence"] = comparisons["evidence"].fillna("")
    site_ids = {
        k: r.station_id_common
        for r in results["provisional_crosswalk"].itertuples()
        for k in r.members.split("; ")
    }
    site_a, site_b = comparisons.a.map(site_ids), comparisons.b.map(site_ids)
    comparisons["same_provisional_site"] = site_a.notna() & site_a.eq(site_b)
    comparisons.to_csv(output.parent / "station_pair_comparisons.csv", index=False, lineterminator="\n")
    for key, name in {
        "crosswalk": "confirmed_crosswalk.csv",
        "provisional_crosswalk": "provisional_crosswalk.csv",
        "matcher_metrics": "matcher_metrics.csv",
        "conditional_metrics": "conditional_matcher_metrics.csv",
        "q4_summary": "q4_summary.csv",
        "q4_differences": "q4_differences.csv",
    }.items():
        results[key].to_csv(output.parent / name, index=False, lineterminator="\n")
    return results


def run(path, output="matching_exports/measurements_station_matched.csv"):
    df = load_measurements(path)
    inventory = build_station_inventory(df)
    stations = select_candidates(inventory)
    pairs = compare_pairs(stations)
    pool = review_pool(pairs, df)
    metrics = evaluate_matchers(pool)
    crosswalk = build_crosswalk(pool)
    scenario = chooz_scenario(pool)
    conditional_metrics = evaluate_matchers(scenario)
    provisional = build_crosswalk(scenario).assign(label="hypothesis")
    q = compare_matched_series(df, scenario)
    report = station_report(inventory, crosswalk, provisional)
    results = dict(
        stations=stations,
        excluded_stations=inventory[~inventory.station_key.isin(stations.station_key)],
        all_pairs=pairs,
        verified_pool=pool,
        matcher_metrics=metrics,
        conditional_metrics=conditional_metrics,
        provisional_crosswalk=provisional,
        exclusive_pairs=pool[pool.matcher_count.eq(1)],
        crosswalk=crosswalk,
        q4_differences=q,
        q4_summary=q4_summary(q),
        station_matching_report=report,
        measurements_station_matched=attach_station_ids(df, report),
    )
    export_results(results, path, output)
    return results


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"file": path.name, "sha256": digest.hexdigest()}


def write_provenance(log, source, output, origin="pipeline"):
    """Écrire un journal de l'exécution ou reconstruire celui des fichiers fournis."""
    source, output, log = Path(source), Path(output), Path(log)
    source_info = fingerprint(source)
    outputs = [
        fingerprint(output.parent / name)
        for name in (
            output.name,
            "station_matching_report.csv",
            "station_pair_comparisons.csv",
            "confirmed_crosswalk.csv",
            "provisional_crosswalk.csv",
            "matcher_metrics.csv",
            "conditional_matcher_metrics.csv",
            "q4_summary.csv",
            "q4_differences.csv",
        )
    ]
    operations = [
        (
            "load_measurements",
            ["CSV harmonisé"],
            ["mesures"],
            {},
            ["Les codes sont lus comme du texte ; les mesures sont conservées."],
        ),
        (
            "build_station_inventory",
            ["mesures"],
            ["inventaire des stations"],
            {"clé": ["country", "source", "station_id_source"]},
            ["Les noms et rivières sont normalisés uniquement pour la comparaison."],
        ),
        (
            "select_candidates",
            ["inventaire des stations"],
            ["stations candidates"],
            {"FR_latitude_min": 49.4, "FR_longitude": [2, 7], "NL_latitude_max_exclusive": 51.5},
            ["Belgique : toutes les stations valides ; métadonnées conflictuelles exclues."],
        ),
        (
            "compare_pairs",
            ["stations candidates"],
            ["paires comparées"],
            {"distance_m_max": 100, "name_similarity_min": 0.3, "combined_distance_m_max": 1000},
            [
                "La rivière est affichée pour la vérification. Les trois méthodes utilisent la distance, le nom ou les deux."
            ],
        ),
        (
            "review_pool",
            ["paires comparées", "mesures"],
            ["pool à vérifier"],
            {},
            [
                "Les indices du CSV ne confirment pas à eux seuls l’identité des jauges ; les labels restent pending."
            ],
        ),
        (
            "evaluate_matchers",
            ["pool à vérifier"],
            ["scores des méthodes"],
            {},
            [
                "La précision et le rappel relatif ne sont calculables que lorsque le pool est entièrement vérifié."
            ],
        ),
        (
            "chooz_scenario",
            ["pool à vérifier"],
            ["scénario provisoire Chooz"],
            {},
            [
                "Même jauge pour Chooz : hypothèse non vérifiée, distincte des correspondances confirmées."
            ],
        ),
        (
            "build_crosswalk",
            ["pool à vérifier", "scénario provisoire Chooz"],
            ["identifiants confirmés et provisoires"],
            {},
            ["Aucune mesure n’est fusionnée ; un site probable ne confirme pas une jauge."],
        ),
        (
            "compare_matched_series",
            ["mesures", "scénario provisoire Chooz"],
            ["comparaison des séries"],
            {
                "alignement": "published_date",
                "variable": "discharge",
                "aggregation": "mean",
                "time_step": "daily",
                "unit": "m3/s",
            },
            [
                "Comparaison exploratoire des jours communs ; les conventions temporelles restent à confirmer."
            ],
        ),
        (
            "attach_station_ids",
            ["mesures", "identifiants confirmés et provisoires"],
            ["mesures avec identifiants"],
            {},
            ["Les lignes et colonnes originales sont conservées."],
        ),
        (
            "export_results",
            ["mesures avec identifiants", "inventaire des stations", "paires comparées"],
            [item["file"] for item in outputs],
            {},
            ["Les mesures originales sont vérifiées dans le fichier exporté."],
        ),
    ]
    timestamp = datetime.now(timezone.utc).isoformat()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as target:
        for operation, inputs, result, parameters, assumptions in operations:
            record = {
                "recorded_at_utc": timestamp,
                "stage": "matching",
                "operation": operation,
                "inputs": inputs,
                "outputs": result,
                "parameters": parameters,
                "assumptions": assumptions,
                "source_csv": source_info,
                "record_origin": origin,
            }
            if operation == "export_results":
                record["output_files"] = outputs
            if origin == "reconstructed_from_supplied_files":
                record["note"] = (
                    "Journal reconstitué à partir du code et des fichiers fournis ; date de traitement originale inconnue."
                )
            target.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_matching(source):
    target = MATCHED / "measurements_station_matched.csv"
    results = run(source, target)
    write_provenance(DOCUMENTATION / "provenance_matching.jsonl", source, target)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Appariement des stations de la Meuse")
    parser.add_argument("source", nargs="?", type=Path, default=None, help="Chemin du CSV harmonisé")
    args = parser.parse_args()
    source = args.source
    if source is None:
        source = next(
            (
                p
                for p in (
                    ROOT / "data/03-harmonized/harmonized data.csv",
                    ROOT / "meuse_harmonised.csv",
                    HARMONISED / "meuse_harmonised.csv",
                )
                if p.is_file()
            ),
            None,
        )
    if source is None or not source.is_file():
        parser.error("Indiquer le chemin du CSV harmonisé.")
    run_matching(source)
