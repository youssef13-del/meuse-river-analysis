"""Harmonisation extraite du notebook fourni, sans changement de règles scientifiques."""

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .provenance_harmonisation import merge_run_logs
from .standardise import FACTORS, SCHEMA, TARGET, resolve_inputs, run_schema


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"file": path.name, "sha256": digest.hexdigest()}


def md_table(df: pd.DataFrame) -> str:
    """Convertit un DataFrame en tableau Markdown (sans dépendance à `tabulate`)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = ["" if (not isinstance(v, (list, dict)) and pd.isna(v)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Report:
    """Collecte le rapport (Markdown), la liste des hypothèses et le log de provenance."""

    def __init__(self) -> None:
        self.sections: list[tuple[str, list[str]]] = []
        self.assumptions: list[tuple[str, str]] = []
        self.provenance: list[dict] = []

    def section(self, title: str) -> None:
        self.sections.append((title, []))
        print(f"\n== {title}")

    def line(self, text: str = "", show: bool = True) -> None:
        self.sections[-1][1].append(text)
        if show and text:
            print("  " + text)

    def table(self, df: pd.DataFrame) -> None:
        self.line("")
        self.line(md_table(df), show=False)
        self.line("")

    def assume(self, key: str, text: str) -> None:
        """Enregistre une hypothèse (H1, H2...) et l'affiche dans la section courante."""
        self.assumptions.append((key, text))
        self.line(f"**Hypothèse {key}** : {text}")

    def op(self, step: str, operation: str, rows_in: int, rows_out: int, **params) -> None:
        """Ajoute une entrée au log de provenance (1 ligne JSON par opération)."""
        self.provenance.append(
            {
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "step": step,
                "operation": operation,
                "rows_in": int(rows_in),
                "rows_out": int(rows_out),
                "params": {
                    k: (v if isinstance(v, (int, float, str, bool, list, dict)) or v is None else str(v))
                    for k, v in params.items()
                },
            }
        )

    def save(self, md_path: Path, jsonl_path: Path, header: str) -> None:
        out = [header, ""]
        for title, lines in self.sections:
            out += [f"## {title}", ""] + lines + [""]
        out += ["## Liste des hypothèses (à rejouer à l'étape de validation)", ""]
        out += [f"- **{k}** — {t}" for k, t in self.assumptions]
        md_path.write_text("\n".join(out), encoding="utf-8")
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in self.provenance:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def add_flag(df: pd.DataFrame, mask: pd.Series, flag: str) -> None:
    """Ajoute `flag` (séparé par « ; ») dans `harmonisation_flags` pour les lignes de `mask`.
    Ces drapeaux permettent de retrouver, ligne par ligne, ce que l'harmonisation a touché."""
    if not mask.any():
        return
    current = df.loc[mask, "harmonisation_flags"].astype(object)
    df.loc[mask, "harmonisation_flags"] = np.where(current == "", flag, current + ";" + flag)


SERIES_KEY = [
    "country",
    "source",
    "station_id_source",
    "variable",
    "aggregation",
    "time_step",
    "height_reference",
    "unit",
]
LINEAGE = {
    "input_file",
    "input_row",
    "source_csv",
    "source_file",
    "source_sha256",
    "source_group",
    "source_row",
    "retrieved_at_utc",
    "row_id",
}

PERIODS = {"P1": ("2021-07-01", "2021-07-31"), "P2": ("2022-07-01", "2022-08-31")}

QUALITY_FLAGS = {"VALID": "valid", "SUSPECT": "suspect", "UNKNOWN": "unvalidated", "MISSING": "missing"}


def load_inputs(paths, report):
    report.section("Chargement et traçabilité")
    frames = []
    for country, path in paths.items():
        frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
        if set(frame) != set(SCHEMA):
            raise ValueError(f"{path}: colonnes différentes du schéma commun")
        if not frame["country"].eq(country).fillna(False).all():
            raise ValueError(f"{path}: pays différent de {country}")
        if (
            frame[["source", "station_id_source", "series_id", "input_file", "input_row"]]
            .isna()
            .any()
            .any()
        ):
            raise ValueError(f"{path}: identifiant ou référence de ligne manquant")
        frame["source_csv"] = Path(path).name
        frames.append(frame)
        report.op(
            "load",
            "read_csv",
            len(frame),
            len(frame),
            inputs=[fingerprint(path)],
            outputs=[country + "_table"],
            country=country,
        )
    data = pd.concat(frames, ignore_index=True)
    data["row_id"] = data.index + 1
    data["harmonisation_flags"] = ""
    report.line(f"{len(data)} lignes chargées des trois fichiers. Les identifiants restent du texte.")
    report.op("load", "concat", len(data), len(data), inputs=list(paths), outputs=["integrated_rows"])
    return data


def check_values(data, report):
    report.section("Unités, valeurs manquantes et qualité")
    for col in ("value", "value_raw", "conversion_factor", "latitude", "longitude"):
        data[col] = pd.to_numeric(data[col], errors="raise").astype(float)
    expected = pd.Series(
        [FACTORS.get(pair, np.nan) for pair in zip(data["variable"], data["unit_raw"])], index=data.index
    )
    if expected.isna().any() or not data["unit"].eq(data["variable"].map(TARGET)).fillna(False).all():
        raise ValueError("Une unité ne correspond pas à sa variable ou le facteur est inconnu.")
    if not np.allclose(data["conversion_factor"], expected, rtol=1e-9, atol=0):
        raise ValueError("Facteur incohérent avec unit_raw. Relancer la standardisation du schéma.")
    sentinel = data["country"].eq("NL") & data["value_raw"].isin([999999999, 9.99999e37])
    missing = data["status"].eq("MISSING").fillna(False) | sentinel | data["value"].isna()
    add_flag(data, sentinel, "nl_numeric_sentinel")
    data["value"] = data["value"].mask(missing)
    valid = ~missing
    if not np.isfinite(data.loc[valid, "value"]).all() or not np.allclose(
        data.loc[valid, "value"], (data["value_raw"] * expected)[valid], rtol=1e-9, atol=1e-9
    ):
        raise ValueError("Une valeur fournie ne correspond pas à sa valeur brute convertie.")
    data["quality_flag"] = (
        data["status"].map(QUALITY_FLAGS).fillna("unvalidated").mask(missing, "missing")
    )
    report.assume(
        "H1",
        "Les sentinelles NL 999999999 et 9.99999e37 indiquent une absence. Les autres valeurs, y compris négatives, restent à examiner en validation.",
    )
    report.table(data.groupby(["country", "quality_flag"]).size().reset_index(name="lignes"))
    report.op(
        "values",
        "validate_units_and_map_quality",
        len(data),
        len(data),
        inputs=["integrated_rows"],
        outputs=["values_and_quality"],
        nl_sentinels=[999999999, 9.99999e37],
        sentinel_rows=int(sentinel.sum()),
        quality_mapping=QUALITY_FLAGS,
    )
    return data


def align_time(data, report):
    report.section("Horodatage, date publiée et périodes")
    # The standardized timestamp is already UTC. Never use observation_date to
    # create an instant or infer the meaning of the time from its hour.
    timestamp = pd.to_datetime(data["timestamp"], format="ISO8601", utc=True, errors="coerce")
    explicit = data["timestamp"].str.contains(r"(?:Z|[+-][0-9]{2}:?[0-9]{2})$", regex=True, na=False)
    date_only = data["time_precision"].eq("date").fillna(False)
    data["time_utc"] = timestamp.where(explicit & ~date_only)
    bad = ~date_only & data["time_utc"].isna()
    add_flag(data, date_only, "date_only")
    add_flag(data, bad, "timestamp_missing_or_invalid")
    data["interval_reference_raw"] = data["interval_reference"]
    reference = data["interval_reference"].str.strip().str.lower()
    known = reference.isin(["start", "midpoint", "end", "instant"])
    data["interval_reference"] = reference.where(known, "unknown").mask(date_only, "date_only")
    # Only infer fixed hourly bounds from explicit interval metadata. Daily
    # cutoffs and 10-minute sampling conventions are unspecified in these inputs.
    duration = pd.to_timedelta(data["time_step"].map({"hourly": 3600}), unit="s")
    start = data["time_utc"].where(reference.eq("start").fillna(False) & duration.notna())
    start = start.mask(reference.eq("midpoint").fillna(False), data["time_utc"] - duration / 2)
    start = start.mask(reference.eq("end").fillna(False), data["time_utc"] - duration)
    data["interval_start_utc"] = start
    data["interval_end_utc"] = start + duration
    day = pd.to_datetime(data["observation_date"], format="%Y-%m-%d", errors="coerce")
    data["study_date"] = day.dt.strftime("%Y-%m-%d")
    in_scope = pd.Series(False, index=data.index)
    for period, (start_date, end_date) in PERIODS.items():
        in_scope |= data["period"].eq(period).fillna(False) & day.between(start_date, end_date)
    data["in_study_period"] = in_scope
    add_flag(data, ~in_scope, "outside_study_period_or_missing_date")
    report.assume(
        "H2",
        "study_date reprend la date publiée. Une date identique ne prouve pas que deux moyennes couvrent le même intervalle.",
    )
    report.assume(
        "H3",
        "Les heures françaises restent vides. Les horaires BE/NL sont conservés en UTC, avec des bornes inconnues lorsque la convention est absente.",
    )
    outside = data.loc[~in_scope]
    if not outside.empty:
        report.line(
            f"{len(outside)} lignes hors fenêtre ou sans date exploitable restent dans la table."
        )
        report.table(
            outside.groupby(["country", "period", "time_step", "study_date"], dropna=False)
            .size()
            .reset_index(name="lignes")
        )
    report.table(
        data.groupby("country")
        .agg(
            lignes=("row_id", "size"),
            timestamps=("time_utc", "count"),
            en_periode=("in_study_period", "sum"),
        )
        .reset_index()
    )
    report.op(
        "time",
        "preserve_utc_and_label_study_dates",
        len(data),
        len(data),
        inputs=["values_and_quality"],
        outputs=["dated_rows"],
        periods=PERIODS,
        date_only=int(date_only.sum()),
        without_valid_instant=int(bad.sum()),
        outside_study=int((~in_scope).sum()),
    )
    return data


def review_series(data, report):
    report.section("Doublons et séries concurrentes")
    # Exclude transport lineage only. Preserve conflicting readings, metadata,
    # and records with no observation key so no arbitrary winner is selected.
    payload = [column for column in data if column not in LINEAGE]
    has_time = data["time_utc"].notna() | (
        data["time_precision"].eq("date").fillna(False) & data["study_date"].notna()
    )
    duplicate = has_time & data.duplicated(payload, keep="first")
    rejected = data.loc[duplicate].copy()
    rejected["reject_reason"] = "exact_duplicate_same_series"
    kept = data.loc[~duplicate].copy()
    candidates = []
    identified = kept.groupby(SERIES_KEY, dropna=False)
    for group_key, group in identified:
        series = list(group.groupby("series_id", sort=True))
        if len(series) < 2:
            continue
        for (first_id, first), (second_id, second) in combinations(series, 2):
            align_on = "study_date" if first["time_step"].iloc[0] == "daily" else "time_utc"

            def unique_values(frame):
                frame = frame.dropna(subset=[align_on, "value"])
                return frame.loc[~frame.duplicated(align_on, keep=False)].set_index(align_on)["value"]

            aligned = pd.concat([unique_values(first), unique_values(second)], axis=1, join="inner")
            difference = (aligned.iloc[:, 0] - aligned.iloc[:, 1]).abs()
            candidates.append(
                {
                    **dict(zip(SERIES_KEY, group_key)),
                    "series_a": first_id,
                    "series_b": second_id,
                    "instrument_a": first["instrument"].dropna().unique().tolist(),
                    "instrument_b": second["instrument"].dropna().unique().tolist(),
                    "alignment": align_on,
                    "common_observations": len(aligned),
                    "different_values": int(difference.gt(1e-9).sum()),
                    "mean_absolute_difference": difference.mean(),
                    "decision": "keep_both",
                }
            )
    comparisons = pd.DataFrame(
        candidates,
        columns=SERIES_KEY
        + [
            "series_a",
            "series_b",
            "instrument_a",
            "instrument_b",
            "alignment",
            "common_observations",
            "different_values",
            "mean_absolute_difference",
            "decision",
        ],
    )
    conflict = kept["time_utc"].astype("string").fillna(kept["study_date"].astype("string"))
    conflicts = conflict.notna() & kept.assign(_observation=conflict).duplicated(
        ["country", "source", "series_id", "_observation"], keep=False
    )
    add_flag(kept, conflicts, "same_series_observation_conflict")
    report.assume(
        "H4",
        "Seules les copies exactes avec la même clé de série et une date ou un instant identifiable sont écartées. Les séries concurrentes restent disponibles tant que leur équivalence n’est pas démontrée.",
    )
    report.line(
        f"{len(rejected)} copies exactes écartées. {len(comparisons)} paires de séries conservées et documentées."
    )
    report.table(
        comparisons[
            [
                "station_id_source",
                "time_step",
                "alignment",
                "common_observations",
                "different_values",
                "mean_absolute_difference",
                "decision",
            ]
        ].round(3)
    )
    report.op(
        "series",
        "remove_exact_rows_and_report_alternatives",
        len(data),
        len(kept),
        inputs=["dated_rows"],
        outputs=["harmonised_rows", "rejected_rows", "series_review"],
        rejected_rows=len(rejected),
        candidate_pairs=len(comparisons),
        conflicting_rows=int(conflicts.sum()),
    )
    return kept, rejected, comparisons


def run(paths, out_dir, *, report_dir=None, provenance_dir=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = Report()
    data = load_inputs(paths, report)
    data = check_values(data, report)
    data = align_time(data, report)
    report.section("Références de hauteur et métadonnées")
    report.assume(
        "H5",
        "Les hauteurs NAP, TAW et de référence inconnue restent distinctes. Les noms de rivière et river_branch sont conservés du schéma.",
    )
    report.table(
        data.loc[data["variable"].eq("water_level")]
        .groupby(["country", "height_reference"], dropna=False)
        .size()
        .reset_index(name="lignes")
    )
    report.op(
        "metadata",
        "document_references",
        len(data),
        len(data),
        inputs=["dated_rows"],
        outputs=["reference_inventory"],
    )
    kept, rejected, comparisons = review_series(data, report)
    if (
        len(kept) + len(rejected) != len(data)
        or pd.Index(pd.concat([kept["row_id"], rejected["row_id"]])).has_duplicates
    ):
        raise ValueError("Les sorties ne couvrent pas exactement les lignes d’entrée.")
    exports = {
        "02_mesures_harmonisees.csv": kept,
        "meuse_rejected_rows.csv": rejected,
        "series_review.csv": comparisons,
    }
    for name, frame in exports.items():
        frame.to_csv(out_dir / name, index=False, lineterminator="\n")
    report.op(
        "export",
        "write_csv",
        len(data),
        len(kept),
        inputs=["harmonised_rows", "rejected_rows", "series_review"],
        outputs=[fingerprint(out_dir / name) for name in exports],
        rejected_rows=len(rejected),
        assumptions=dict(report.assumptions),
    )
    report_dir = Path(report_dir) if report_dir is not None else out_dir
    provenance_dir = Path(provenance_dir) if provenance_dir is not None else out_dir
    for folder in (report_dir, provenance_dir):
        folder.mkdir(parents=True, exist_ok=True)
    report.save(
        report_dir / "harmonisation_report.md",
        provenance_dir / "harmonisation_provenance.jsonl",
        "# Rapport d’harmonisation de la Meuse",
    )
    return out_dir / "02_mesures_harmonisees.csv"


def run_harmonisation_stage(root, inputs=None):
    """Étape 03, appelable depuis le pipeline ou le notebook. Entrées : CSV nationaux préparés."""
    root = Path(root).resolve()
    inputs = (
        resolve_inputs(root)
        if inputs is None
        else {c: Path(inputs[c]).resolve() for c in ("BE", "FR", "NL")}
    )
    if set(inputs) != {"BE", "FR", "NL"}:
        raise ValueError("Il faut trois CSV nationaux : BE, FR, NL")
    run_id = str(uuid.uuid4())
    run_dir = root / "logs/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    standardised = run_schema(inputs, root, run_dir / "provenance_task2.jsonl")
    tables = {c: pd.read_csv(p, dtype=str, keep_default_na=False) for c, p in standardised.items()}
    schema_output = root / "data/interim/standardised/01_schema_standardise_tous_pays.csv"
    pd.concat(tables.values(), ignore_index=True).to_csv(schema_output, index=False, lineterminator="\n")
    output = run(
        standardised,
        root / "data/interim/harmonised",
        report_dir=root / "reports/05-Harmonisation",
        provenance_dir=run_dir,
    )
    report_path = root / "reports/05-Harmonisation/harmonisation_report.md"
    text = report_path.read_text(encoding="utf-8")
    assumption_header = "## Liste des hypothèses (à rejouer à l'étape de validation)"
    assumptions_path = report_path.with_name("list_of_assumptions.md")
    assumptions_path.write_text(
        "# Liste des hypothèses — harmonisation\n\n"
        + text.split(assumption_header, 1)[1].strip()
        + "\n\n## Hypothèses de standardisation\n\n"
        + "\n".join(
            dict.fromkeys(
                "- " + a
                for line in (run_dir / "provenance_task2.jsonl").read_text(encoding="utf-8").splitlines()
                for a in json.loads(line).get("assumptions", [])
            )
        )
        + "\n",
        encoding="utf-8",
    )
    merge_run_logs(root, run_id, run_dir, schema_output, report_path, assumptions_path)
    return {
        "standardised": standardised,
        "schema_output": schema_output,
        "output": output,
        "run_id": run_id,
        "run_dir": run_dir,
        "provenance": root / "logs/provenance.jsonl",
        "report": report_path,
        "assumptions": assumptions_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Exécuter uniquement l’étape 03 sur les trois CSV nationaux préparés."
    )
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    for c in ("be", "fr", "nl"):
        parser.add_argument("--" + c, type=Path)
    args = parser.parse_args()
    supplied = [args.be, args.fr, args.nl]
    if any(supplied) and not all(supplied):
        parser.error("Fournir les trois options --be, --fr et --nl ensemble.")
    result = run_harmonisation_stage(
        args.project_dir, dict(zip(("BE", "FR", "NL"), supplied)) if all(supplied) else None
    )
    print(result["output"])


if __name__ == "__main__":
    main()
