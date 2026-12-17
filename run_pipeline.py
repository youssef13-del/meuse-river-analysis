"""Rejouer les étapes 01–07 du projet Meuse à partir du ZIP du cours.

Usage : python run_pipeline.py [--archive Meuse_data_package.zip]
        python run_pipeline.py --from-stage 3 --to-stage 7
Les notebooks servent à expliquer les traitements, pas à les exécuter en série.
Python >= 3.11 ; dépendances du requirements.txt.
"""

import argparse
import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NAMES = {
    "BE": "belgique_clean.csv",
    "FR": "france_hydrological_data.csv",
    "NL": "meuse_NL_harmonized.csv",
}


def fingerprint(path, root):
    path = Path(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "sha256": digest,
    }


def journal_path(root):
    """Un journal unique malgré la différence Logs/logs dans les modules."""
    upper, lower = root / "Logs", root / "logs"
    if upper.exists() and lower.exists() and not upper.samefile(lower):
        raise RuntimeError(
            "Logs et logs sont deux dossiers distincts. Réunir les journaux après audit avant de lancer le pipeline."
        )
    if upper.exists() and not lower.exists():
        # Sur Linux, les modules existants utilisent logs/ ; sur Windows les noms
        # sont normalement équivalents. Le lien ne duplique pas le journal.
        lower.symlink_to("Logs", target_is_directory=True)
    else:
        lower.mkdir(parents=True, exist_ok=True)
    log = lower / "provenance.jsonl"
    if log.exists():
        with log.open("rb") as f:
            for line in f:
                if line.strip():
                    json.loads(line)
        with log.open("rb+") as f:
            if f.seek(0, 2):
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    f.write(b"\n")
    return log


def append(log, records):
    with log.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def trace(log, run_id, stage, operation, inputs, outputs, parameters, assumptions):
    append(
        log,
        [
            dict(
                event_id=str(uuid.uuid4()),
                run_id=run_id,
                stage=stage,
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                country="ALL",
                operation=operation,
                inputs=inputs,
                outputs=outputs,
                parameters=parameters,
                assumptions=assumptions,
            )
        ],
    )


def prepare_national_csvs(root, archive, log, run_id):
    """Pont entre le flattening du profiling et les CSV nationaux de l'étape 03.

    Reprend les transformations nationales : données FR natives, enrichissement
    BE via registre, exclusion des seules copies intégrales NL et conversions NL.
    Ne modifie pas les fichiers JSON ni les modules scientifiques.
    """
    base = root / "data/interim"
    target = root / "data/01-raw"
    target.mkdir(parents=True, exist_ok=True)

    def read_flat(country):
        return pd.read_csv(base / country / "observations_flat.csv", dtype=str, keep_default_na=False)

    with ZipFile(archive) as z:
        manifest = {
            r["file"]: r
            for r in map(json.loads, z.read("meuse_data/manifest.jsonl").decode().splitlines())
        }

        def read_json(name):
            content = z.read("meuse_data/" + name)
            if hashlib.sha256(content).hexdigest() != manifest[name]["sha256"]:
                raise ValueError(f"Empreinte incorrecte : {name}")
            return json.loads(content)

        fr = read_flat("FR")
        reg = pd.DataFrame(read_json("raw/FR/stations_meuse.json")["data"]).set_index("code_station")
        fr["river_label"] = fr.station_id.map(reg.libelle_cours_eau)
        fr["value"] = pd.to_numeric(fr.value).astype(float)
        fr_cols = "station_id station_name river_label country source timestamp variable value unit frequency period quality_code quality_label status_code status_label method_code method_label latitude longitude original_file".split()
        fr = (
            fr[fr_cols].sort_values(["original_file", "timestamp"], kind="stable").reset_index(drop=True)
        )
        # Les métadonnées françaises supplémentaires restent dans le flattening ;
        # le module d'imputation récupère les trois champs manquants du manifeste.
        be = read_flat("BE").rename(
            columns={"Timestamp": "timestamp", "Value": "value", "Quality Code": "quality_code"}
        )
        be["value"] = pd.to_numeric(be.value, errors="raise")
        be["timestamp_raw"] = be.timestamp
        be["timestamp"] = pd.to_datetime(be.timestamp, utc=True)
        be["variable"] = be.variable.map({"Q": "discharge", "H": "water_level"})
        be["time_step"] = be.time_step.map({"hour": "hourly", "day": "daily"})
        be["unit"] = be.unit.replace({"m³/s": "m3/s"})
        be["aggregation"] = "mean"
        be["status"] = be.quality_code.map({"40": "VALID", "80": "VALID", "-1": "MISSING"}).fillna(
            "UNKNOWN"
        )
        be.loc[be.value.isna(), "status"] = "MISSING"
        # VALID est le libellé historique du CSV BE, pas une validation scientifique.
        # standardise.py le reclasse en UNKNOWN faute de documentation.
        be = be.drop_duplicates(["series_id", "timestamp", "value", "quality_code"])
        be["country"], be["source"] = "BE", "SPW - KiWIS"
        r = read_json("raw/BE/station_list.json")
        reg = pd.DataFrame(r[1:], columns=r[0])
        reg["station_no"] = reg.station_no.astype(str)
        reg = reg.set_index("station_no", verify_integrity=True)
        for col, original in [
            ("latitude", "station_latitude"),
            ("longitude", "station_longitude"),
            ("river_branch", "river_name"),
        ]:
            be[col] = be.station.map(reg[original])
        be["source_sha256"] = be.source_file.map(lambda f: manifest[f]["sha256"])
        be["retrieved_at_utc"] = be.source_file.map(lambda f: manifest[f]["retrieved_at_utc"])
        be["source_file"] = "meuse_data/" + be.source_file
        be["height_reference"] = np.where(be.variable.eq("water_level"), "unknown", "not_applicable")
        be["interval_reference"] = "unknown"
        be_cols = "station station_name country variable aggregation time_step timestamp value unit status quality_code period series_id source source_file source_row timestamp_raw latitude longitude river_branch source_sha256 retrieved_at_utc height_reference interval_reference".split()
        be = (
            be[be_cols]
            .sort_values(["station", "time_step", "timestamp"], kind="stable")
            .reset_index(drop=True)
        )
        if (
            be[["latitude", "longitude", "river_branch", "source_sha256", "retrieved_at_utc"]]
            .isna()
            .any()
            .any()
        ):
            raise ValueError("Métadonnées BE incomplètes.")
        nl = read_flat("NL")
        duplicate_keys = set()
        for file in nl.source_file.unique():
            groups = read_json(file)["WaarnemingenLijst"]
            kept = []
            for i, group in enumerate(groups):
                if any(groups[j] == group for j in kept):
                    duplicate_keys.add((file, str(i)))
                else:
                    kept.append(i)
        duplicate = pd.Series(
            [(f, g) in duplicate_keys for f, g in zip(nl.source_file, nl.source_group)], index=nl.index
        )
        removed = int(duplicate.sum())
        nl = nl.loc[~duplicate].copy().reset_index(drop=True)
        raw = pd.to_numeric(nl.value_raw, errors="raise")
        missing = raw.isin([999999999, 9.99999e37])
        if not missing.eq(nl.quality_code_raw.eq("99")).all():
            raise ValueError("Nouveau cas de sentinelle NL : vérifier le mapping.")
        if not nl.crs_raw.eq("ETRS89").all():
            raise ValueError("CRS NL non prévu : vérifier la conversion de coordonnées.")
        # Transformation ETRS89 -> WGS84 du notebook national : sur ce snapshot,
        # les coordonnées géographiques ont les mêmes valeurs numériques.
        factors = nl.unit_raw.map({"cm": 0.01, "m3/s": 1.0, "mS/m": 1.0})
        units = nl.unit_raw.map({"cm": "m", "m3/s": "m3/s", "mS/m": "mS/m"})
        variable = nl.quantity.map({"Q": "discharge", "WATHTE": "water_level", "GELDHD": "conductivity"})
        if factors.isna().any() or variable.isna().any():
            raise ValueError("Unité ou grandeur NL inconnue.")
        out = pd.DataFrame(
            dict(
                station_id="rws:" + nl.station_code,
                country="NL",
                station_name=nl.station_name,
                lat=nl.lat_raw,
                lon=nl.lon_raw,
                river_km="",
                river_branch="",
                physical_station_id="",
                datetime_utc=pd.to_datetime(nl.timestamp_raw, utc=True),
                observation_date=nl.timestamp_raw.str[:10],
                time_precision="timestamp",
                timestamp_raw=nl.timestamp_raw,
                frequency=nl.frequency,
                statistic=np.select(
                    [nl.aggregation.eq("GEM24H"), nl.frequency.eq("10min"), nl.frequency.eq("snapshot")],
                    ["mean", "subdaily_observation", "snapshot"],
                    default="unknown",
                ),
                series_id=nl.series_id,
                method=nl.method,
                instrument=nl.instrument,
                interval_definition="",
                variable=variable,
                value=raw.mask(missing) * factors,
                unit=units,
                value_raw=nl.value_raw,
                unit_raw=nl.unit_raw,
                vertical_datum=nl.datum_raw.where(nl.quantity.eq("WATHTE"), "not_applicable"),
                quality_code_raw=nl.quality_code_raw,
                quality_flag=np.select(
                    [missing, nl.quantity.eq("Q") & raw.lt(0)], ["missing", "suspect"], default="unknown"
                ),
                source="rws",
                source_file=nl.source_file,
                source_sha256=nl.source_sha256,
                source_group=nl.source_group,
                source_row=nl.source_row,
                retrieved_at_utc=pd.to_datetime(nl.retrieved_at_utc, utc=True),
                period=nl.period,
            )
        )
    tables = {"BE": be, "FR": fr, "NL": out}
    paths = {c: target / name for c, name in NAMES.items()}
    for c, frame in tables.items():
        frame.to_csv(paths[c], index=False, lineterminator="\n")
        source = base / c / "observations_flat.csv"
        trace(
            log,
            run_id,
            "02_profiling",
            "export_national_csv",
            [fingerprint(source, root), fingerprint(archive, root)],
            [fingerprint(paths[c], root)],
            {
                "country": c,
                "rows": len(frame),
                "columns": len(frame.columns),
                "exact_group_copies_removed": removed if c == "NL" else 0,
            },
            [
                "Export compatible avec le modèle commun ; seuls les groupes JSON NL identiques sont retirés.",
                "Les codes qualité BE 40/80 restent à confirmer et sont reclassés par standardise.py.",
            ],
        )
    return paths


def publish(source, target, root, log, run_id, stage):
    """Rendre les résultats visibles aussi dans les dossiers actuels du dépôt."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
        trace(
            log,
            run_id,
            stage,
            "publish_repository_output",
            [fingerprint(source, root)],
            [fingerprint(target, root)],
            {},
            ["Copie sans transformation."],
        )
    return target


def require(path):
    if not path.is_file():
        raise FileNotFoundError(f"Entrée absente : {path}. Rejouer l’étape précédente.")
    return path


def run(root=ROOT, archive=None, from_stage=None, to_stage=7):
    root = Path(root).resolve()
    explicit_archive = archive is not None
    archive = Path(archive or root / "Meuse_data_package.zip").resolve()
    raw = root / "data/01-raw"
    if from_stage is None:
        if archive.is_file() or explicit_archive or to_stage < 3:
            from_stage = 1
        elif all((raw / name).is_file() for name in NAMES.values()):
            from_stage = 3
            print("CSV nationaux détectés. Démarrage à l'étape 03.")
        else:
            raise FileNotFoundError(
                "Provide Meuse_data_package.zip or place all three national CSVs "
                "in data/01-raw/ (see README.md)."
            )
    if not 1 <= from_stage <= to_stage <= 7:
        raise ValueError("Les étapes disponibles vont de 1 à 7.")
    # Le ZIP est facultatif pour l'enrichissement FR à l'étape 06.
    if from_stage <= 2 or (explicit_archive and from_stage <= 6 <= to_stage):
        require(archive)
    log = journal_path(root)
    run_id = str(uuid.uuid4())
    from src import acquire, harmonise, imputation, matching, profiling, validation

    harmonized = root / "data/03-harmonized/harmonized data.csv"
    matched = root / "data/04-matched/measurements_station_matched.csv"
    validated = root / "data/05-validation/measurements_validated.csv"
    final = root / "data/06-Final/measurements_imputed.csv"
    result = None
    for stage in range(from_stage, to_stage + 1):
        print(f"\n=== Étape {stage:02d} ===", flush=True)
        if stage == 1:
            acquire.acquire_all(archive, root)
        elif stage == 2:
            for country in ("NL", "BE", "FR"):
                profiling.run_profiling(archive, root, country)
            prepare_national_csvs(root, archive, log, run_id)
        elif stage == 3:
            inputs = {c: require(raw / name) for c, name in NAMES.items()}
            result = harmonise.run_harmonisation_stage(root, inputs)
            for path in result["standardised"].values():
                publish(
                    path,
                    root / "data/02-standardised" / path.name,
                    root,
                    log,
                    run_id,
                    "03_harmonisation",
                )
            publish(result["output"], harmonized, root, log, run_id, "03_harmonisation")
        elif stage == 4:
            matching.run(require(harmonized), matched)
            # Le logger historique de matching écrit en mode w : utiliser un
            # fichier de run unique et ajouter ses événements au journal commun.
            tmp = root / "logs/runs" / run_id / "matching.jsonl"
            matching.write_provenance(tmp, harmonized, matched)
            records = []
            for line in tmp.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                record.update(
                    event_id=str(uuid.uuid4()), run_id=run_id, stage="04_matching", country="ALL"
                )
                records.append(record)
            append(log, records)
        elif stage == 5:
            validation.ROOT = root
            validation.LOGS = log.parent
            validation.VALIDATION = validated.parent
            validation.MATCHING = matched.parent
            validation.IMPUTATION = final.parent
            validation.QUESTIONS = root / "data/07-questions"
            validation.main(require(matched))
        elif stage == 6:
            if not archive.is_file():
                print("Archive absente : les métadonnées FR manquantes ne seront pas complétées.")
            imputation.run_imputation_stage(root, require(validated), archive)
        elif stage == 7:
            from src import questions

            q4 = require(matched.parent / "q4_differences.csv")
            result = questions.run_questions_stage(root, require(final), require(validated), q4)
            trace(
                log,
                run_id,
                "07_questions",
                "answer_competency_questions",
                [fingerprint(p, root) for p in result["inputs"]],
                [fingerprint(p, root) for p in result["outputs"]],
                {
                    "questions": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"],
                    "tables": {k: len(v) for k, v in result["tables"].items()},
                    "measurement_column": "value",
                    "q3_window_utc": ["2021-07-10", "2021-07-26"],
                    "q5_nl_daily_series": "12h",
                },
                [
                    "Calculs repris du notebook 07 ; value conserve les mesures avant imputation.",
                    "Les pics sont des maxima observés et non des temps de propagation confirmés.",
                    "Chooz : rapprochement provisoire ; comparaison par date publiée.",
                    "Les données disponibles ne prouvent pas les valeurs publiées historiquement.",
                ],
            )
        print(f"Étape {stage:02d} terminée.", flush=True)
    print("\nJournal central :", log.resolve())
    if to_stage >= 6:
        print("Dataset final :", final)
    if to_stage == 7:
        print("Résultats Q1–Q7 :", root / "data/07-questions")
    return final if to_stage >= 6 else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--from-stage", type=int, choices=range(1, 8))
    parser.add_argument("--to-stage", type=int, choices=range(1, 8), default=7)
    args = parser.parse_args()
    try:
        run(ROOT, args.archive, args.from_stage, args.to_stage)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
