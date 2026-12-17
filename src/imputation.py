"""Etape 06 : imputation par blocs. Les mesures validées restent intactes."""

import argparse
import hashlib
import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STEP_MIN = {"10min": 10, "hourly": 60, "daily": 1440}
MIN_FOLDS = 5
MIN_TRAIN = 30
MAE_LIMIT = 0.25  # fraction de l'IQR de la série, choix exploratoire
WORST_LIMIT = 0.50  # garde-fou : erreur absolue max sur les tests
MAX_HOURS = 168  # au-delà d'une semaine : pas d'imputation dans ce projet
VALIDATED = "data/05-validation/measurements_validated.csv"
OUTPUT = "data/06-Final"


def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for p in (start, *start.parents):
        if (p / "src/imputation.py").is_file():
            return p
    raise FileNotFoundError("Placer src/imputation.py à la racine du projet.")


def load_data(source):
    """Lire la sortie validée sans rejouer ni modifier la validation."""
    d = pd.read_csv(source, dtype="string", keep_default_na=False).replace("", pd.NA)
    for col in ["value", "value_raw", "latitude", "longitude"]:
        d[col] = pd.to_numeric(d[col], errors="raise")
    if d.row_id.isna().any() or d.row_id.duplicated().any():
        raise ValueError("row_id doit être unique et renseigné.")
    d["in_study_period"] = d.in_study_period.str.lower().map({"true": True, "false": False})
    if d.in_study_period.isna().any():
        raise ValueError("in_study_period invalide")
    if not {"is_repaired", "repair_reason"}.issubset(d.columns):
        raise ValueError("Entrée non validée : fournir measurements_validated.csv.")
    d["is_repaired"] = d.is_repaired.str.lower().map({"true": True, "false": False})
    if d.is_repaired.isna().any():
        raise ValueError("is_repaired invalide")
    if (d.variable.eq("discharge") & d.value.lt(0).fillna(False)).any():
        raise ValueError("Des débits négatifs restent dans value : terminer la validation.")
    return d


def make_series(d):
    """Un groupe = une série scientifique + une période. Pas de mélange F103/F128 ou NAP/TAW."""
    series = {}
    for key, g in d[d.time_step.isin(STEP_MIN)].groupby(["series_id", "period"], sort=True):
        g = g.copy()
        for c in ["station_id", "variable", "time_step", "aggregation", "unit", "height_reference"]:
            if g[c].nunique(dropna=False) != 1:
                raise ValueError(f"Série hétérogène {key}: {c}")
        daily = g.time_step.iloc[0] == "daily"
        # Les dates journalières restent des dates, et non des instants UTC inventés.
        g["clock"] = pd.to_datetime(
            g.observation_date if daily else g.time_utc, utc=True, errors="coerce", format="mixed"
        )
        g = g.sort_values("clock")
        step = STEP_MIN[g.time_step.iloc[0]]
        intervals = np.diff(g.clock.to_numpy(dtype="datetime64[ns]"))
        if g.clock.isna().any() or not (intervals == np.timedelta64(step, "m")).all():
            raise ValueError(
                f"Grille temporelle irrégulière {key}: compléter les créneaux avant imputation."
            )
        # Les valeurs suspectes ne sont pas utilisées comme vérité de test ou points d'appui.
        g["usable"] = (
            g.value.notna()
            & g.in_study_period
            & ~g.is_repaired
            & ~g.status.str.upper().isin(["SUSPECT", "MISSING"])
            & ~g.quality_flag.str.lower().isin(["suspect", "missing", "repaired_missing"])
        )
        series[key] = g
    return series


def find_gaps(series):
    rows = []
    members = {}
    for key, g in series.items():
        missing = g.value.isna().to_numpy()
        # Scinder les blocs par périmètre, pas par origine : un bloc mixte est conservé ensemble.
        scope = g.in_study_period.to_numpy(dtype=bool)
        starts = np.flatnonzero(missing & np.r_[True, (~missing[:-1]) | (scope[1:] != scope[:-1])])
        for a in starts:
            b = a + 1
            while b < len(g) and missing[b] and scope[b] == scope[a]:
                b += 1
            block = g.iloc[a:b]
            n = b - a
            step = STEP_MIN[g.time_step.iloc[0]]
            hours = n * step / 60
            neg = int(block.is_repaired.sum())
            gid = f"G{len(rows) + 1:04d}"
            fmt = lambda t: t.date().isoformat() if g.time_step.iloc[0] == "daily" else t.isoformat()
            rows.append(
                dict(
                    gap_id=gid,
                    series_id=key[0],
                    period=key[1],
                    station_id=g.station_id.iloc[0],
                    station_name=g.station_name.iloc[0],
                    country=g.country.iloc[0],
                    variable=g.variable.iloc[0],
                    time_step=g.time_step.iloc[0],
                    method=g.method.iloc[0],
                    height_reference=g.height_reference.iloc[0],
                    unit=g.unit.iloc[0],
                    start=fmt(block.clock.iloc[0]),
                    end=fmt(block.clock.iloc[-1]),
                    n_missing=n,
                    hours=hours,
                    duration_class="heures" if hours < 24 else ("jours" if hours < 168 else "semaines"),
                    original_missing=n - neg,
                    invalidated=neg,
                    in_study_period=bool(scope[a]),
                    bounded=bool(a > 0 and b < len(g) and g.usable.iloc[a - 1] and g.usable.iloc[b]),
                    start_pos=int(a),
                    stop_pos=int(b),
                )
            )
            members[gid] = block.index.to_numpy()
    columns = (
        "gap_id series_id period station_id station_name country variable time_step "
        "method height_reference unit start end n_missing hours duration_class "
        "original_missing invalidated in_study_period bounded start_pos stop_pos"
    ).split()
    return pd.DataFrame(rows, columns=columns), members


# Voisins hydrologiques directs parmi les stations de débit du jeu fourni.
NEIGHBOURS = {
    "BE:7132": ["BE:8702", "BE:5451"],
    "BE:5451": ["BE:7132"],
    "BE:8702": ["BE:7132"],
    "NL:rws:maastricht.sintpieter": ["NL:rws:eijsden.grens"],
    "NL:rws:eijsden.grens": ["NL:rws:maastricht.sintpieter"],
}


def donors_for(g, series):
    """Comparaison stricte à la même fréquence et au même instant/date publiée.
    Pas de régression sur hauteurs de référentiels différents, ni de mélange de méthodes.
    Les fenêtres exactes étant inconnues, les régressions restent empiriques.
    """
    if g.variable.iloc[0] != "discharge":
        return {}
    donors = {}
    for key, h in series.items():
        if h.station_id.iloc[0] not in NEIGHBOURS.get(g.station_id.iloc[0], []):
            continue
        if key[1] != g.period.iloc[0]:
            continue
        if any(h[c].iloc[0] != g[c].iloc[0] for c in ["variable", "time_step", "aggregation", "unit"]):
            continue
        # Ne pas mélanger les étiquettes journalières 00h et 12h.
        if g.time_step.iloc[0] == "daily":
            gt = (
                pd.to_datetime(g.time_utc, utc=True, errors="coerce", format="mixed")
                .dt.hour.dropna()
                .unique()
            )
            ht = (
                pd.to_datetime(h.time_utc, utc=True, errors="coerce", format="mixed")
                .dt.hour.dropna()
                .unique()
            )
            if len(gt) != 1 or len(ht) != 1 or gt[0] != ht[0]:
                continue
        v = (
            h.set_index("clock")
            .value.where(h.set_index("clock").usable)
            .reindex(g.clock)
            .to_numpy(dtype=float, na_value=np.nan)
        )
        donors[key[0]] = v
    return donors


def interpolate(y, a, b):
    """Interpolation linéaire sans extrapolation."""
    if a == 0 or b == len(y) or not np.isfinite(y[[a - 1, b]]).all():
        return None
    return np.linspace(y[a - 1], y[b], b - a + 2)[1:-1]


def regression(y, x, a, b):
    """Ajustement sur les points non masqués. Pas d'extrapolation du prédicteur."""
    train = np.isfinite(y) & np.isfinite(x)
    test = x[a:b]
    if train.sum() < MIN_TRAIN or not np.isfinite(test).all() or np.ptp(x[train]) == 0:
        return None
    if test.min() < x[train].min() or test.max() > x[train].max():
        return None
    slope, intercept = np.polyfit(x[train], y[train], 1)
    if slope <= 0:
        return None
    return slope * test + intercept


def test_blocks(y, n, max_folds=12):
    """Blocs complets non chevauchants, répartis sur la période.
    Deux bornes connues pour comparer les deux méthodes sur le même test.
    """
    valid = np.isfinite(y).astype(int)
    if n + 2 > len(y):
        return []
    possible = np.flatnonzero(np.convolve(valid, np.ones(n + 2, dtype=int), "valid") == n + 2) + 1
    picked = []
    last = -2
    for a in possible:
        if a > last:
            picked.append(int(a))
            last = a + n
    if len(picked) > max_folds:
        picked = [picked[i] for i in np.linspace(0, len(picked) - 1, max_folds, dtype=int)]
    return picked


def evaluate(gaps, series):
    """Une évaluation par série, période, longueur réelle. Même masque pour tous les modèles."""
    rows = []
    tests = []
    for (sid, p, n), group in gaps[(gaps.original_missing > 0) & gaps.in_study_period].groupby(
        ["series_id", "period", "n_missing"]
    ):
        g = series[(sid, p)]
        y = g.value.where(g.usable).to_numpy(dtype=float, na_value=np.nan)
        folds = test_blocks(y, int(n))
        donors = donors_for(g, series)
        finite = y[np.isfinite(y)]
        scale = float(np.quantile(finite, 0.75) - np.quantile(finite, 0.25)) if len(finite) else np.nan
        for method, donor in (
            [("interpolation", "")]
            + [("regression", k) for k in donors]
            + ([] if donors else [("regression", "")])
        ):
            errors = []
            bias = []
            complete = 0
            worst = []
            min_errors = []
            max_errors = []
            for a in folds:
                b = a + int(n)
                masked = y.copy()
                truth = y[a:b].copy()
                masked[a:b] = np.nan
                pred = (
                    interpolate(masked, a, b)
                    if method == "interpolation"
                    else (regression(masked, donors[donor], a, b) if donor else None)
                )
                if (
                    pred is None
                    or not np.isfinite(pred).all()
                    or (g.variable.iloc[0] == "discharge" and (pred < 0).any())
                ):
                    continue
                e = pred - truth
                errors.extend(abs(e))
                bias.extend(e)
                complete += 1
                worst.append(float(np.max(abs(e))))
                min_errors.append(float(pred.min() - truth.min()))
                max_errors.append(float(pred.max() - truth.max()))
                tests.append(
                    dict(
                        series_id=sid,
                        period=p,
                        n_missing=n,
                        method=method,
                        donor=donor,
                        mask_start=g.clock.iloc[a].isoformat(),
                        mask_end=g.clock.iloc[b - 1].isoformat(),
                        mae=float(np.mean(abs(e))),
                        rmse=float(np.sqrt(np.mean(e**2))),
                        max_error=worst[-1],
                    )
                )
            mae = float(np.mean(errors)) if errors else np.nan
            rmse = float(np.sqrt(np.mean(np.square(bias)))) if bias else np.nan
            maxerr = max(worst) if worst else np.nan
            ok = bool(
                len(folds) >= MIN_FOLDS
                and complete == len(folds)
                and scale > 0
                and mae <= MAE_LIMIT * scale
                and maxerr <= WORST_LIMIT * scale
            )
            why = (
                "aucun voisin compatible"
                if method == "regression" and not donor
                else "moins de 5 blocs de test"
                if len(folds) < MIN_FOLDS
                else "couverture de test insuffisante"
                if complete != len(folds)
                else "IQR nul ou seuil d’erreur dépassé"
                if not ok
                else "test accepté"
            )
            rows.append(
                dict(
                    series_id=sid,
                    station_name=g.station_name.iloc[0],
                    period=p,
                    time_step=g.time_step.iloc[0],
                    variable=g.variable.iloc[0],
                    unit=g.unit.iloc[0],
                    n_missing=n,
                    hours=int(n) * STEP_MIN[g.time_step.iloc[0]] / 60,
                    method=method,
                    donor=donor,
                    folds=len(folds),
                    completed_folds=complete,
                    coverage=complete / len(folds) if folds else 0,
                    n_test_values=len(errors),
                    iqr=scale,
                    mae=mae,
                    rmse=rmse,
                    bias=float(np.mean(bias)) if bias else np.nan,
                    max_error=maxerr,
                    mean_min_error=float(np.mean(min_errors)) if min_errors else np.nan,
                    mean_max_error=float(np.mean(max_errors)) if max_errors else np.nan,
                    mae_limit=MAE_LIMIT * scale,
                    max_error_limit=WORST_LIMIT * scale,
                    accepted=ok,
                    reason=why,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(tests)


def fill_gaps(d, series, gaps, members, evaluation):
    out = d.copy()
    out["value_imputed"] = out.value.copy()
    out["is_imputed"] = False
    for c in ["imputation_method", "imputation_donor", "imputation_gap_id"]:
        out[c] = pd.Series(pd.NA, index=out.index, dtype="string")
    decisions = []
    log = []
    for r in gaps.itertuples(index=False):
        g = series[(r.series_id, r.period)]
        a, b = r.start_pos, r.stop_pos
        idx = members[r.gap_id]
        decision = "leave_open"
        reason = "aucune méthode suffisamment fiable"
        chosen = ""
        donor = ""
        pred = None
        if not r.in_study_period:
            reason = "hors période nominale"
        elif r.invalidated:
            reason = "bloc contenant un débit invalidé : minimum Q5 sensible; origine non confirmée"
        elif r.hours > MAX_HOURS:
            reason = "absence de plus de 7 jours : pas de reconstruction retenue"
        else:
            candidates = evaluation[
                (evaluation.series_id == r.series_id)
                & (evaluation.period == r.period)
                & (evaluation.n_missing == r.n_missing)
                & evaluation.accepted
            ].sort_values(["mae", "method"])
            y = g.value.where(g.usable).to_numpy(dtype=float, na_value=np.nan)
            for e in candidates.itertuples(index=False):
                if e.method == "interpolation":
                    pred = interpolate(y, a, b)
                else:
                    x = donors_for(g, series)[e.donor]
                    pred = regression(y, x, a, b)
                if (
                    pred is None
                    or not np.isfinite(pred).all()
                    or (r.variable == "discharge" and (pred < 0).any())
                ):
                    continue
                # Ne pas inventer des extrema hors des valeurs utilisables de la période.
                finite = y[np.isfinite(y)]
                if (
                    len(finite) == 0
                    or pred.min() < finite.min() - 1e-9
                    or pred.max() > finite.max() + 1e-9
                ):
                    continue
                chosen = e.method
                donor = e.donor
                decision = "imputed"
                reason = "meilleure MAE parmi les méthodes acceptées et applicables"
                break
            if decision != "imputed" and len(candidates):
                reason = "méthodes testées mais non applicables à ce bloc (bornes, donneur ou plage)"
        out.loc[idx, "imputation_gap_id"] = r.gap_id
        if decision == "imputed":
            out.loc[idx, "value_imputed"] = pred
            out.loc[idx, "is_imputed"] = True
            out.loc[idx, "imputation_method"] = chosen
            if donor:
                out.loc[idx, "imputation_donor"] = donor
            for i, v in zip(idx, pred):
                log.append(
                    dict(
                        row_id=d.at[i, "row_id"],
                        gap_id=r.gap_id,
                        station_id=r.station_id,
                        series_id=r.series_id,
                        period=r.period,
                        observation_date=d.at[i, "observation_date"],
                        time_utc=d.at[i, "time_utc"],
                        old_value=np.nan,
                        new_value=float(v),
                        unit=r.unit,
                        method=chosen,
                        donor=donor,
                        reason=reason,
                    )
                )
        decisions.append(
            dict(
                gap_id=r.gap_id,
                decision=decision,
                imputation_method=chosen,
                donor=donor,
                reason=reason,
                n_imputed=r.n_missing if decision == "imputed" else 0,
                n_remaining=0 if decision == "imputed" else r.n_missing,
            )
        )
    decision_columns = [
        "gap_id",
        "decision",
        "imputation_method",
        "donor",
        "reason",
        "n_imputed",
        "n_remaining",
    ]
    decisions = gaps.merge(
        pd.DataFrame(decisions, columns=decision_columns), on="gap_id", validate="one_to_one"
    )
    log = pd.DataFrame(
        log,
        columns=[
            "row_id",
            "gap_id",
            "station_id",
            "series_id",
            "period",
            "observation_date",
            "time_utc",
            "old_value",
            "new_value",
            "unit",
            "method",
            "donor",
            "reason",
        ],
    )
    return out, decisions, log


METADATA_FIELDS = ["source_sha256", "source_row", "retrieved_at_utc"]


def complete_metadata(d, out, archive):
    """Récupérer les références FR dans les JSON d'origine, sans estimation statistique.
    Uniquement les cases vides, après vérification du fichier et de l'observation.
    """
    out = out.copy()
    records = []
    archive = Path(archive) if archive is not None else None
    columns = ["row_id", "column", "old_value", "new_value", "evidence", "method"]
    if archive is None or not archive.is_file():
        return out, pd.DataFrame(columns=columns)
    with zipfile.ZipFile(archive) as z:
        manifest = {
            r["file"]: r
            for r in map(json.loads, z.read("meuse_data/manifest.jsonl").decode().splitlines())
        }
        for name, g in d[d.country.eq("FR")].groupby("source_file"):
            path = "raw/FR/" + name
            raw = z.read("meuse_data/" + path)
            info = manifest[path]
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Empreinte incorrecte : {path}")
            observations = json.loads(raw)["data"]
            lookup = {
                (r["code_station"], r["grandeur_hydro_elab"], r["date_obs_elab"]): (i, r)
                for i, r in enumerate(observations)
            }
            if len(lookup) != len(observations) or len(g) != len(lookup):
                raise ValueError(f"Correspondance non unique ou couverture différente : {path}")
            for idx, row in g.iterrows():
                pos, raw_row = lookup[(row.station_id_source, row.variable_source, row.observation_date)]
                if (
                    float(row.value_raw) != float(raw_row["resultat_obs_elab"])
                    or row.quality_code != str(raw_row["code_qualification"])
                    or row.status_code != str(raw_row["code_statut"])
                    or row.method_code != str(raw_row["code_methode"])
                ):
                    raise ValueError(f"Observation source différente : {row.row_id}")
                values = [info["sha256"], str(pos), info["retrieved_at_utc"]]
                for col, val in zip(METADATA_FIELDS, values):
                    if pd.isna(row[col]):
                        out.at[idx, col] = val
                        records.append(
                            dict(
                                row_id=row.row_id,
                                column=col,
                                old_value="",
                                new_value=val,
                                evidence=f"{path}#data[{pos}] ; manifest.jsonl",
                                method="source_verifiee",
                            )
                        )
    return out, pd.DataFrame(records, columns=columns)


def metadata_review(d, out=None):
    """Séparer les absences, les inconnues explicites et les champs non applicables."""
    out = d if out is None else out
    rules = {
        "timestamp": ("non applicable", "Date seule FR : ne pas inventer une heure"),
        "time_utc": ("non applicable", "Date seule FR : ne pas inventer une heure"),
        "series_id_source": ("non fourni", "Identifiant national non fourni pour FR ; series_id existe"),
        "source_group": ("non applicable", "FR/BE : pas de groupe de mesure numéroté comme NL"),
        "repair_reason": ("non applicable", "Aucune réparation sur ces lignes"),
        "harmonisation_flags": ("non applicable", "Vide = aucune alerte enregistrée"),
        "value_raw": ("absence réelle", "Mesure absente à la source : préserver"),
        "physical_station_id": ("à confirmer", "Ne pas transformer un matching provisoire en certitude"),
        "river_km": ("à rechercher", "Réseau fluvial et référentiel de distance nécessaires"),
        "river_branch": ("à rechercher", "Libellé de branche à confirmer dans le registre"),
        "height_reference": ("à rechercher", "Zéro de hauteur non confirmé ; ne pas copier NAP ou TAW"),
        "interval_reference": ("à rechercher", "Convention temporelle non confirmée"),
        "interval_reference_raw": ("à préserver", "Information source inconnue ; ne pas réécrire"),
        "interval_start_utc": ("à rechercher", "Bornes de fenêtre non confirmées"),
        "interval_end_utc": ("à rechercher", "Bornes de fenêtre non confirmées"),
        "status": ("à préserver", "UNKNOWN est un statut, pas une mesure manquante"),
        "status_source": ("à préserver", "Ne pas inventer un statut du producteur"),
        "quality_label": ("à rechercher", "Dictionnaire officiel des codes nécessaire"),
        "status_code": ("à rechercher", "Code original non fourni"),
        "method_code": ("à rechercher", "Code original non fourni"),
        "method": ("à rechercher", "Méthode officielle non renseignée"),
        "instrument": ("à rechercher", "Instrument non renseigné"),
    }
    rows = []
    for c in d.columns:
        if c == "value":
            continue
        before = d[c].isna()
        unknown = d[c].astype("string").str.lower().isin(["unknown", "nvt"])
        after = out[c].isna()
        unknown_after = out[c].astype("string").str.lower().isin(["unknown", "nvt"])
        if not (before | unknown).any():
            continue
        filled = int((before & ~after).sum())
        decision, reason = rules.get(c, ("à rechercher", "Information source non confirmée"))
        if c in METADATA_FIELDS:
            decision = "complété" if filled else "à rechercher"
            reason = (
                "JSON et manifeste vérifiés ; correspondance exacte des observations FR"
                if filled
                else "Archive source non disponible ou aucune valeur récupérée"
            )
        rows.append(
            dict(
                column=c,
                missing_before=int(before.sum()),
                unknown_before=int(unknown.sum()),
                missing_or_unknown=int((before | unknown).sum()),
                filled=filled,
                missing_after=int(after.sum()),
                unknown_after=int(unknown_after.sum()),
                decision=decision,
                reason=reason,
            )
        )
    return pd.DataFrame(rows)


def verify(d, out, gaps, log, metadata_log=None):
    # Les seules modifications autorisées des colonnes initiales sont les cases
    # vides documentées dans metadata_log. Toutes les mesures restent intactes.
    expected = d.copy()
    if metadata_log is not None:
        ids = pd.Series(d.index, index=d.row_id)
        assert not metadata_log.duplicated(["row_id", "column"]).any()
        for r in metadata_log.itertuples(index=False):
            i = ids.loc[r.row_id]
            assert r.column in METADATA_FIELDS and pd.isna(d.at[i, r.column])
            expected.at[i, r.column] = r.new_value
    pd.testing.assert_frame_equal(expected, out[d.columns])
    assert len(out) == len(d) and out.row_id.is_unique
    assert out.is_imputed.sum() == len(log)
    assert out.loc[out.is_imputed, "value"].isna().all()
    assert out.loc[~out.is_imputed, "value_imputed"].equals(out.loc[~out.is_imputed, "value"])
    assert not out.loc[out.is_repaired, "is_imputed"].any()
    assert not out.loc[~out.in_study_period, "is_imputed"].any()
    assert not (out.variable.eq("discharge") & out.value_imputed.lt(0).fillna(False)).any()
    assert gaps.n_missing.sum() == d.value.isna().sum()
    assert gaps.n_remaining.sum() == out.value_imputed.isna().sum()
    return pd.DataFrame(
        {
            "before": d.groupby("country").value.apply(lambda x: x.isna().sum()),
            "imputed": out.groupby("country").is_imputed.sum(),
            "remaining": out.groupby("country").value_imputed.apply(lambda x: x.isna().sum()),
        }
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_results(
    root,
    source,
    d,
    out,
    gaps,
    evaluation,
    tests,
    decisions,
    log,
    meta,
    summary,
    metadata_log=None,
    archive=None,
):
    root = Path(root)
    source = Path(source)
    target = root / OUTPUT
    target.mkdir(parents=True, exist_ok=True)
    tables = {
        "measurements_imputed": out,
        "gaps_classification": gaps,
        "imputation_evaluation": evaluation,
        "imputation_test_blocks": tests,
        "gap_decisions": decisions,
        "imputation_log": log,
        "remaining_gaps": decisions[decisions.decision == "leave_open"],
        "metadata_review": meta,
        "metadata_enrichment_log": metadata_log if metadata_log is not None else pd.DataFrame(),
        "imputation_summary": summary.reset_index(),
    }
    for name, table in tables.items():
        table.to_csv(target / f"{name}.csv", index=False)
    # Journal central unique, en append. Aucune entrée fictive des étapes 04/05.
    logpath = root / "logs/provenance.jsonl"
    logpath.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    inp = {
        "path": str(source.relative_to(root)) if source.is_relative_to(root) else str(source),
        "sha256": sha(source),
    }
    params = {
        "min_folds": MIN_FOLDS,
        "min_train": MIN_TRAIN,
        "mae_fraction_iqr": MAE_LIMIT,
        "max_error_fraction_iqr": WORST_LIMIT,
        "max_hours": MAX_HOURS,
        "max_folds": 12,
    }
    operations = [
        (
            "load_validated",
            [],
            {"rows": len(d), "missing": int(d.value.isna().sum()), "repaired": int(d.is_repaired.sum())},
            ["Entrée réelle de validation fournie par le groupe. Aucun rejeu de réparation."],
        ),
        (
            "classify_gaps",
            ["gaps_classification"],
            {"gaps": len(gaps)},
            [
                "Série et période séparées; durée = nombre de créneaux × pas; dates journalières nominales."
            ],
        ),
        (
            "evaluate_block_masks",
            ["imputation_evaluation", "imputation_test_blocks"],
            params,
            [
                "Données suspectes exclues; données unvalidated utilisables comme référence imparfaite; seuils exploratoires; pas de données masquées dans le fit."
            ],
        ),
        (
            "impute_or_abstain",
            ["measurements_imputed", "gap_decisions", "imputation_log", "remaining_gaps"],
            {"imputed": len(log), "remaining": int(out.value_imputed.isna().sum())},
            [
                "Blocs invalidés ou hors période laissés ouverts; aucune extrapolation; pas de reconstruction au-delà de 7 jours."
            ],
        ),
        (
            "review_metadata",
            ["metadata_review"],
            {"columns_reviewed": len(meta)},
            ["Séparer absences, inconnues et non-applicables."],
        ),
        (
            "complete_metadata_from_source",
            ["metadata_enrichment_log"],
            {"cells_filled": len(metadata_log) if metadata_log is not None else 0},
            [
                "JSON FR vérifiés par SHA-256 ; correspondance unique station/variable/date, valeur brute et codes identiques ; positions à partir de zéro."
            ],
        ),
        (
            "verify_imputation",
            ["imputation_summary"],
            {"rows": len(out), "imputed": len(log)},
            [
                "Toutes les observations conservées ; seules les cellules de métadonnées vides et journalisées sont complétées."
            ],
        ),
    ]
    with logpath.open("a", encoding="utf-8") as f:
        for op, names, par, ass in operations:
            outputs = [
                {
                    "path": str((target / f"{n}.csv").relative_to(root)),
                    "sha256": sha(target / f"{n}.csv"),
                    "rows": len(tables[n]),
                }
                for n in names
            ]
            extra_inputs = (
                [{"path": Path(archive).name, "sha256": sha(archive)}]
                if op == "complete_metadata_from_source"
                and archive is not None
                and Path(archive).is_file()
                else []
            )
            record = dict(
                event_id=str(uuid.uuid4()),
                run_id=run_id,
                stage="06_imputation",
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                country="ALL",
                operation=op,
                inputs=[inp] + extra_inputs,
                outputs=outputs,
                parameters=par,
                assumptions=ass,
            )
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return target


def run_imputation_stage(root, source=None, archive=None):
    root = Path(root)
    source = Path(source) if source else root / VALIDATED
    d = load_data(source)
    series = make_series(d)
    gaps, members = find_gaps(series)
    evaluation, tests = evaluate(gaps, series)
    out, decisions, log = fill_gaps(d, series, gaps, members, evaluation)
    archive = Path(archive) if archive is not None else root / "Meuse_data_package.zip"
    out, metadata_log = complete_metadata(d, out, archive)
    meta = metadata_review(d, out)
    summary = verify(d, out, decisions, log, metadata_log)
    target = save_results(
        root,
        source,
        d,
        out,
        gaps,
        evaluation,
        tests,
        decisions,
        log,
        meta,
        summary,
        metadata_log,
        archive,
    )
    return target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, default=Path.cwd())
    p.add_argument("--source", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    print(run_imputation_stage(args.project_dir, args.source, args.archive))


# Figures utilisées par le notebook. Elles n'interviennent pas dans les décisions.
def plot_gaps(gaps):
    import matplotlib.pyplot as plt

    order = ["heures", "jours", "semaines"]
    stats = gaps.groupby("duration_class").n_missing.agg(["size", "sum"]).reindex(order, fill_value=0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, col, title in zip(axs, ["size", "sum"], ["Nombre de blocs", "Nombre de valeurs absentes"]):
        bars = ax.bar(order, stats[col])
        ax.bar_label(bars, padding=3)
        ax.set_title(title)
        ax.set_ylim(0, max(stats[col]) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Des blocs courts nombreux, mais des absences longues dominantes")
    fig.tight_layout()
    plt.show()


def plot_evaluation(evaluation):
    import matplotlib.pyplot as plt

    a = (
        evaluation[evaluation.station_id.eq("BE:7132")]
        if "station_id" in evaluation
        else evaluation[evaluation.station_name.eq("Amay")]
    )
    a = a.copy()
    a["model"] = np.where(
        a.method.eq("interpolation"),
        "Interpolation",
        a.donor.map({"BE:239042010": "Régression · Visé", "BE:301632010": "Régression · Chooz"}).fillna(
            "Régression · Chooz"
        ),
    )
    # Utiliser les identifiants réels des donneurs; le libellé restant est Chooz.
    a["test"] = a.period + " / " + a.n_missing.astype(str) + " h"
    p = a.pivot(index="test", columns="model", values="mae")
    p = p.reindex(a.test.drop_duplicates())
    fig, ax = plt.subplots(figsize=(10, 4))
    p.plot.bar(ax=ax, rot=0, width=0.8)
    for i, key in enumerate(p.index):
        lim = a.loc[a.test.eq(key), "mae_limit"].iloc[0]
        ax.hlines(
            lim,
            i - 0.42,
            i + 0.42,
            colors="black",
            linestyles="--",
            linewidth=1.5,
            label="Seuil MAE" if i == 0 else None,
        )
    ax.set_ylabel("MAE (m³/s)")
    ax.set_xlabel("Période / durée du bloc masqué")
    ax.set_title("Amay : comparaison sur les mêmes blocs de test")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def plot_example(out, decisions):
    import matplotlib.pyplot as plt

    selected = decisions[decisions.decision.eq("imputed")].sort_values("n_missing", ascending=False)
    if selected.empty:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, "Aucun bloc retenu pour imputation", ha="center")
        plt.show()
        return
    r = selected.iloc[0]
    g = out[out.series_id.eq(r.series_id) & out.period.eq(r.period)].copy()
    g["clock"] = pd.to_datetime(
        g.observation_date if r.time_step == "daily" else g.time_utc,
        utc=True,
        errors="coerce",
        format="mixed",
    )
    g = g.sort_values("clock")
    pos = np.flatnonzero(g.imputation_gap_id.eq(r.gap_id).fillna(False).to_numpy())
    g = g.iloc[max(0, pos[0] - 12) : min(len(g), pos[-1] + 13)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(g.clock, g.value.astype(float), "o-", markersize=3, label="Mesures disponibles")
    ax.plot(g.clock, g.value_imputed.astype(float), "--", alpha=0.7, label="Série après imputation")
    m = g.is_imputed
    ax.scatter(
        g.loc[m, "clock"],
        g.loc[m, "value_imputed"].astype(float),
        marker="x",
        s=35,
        label="Valeurs imputées",
    )
    ax.set_ylabel(r.unit)
    ax.set_title(f"{r.station_name} — {r.period}, {r.n_missing} créneaux imputés ({r.hours:g} h)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()


def plot_summary(summary):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.2))
    summary[["imputed", "remaining"]].rename(
        columns={"imputed": "Imputées", "remaining": "Laissées manquantes"}
    ).plot.barh(stacked=True, ax=ax)
    ax.set_xlabel("Nombre de valeurs")
    ax.set_title("Bilan de l’imputation par pays")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def plot_time_gaps(series, gaps, station_id, result=None):
    """Séries touchées d'une station. Les NaN interrompent réellement le trait."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    affected = gaps[gaps.station_id.eq(station_id)]
    keys = list(affected[["series_id", "period"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 2.5 * len(keys) + 0.5), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        g = series[key]
        subset = affected[affected.series_id.eq(key[0]) & affected.period.eq(key[1])]
        ax.plot(
            g.clock,
            g.value.to_numpy(dtype=float, na_value=np.nan),
            lw=1.1,
            color="#21618c",
            label="Observé",
        )
        step = pd.Timedelta(minutes=STEP_MIN[g.time_step.iloc[0]])
        for r in subset.itertuples(index=False):
            left = g.clock.iloc[r.start_pos] - step / 2
            right = g.clock.iloc[r.stop_pos - 1] + step / 2
            ax.axvspan(left, right, color="#cb493b" if r.invalidated else "#e5a23b", alpha=0.38, lw=0)
        if result is not None:
            v = result.loc[g.index]
            m = v.is_imputed.to_numpy(dtype=bool)
            ax.scatter(
                g.clock[m],
                v.loc[m, "value_imputed"].astype(float),
                s=18,
                marker="x",
                color="#15803d",
                zorder=5,
            )
        ref = g.height_reference.iloc[0]
        method = g.method.iloc[0]
        details = " · ".join(
            str(x) for x in [method, ref] if pd.notna(x) and x not in ("not_applicable", "unknown")
        )
        ax.set_title(
            f"{key[1]} — {g.variable.iloc[0]} / {g.time_step.iloc[0]} {details} | {subset.n_missing.sum()} absences",
            loc="left",
            fontsize=10,
        )
        ax.set_ylabel(g.unit.iloc[0])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Line2D([], [], color="#21618c", label="Mesures disponibles"),
        Patch(facecolor="#e5a23b", alpha=0.38, label="Absence originale"),
        Patch(facecolor="#cb493b", alpha=0.38, label="Bloc avec valeur invalidée"),
    ]
    if result is not None:
        handles.append(
            plt.Line2D([], [], marker="x", linestyle="none", color="#15803d", label="Valeur imputée")
        )
    fig.legend(handles=handles, loc="lower center", ncol=3 if result is None else 4, fontsize=8)
    fig.suptitle(str(affected.station_name.iloc[0]) + " — interruptions dans les séries", fontsize=14)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.show()


def plot_metadata(meta):
    import matplotlib.pyplot as plt

    selected = meta[meta.filled.gt(0)]
    if selected.empty:
        print("Aucune métadonnée récupérée : vérifier la disponibilité du package original.")
        return
    fig, ax = plt.subplots(figsize=(8, 2.7))
    selected.set_index("column")[["missing_before", "missing_after"]].rename(
        columns={"missing_before": "Avant", "missing_after": "Après"}
    ).plot.barh(ax=ax)
    ax.set_xlabel("Cellules vides")
    ax.set_title("Métadonnées retrouvées dans les fichiers sources")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
