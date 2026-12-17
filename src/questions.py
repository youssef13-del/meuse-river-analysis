"""Questions Q1–Q7 : calculs du notebook 07, sans dépendance à Colab.
Les mesures utilisées sont celles de la colonne value, comme dans le notebook.
Les résultats ne modifient jamais les tables des étapes précédentes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .matching import BE, FR


def chooz_differences(pairs):
    """Keep only the Chooz pair and always subtract Hub'Eau from SPW."""
    forward = pairs.a.eq(BE) & pairs.b.eq(FR)
    reverse = pairs.a.eq(FR) & pairs.b.eq(BE)
    result = pairs.loc[forward | reverse, ["period", "difference"]].copy()
    delta = pd.to_numeric(result["difference"])
    result["difference"] = delta.where(forward, -delta)
    return result.dropna(subset=["difference"])


def run_questions_stage(root, final_path=None, validated_path=None, q4_path=None, output_dir=None):
    """Recalculer les sept réponses, exporter les tableaux et quatre figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    root = Path(root).resolve()
    output_dir = Path(output_dir or root / "data/07-questions")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "06_imputation/measurements_imputed.csv": Path(
            final_path or root / "data/06-Final/measurements_imputed.csv"
        ),
        "05_validation/measurements_validated.csv": Path(
            validated_path or root / "data/05-validation/measurements_validated.csv"
        ),
        "04_matching/q4_differences.csv": Path(q4_path or root / "data/04-matched/q4_differences.csv"),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Entrée manquante pour Q1–Q7 : {path}")
    tables, artifacts = {}, []

    def lire(nom, **options):
        return pd.read_csv(paths[nom], low_memory=False, **options)

    def export(name, frame):
        tables[name] = frame
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        artifacts.append(path)

    # Q1 : pics de crue
    final = lire(
        "06_imputation/measurements_imputed.csv",
        usecols=[
            "station_id",
            "time_utc",
            "value",
            "variable",
            "aggregation",
            "time_step",
            "period",
            "study_date",
            "method",
            "in_study_period",
            "timestamp_raw",
        ],
    )
    final["heure"] = pd.to_datetime(final.time_utc, format="mixed", utc=True)
    final["jour"] = pd.to_datetime(final.study_date, format="%Y-%m-%d", errors="coerce")

    dossier_graph = output_dir / "figures"
    dossier_graph.mkdir(parents=True, exist_ok=True)
    bleu, vert, violet, orange, gris = "#1c5487", "#00776b", "#795087", "#a85120", "#4f6272"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#25384a",
            "axes.titlecolor": "#25384a",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
        }
    )

    noms = {
        "FR:B315002001": "Stenay",
        "FR:B720000002": "Chooz France",
        "BE:8702": "Chooz SPW",
        "BE:7132": "Amay",
        "BE:5451": "Visé",
        "BE:8001": "Namur",
        "NL:rws:eijsden.grens": "Eijsden",
        "NL:rws:maastricht.sintpieter": "Maastricht Sint Pieter",
        "NL:rws:borgharen.boven": "Borgharen",
    }

    def montre(fig, nom, source):
        fig.supxlabel(source, x=0.012, ha="left", fontsize=8, color=gris)
        chemin = dossier_graph / nom
        fig.savefig(chemin, dpi=155, bbox_inches="tight", pad_inches=0.13)
        plt.close(fig)
        artifacts.append(chemin)

    def type_date(ax, debut, fin, intervalle):
        ax.set_xlim(pd.Timestamp(debut), pd.Timestamp(fin))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=intervalle))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.grid(axis="y", alpha=0.22)

    p1 = final[final.period.eq("P1") & final.variable.eq("discharge") & final.in_study_period]
    specs = [
        ("Chooz France", "FR:B720000002", "daily", None),
        ("Chooz SPW", "BE:8702", "hourly", None),
        ("Amay", "BE:7132", "hourly", None),
        ("Visé", "BE:5451", "hourly", None),
        ("Eijsden", "NL:rws:eijsden.grens", "10min", "other:F216"),
        ("Maastricht F103", "NL:rws:maastricht.sintpieter", "10min", "other:F103"),
        ("Maastricht F128", "NL:rws:maastricht.sintpieter", "10min", "other:F128"),
    ]
    series, pics = {}, {}
    for nom, station, pas, methode in specs:
        s = p1[p1.station_id.eq(station) & p1.time_step.eq(pas)]
        if methode:
            s = s[s.method.eq(methode)]
        if pas == "daily":
            s = s[s.aggregation.eq("max")]
        s = s.sort_values(["heure", "jour"])
        if not s.value.notna().any():
            raise ValueError(f"Aucune observation de débit disponible pour {nom} en P1.")
        pic = s.loc[s.value.idxmax()]
        series[nom], pics[nom] = s, pic

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.35), sharey=True, layout="constrained")
    panneaux = [
        ("SPW · par heure", [("Chooz SPW", bleu, "-"), ("Amay", vert, "-"), ("Visé", violet, "-")]),
        (
            "Pays-Bas · toutes les 10 minutes",
            [("Eijsden", orange, "-"), ("Maastricht F103", bleu, "-"), ("Maastricht F128", gris, "--")],
        ),
    ]
    for ax, (titre, lignes) in zip(axes, panneaux):
        for nom, couleur, style in lignes:
            s = series[nom]
            ax.plot(s.heure, s.value, color=couleur, ls=style, lw=1.8, label=nom)
            ax.scatter(
                pics[nom].heure, pics[nom].value, color=couleur, edgecolor="white", s=36, zorder=5
            )
        ax.set_title(titre, loc="left", weight="bold", fontsize=10)
        ax.set_ylim(bottom=0)
        type_date(ax, "2021-07-14", "2021-07-17T23:59", 1)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    axes[0].set_ylabel("Débit (m³/s)")
    axes[1].set_xlabel("Date en UTC")
    montre(
        fig, "01_pics_de_crue.png", "Source : measurements_imputed.csv · Les points marquent les pics."
    )

    # Q1 : tableau
    def tableau_pics(pics):
        lignes = []
        for station, pic in pics.items():
            date = (
                pic.heure.strftime("%d/%m %H:%M")
                if pd.notna(pic.heure)
                else pic.jour.strftime("%d/%m") + ", heure inconnue"
            )
            lignes.append([station, date, round(pic.value, 3)])
        return pd.DataFrame(lignes, columns=["Station", "Pic (UTC)", "Débit (m³/s)"])

    export("q1_peaks", tableau_pics(pics))

    # Q2 : rapport des maxima
    def comparer_pics(pics):
        chooz = pics["Chooz France"].value
        maastricht = pics["Maastricht F103"].value
        return pd.DataFrame(
            {
                "Chooz France (m³/s)": [chooz],
                "Maastricht F103 (m³/s)": [maastricht],
                "Rapport (%)": [round(100 * chooz / maastricht, 2) if maastricht else np.nan],
            }
        )

    export("q2_peak_ratio", comparer_pics(pics))

    # Q3 : interruptions
    valide = lire(
        "05_validation/measurements_validated.csv",
        usecols=[
            "station_id",
            "time_utc",
            "value",
            "is_repaired",
            "method",
            "time_step",
            "height_reference",
            "period",
            "variable",
        ],
    )
    valide["heure"] = pd.to_datetime(valide.time_utc, format="mixed", utc=True)

    debut, fin = pd.Timestamp("2021-07-10", tz="UTC"), pd.Timestamp("2021-07-26", tz="UTC")
    fenetre = valide[
        valide.period.eq("P1") & valide.heure.ge(debut) & valide.heure.lt(fin) & valide.value.isna()
    ]
    heights = fenetre.variable.eq("water_level")
    maastricht = (
        fenetre.station_id.eq("NL:rws:maastricht.sintpieter")
        & fenetre.variable.eq("discharge")
        & fenetre.time_step.eq("10min")
    )
    groupes = [
        (
            "Namur · hauteur horaire",
            heights & fenetre.station_id.eq("BE:8001") & fenetre.time_step.eq("hourly"),
            "1h",
            bleu,
        ),
        (
            "Eijsden · hauteur TAW",
            heights
            & fenetre.time_step.eq("10min")
            & fenetre.station_id.eq("NL:rws:eijsden.grens")
            & fenetre.height_reference.eq("TAW"),
            "10min",
            bleu,
        ),
        ("Maastricht · débit F128", maastricht & fenetre.method.eq("other:F128"), "10min", bleu),
        (
            "Maastricht · débit F103",
            maastricht & fenetre.method.eq("other:F103") & fenetre.is_repaired,
            "10min",
            orange,
        ),
    ]
    trous = []
    for pos, (nom, masque, pas, couleur) in enumerate(groupes):
        heures = fenetre.loc[masque, "heure"].sort_values().reset_index(drop=True)
        intervalle = pd.Timedelta(pas)
        for _, bloc in heures.groupby(heures.diff().ne(intervalle).cumsum()):
            a, b = bloc.iloc[0], bloc.iloc[-1] + intervalle
            trous.append((pos, nom, a, b, len(bloc), couleur))

    fig, ax = plt.subplots(figsize=(9.2, 2.42), layout="constrained")
    for y, _ in enumerate(groupes):
        ax.hlines(y, debut, fin, color="#e1e8ed", lw=3, zorder=1)
    for pos, _, a, b, _, couleur in trous:
        ax.hlines(pos, a, b, color=couleur, lw=5, zorder=3)
        if b - a <= pd.Timedelta("30min"):
            ax.scatter(a, pos, marker="|", s=100, linewidths=1.7, color=couleur, zorder=5)
    ax.set_xlim(debut, fin)
    ax.set_yticks(range(4), [x[0] for x in groupes])
    ax.set_ylim(3.55, -0.5)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.grid(axis="x", alpha=0.24)
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], color=bleu, lw=4, label="Valeur absente"),
            Line2D([], [], color=orange, marker="|", ls="", label="Valeur retirée"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    montre(
        fig,
        "02_trous_de_mesure.png",
        "Source : measurements_validated.csv · Les traits courts sont agrandis pour être visibles.",
    )

    # Q3 : tableau des blocs
    def tableau_trous(trous):
        lignes = [
            [
                serie,
                debut.strftime("%d/%m %H:%M"),
                fin.strftime("%d/%m %H:%M"),
                (fin - debut) // pd.Timedelta(minutes=1),
            ]
            for _, serie, debut, fin, _, _ in trous
        ]
        return pd.DataFrame(lignes, columns=["Série", "Début UTC", "Fin UTC", "Durée (min)"])

    export("q3_gaps", tableau_trous(trous))
    export(
        "q3_gap_summary",
        tables["q3_gaps"].groupby("Série", sort=False, as_index=False)["Durée (min)"].sum(),
    )

    # Q4 : comparaison des producteurs
    ecarts = chooz_differences(lire("04_matching/q4_differences.csv"))

    fig, ax = plt.subplots(figsize=(9.2, 2.9), layout="constrained")
    rng = np.random.default_rng(54)
    for y, (period, color) in enumerate([("P1", bleu), ("P2", vert)]):
        s = ecarts.loc[ecarts.period.eq(period), "difference"]
        ax.scatter(
            s,
            y + rng.uniform(-0.22, 0.22, len(s)),
            color=color,
            s=21,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.35,
        )
        if not s.empty:
            ax.vlines(s.mean(), y - 0.28, y + 0.28, color=color, lw=2.5)
    ax.axvline(0, color=gris, ls="--", lw=1)
    ax.set_yticks([0, 1], ["Juillet 2021", "Juillet–août 2022"])
    ax.set_ylim(1.48, -0.48)
    ax.set_xlabel("Débit SPW moins débit Hub’Eau (m³/s)")
    ax.grid(axis="x", alpha=0.22)
    montre(
        fig,
        "03_ecarts_a_chooz.png",
        "Source : q4_differences.csv · Un point = un jour. Le trait de couleur marque la moyenne.",
    )

    # Q4 : tableau
    def resumer_ecarts(ecarts):
        ecart = ecarts.difference
        bilan = ecart.groupby(ecarts.period).agg(["size", "mean", "min", "max"]).round(2)
        bilan = bilan.rename(index={"P1": "Juillet 2021", "P2": "Juillet–août 2022"})
        bilan.columns = ["Jours", "Écart moyen (m³/s)", "Écart min.", "Écart max."]
        return bilan.rename_axis("Période").reset_index()

    export("q4_differences_summary", resumer_ecarts(ecarts))

    # Q5 : comparaison amont–aval
    p2 = final[final.period.eq("P2") & final.in_study_period & final.variable.eq("discharge")].copy()
    jour = p2[p2.time_step.eq("daily") & p2.aggregation.eq("mean")].copy()
    est_minuit = jour.station_id.str.startswith("NL") & jour.timestamp_raw.str.contains(
        "T00:00:", na=False
    )
    jour = jour[~est_minuit].copy()

    wide = jour.pivot(index="jour", columns="station_id", values="value").sort_index()
    paires = [("BE:7132", "BE:5451"), ("NL:rws:eijsden.grens", "NL:rws:maastricht.sintpieter")]
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 3.55), sharex=True, layout="constrained")
    for ax, (amont, aval) in zip(axes, paires):
        s = wide[[amont, aval]].dropna()
        baisse = s[aval].lt(s[amont])
        ax.vlines(s.index[baisse], s.loc[baisse, aval], s.loc[baisse, amont], color="#df914e", lw=1.15)
        ax.plot(s.index, s[amont], label=noms[amont], color=bleu, lw=1.4)
        ax.plot(s.index, s[aval], label=noms[aval], color=vert, lw=1.4)
        ax.set_title(
            f"{noms[amont]} → {noms[aval]} : débit plus bas {baisse.sum()} jours sur {len(s)}",
            loc="left",
            fontsize=9,
            weight="bold",
        )
        ax.set_ylabel("m³/s")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
        type_date(ax, "2022-07-01", "2022-08-31", 10)
    montre(
        fig,
        "04_debits_de_secheresse.png",
        "Source : measurements_imputed.csv · Un trait orange signale une baisse vers l’aval.",
    )

    # Q5 : minima mensuels
    def minima_mensuels(jour):
        mesures = jour.dropna(subset=["value"])
        mois = mesures.jour.dt.month
        indices = mesures.groupby([mesures.station_id, mois]).value.idxmin()
        bas = mesures.loc[indices, ["station_id", "jour", "value"]].copy()
        bas["station_id"] = bas.station_id.map(noms)
        bas["jour"] = bas.jour.dt.strftime("%d/%m/%Y")
        return bas.rename(columns={"station_id": "Station", "jour": "Date", "value": "Débit (m³/s)"})

    export("q5_monthly_minima", minima_mensuels(jour).reset_index(drop=True))
    export(
        "q5_downstream_comparison",
        pd.DataFrame(
            [
                {
                    "Amont": noms[a],
                    "Aval": noms[b],
                    "Jours comparables": len(wide[[a, b]].dropna()),
                    "Jours avec débit inférieur en aval": int((wide[b] < wide[a]).sum()),
                }
                for a, b in paires
            ]
        ),
    )

    # Q6 : conductivité
    def mesures_conductivite():
        colonnes = ["station_name", "variable", "time_utc", "value", "unit"]
        mesures = lire("06_imputation/measurements_imputed.csv", usecols=colonnes)
        return mesures.loc[
            mesures.variable.eq("conductivity"), ["station_name", "time_utc", "value", "unit"]
        ].rename(
            columns={
                "station_name": "Station",
                "time_utc": "Date UTC",
                "value": "Valeur",
                "unit": "Unité",
            }
        )

    export("q6_conductivity", mesures_conductivite().reset_index(drop=True))

    # Q7 : mesures à 18 h UTC
    def mesures_a_18h():
        colonnes = [
            "station_name",
            "time_utc",
            "variable",
            "method",
            "height_reference",
            "value",
            "unit",
            "retrieved_at_utc",
        ]
        mesures = lire("06_imputation/measurements_imputed.csv", usecols=colonnes)
        heures = pd.to_datetime(mesures.time_utc, format="mixed", utc=True)
        instant = pd.Timestamp("2021-07-15 18:00", tz="UTC")
        resultat = mesures.loc[heures.eq(instant) & mesures.value.notna()].copy()
        type_mesure = resultat.variable.map({"discharge": "Débit", "water_level": "Hauteur"})
        methode = resultat.method.map({"other:F103": "F103", "other:F128": "F128"})
        reference = resultat.height_reference.where(
            resultat.variable.eq("water_level") & resultat.height_reference.isin(["NAP", "TAW"])
        )
        resultat["Mesure"] = (type_mesure + " " + methode.fillna(reference).fillna("")).str.strip()
        resultat["Téléchargement"] = pd.to_datetime(
            resultat.retrieved_at_utc, utc=True, format="mixed"
        ).dt.strftime("%d/%m/%Y")
        return resultat[["station_name", "Mesure", "value", "unit", "Téléchargement"]].rename(
            columns={"station_name": "Station", "value": "Valeur", "unit": "Unité"}
        )

    export("q7_snapshot", mesures_a_18h().reset_index(drop=True))

    # Les réponses qualitatives restent conditionnées par les limites des sources.
    return {"tables": tables, "outputs": artifacts, "inputs": list(paths.values())}
