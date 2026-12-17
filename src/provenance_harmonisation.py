"""Adapter les traces du notebook au journal central append-only."""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def artifact(path, root):
    path = Path(path)
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def append_records(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def event(run_id, country, operation, inputs, outputs, parameters, assumptions, recorded_at=None):
    return {
        "event_id": str(uuid.uuid4()),
        "run_id": run_id,
        "stage": "03_harmonisation",
        "recorded_at_utc": recorded_at or datetime.now(timezone.utc).isoformat(),
        "country": country,
        "operation": operation,
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters,
        "assumptions": assumptions,
    }


def merge_run_logs(root, run_id, run_dir, schema_output, report, assumptions_path):
    records = []
    for line in (run_dir / "provenance_task2.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        records.append(
            event(
                run_id,
                r["country"],
                r["operation"],
                r["inputs"],
                r["outputs"],
                {**r["parameters"], "source_csv": r["source_csv"], "phase": "standardisation"},
                r["assumptions"],
                r["recorded_at_utc"],
            )
        )
    records.append(
        event(
            run_id,
            "ALL",
            "write_common_schema",
            ["data/interim/standardised/" + c + "_standardised.csv" for c in ("BE", "FR", "NL")],
            [str(schema_output.relative_to(root))],
            {"artifact": artifact(schema_output, root)},
            [],
        )
    )
    for line in (run_dir / "harmonisation_provenance.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        params = dict(r["params"])
        inputs = params.pop("inputs", [])
        outputs = params.pop("outputs", [])
        country = params.pop("country", "ALL")
        hypotheses = params.pop("assumptions", {})
        records.append(
            event(
                run_id,
                country,
                r["operation"],
                inputs,
                outputs,
                {
                    **params,
                    "phase": "harmonisation",
                    "step": r["step"],
                    "rows_in": r["rows_in"],
                    "rows_out": r["rows_out"],
                },
                [f"{k}: {v}" for k, v in hypotheses.items()],
                r["ts_utc"],
            )
        )
    records.append(
        event(
            run_id,
            "ALL",
            "write_reports",
            [],
            [str(p.relative_to(root)) for p in (report, assumptions_path)],
            {
                "artifacts": [artifact(p, root) for p in (report, assumptions_path)],
                "run_logs": str(run_dir.relative_to(root)),
            },
            [],
        )
    )
    append_records(root / "logs/provenance.jsonl", records)
