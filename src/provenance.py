"""Append-only provenance for profiling, compatible with stage 01 records."""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class Provenance:
    def __init__(self, project_dir, country="NL"):
        self.root = Path(project_dir).resolve()
        self.path = self.root / "logs/provenance.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.country = country
        self.run_id = str(uuid.uuid4())

    def record(self, operation, inputs, outputs=(), parameters=None, assumptions=()):
        record = dict(
            event_id=str(uuid.uuid4()),
            run_id=self.run_id,
            stage="02_profiling",
            recorded_at_utc=datetime.now(timezone.utc).isoformat(),
            country=self.country,
            operation=operation,
            inputs=list(inputs),
            outputs=list(outputs),
            parameters=parameters or {},
            assumptions=list(assumptions),
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        return record

    def save(self, table, path):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(target, index=False)
        return {
            "path": str(path),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "rows": len(table),
        }
