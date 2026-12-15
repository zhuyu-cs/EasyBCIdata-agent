"""``middle_process/search/ledger.jsonl`` — one row per decoder training of a candidate."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

LEDGER = "ledger.jsonl"


class Ledger:
    def __init__(self, search_dir: Any):
        self.path = Path(search_dir) / LEDGER
        self.rows: List[Dict[str, Any]] = []
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))

    def append(self, row: Dict[str, Any]) -> Dict[str, Any]:
        row = {"seq": len(self.rows) + 1, **row}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.rows.append(row)
        return row

    def find(self, cand: str, seed: int, fidelity: str) -> Optional[Dict[str, Any]]:
        for r in reversed(self.rows):
            if (r.get("cand_id"), r.get("seed"), r.get("fidelity")) == (cand, seed, fidelity):
                return r
        return None

    def candidates(self) -> List[str]:
        return list(dict.fromkeys(r["cand_id"] for r in self.rows if r.get("cand_id")))
