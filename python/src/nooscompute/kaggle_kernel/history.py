"""Saved notebook sessions on this computer: ~/.local/share/nooscompute/sessions/<notebook>/<kernel run>-<number>.json and .bin"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / ".local/share/nooscompute/sessions"


class History:
    def __init__(self, notebook):
        slug = re.sub(r"[^\w.-]+", "-", Path(notebook).stem).strip("-.")[:40] or "notebook"
        self.folder = ROOT / f"{slug}-{hashlib.sha256(str(notebook).encode()).hexdigest()[:8]}"
        self.run, self.number, self.last = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}", 0, None

    def temporary(self):
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.folder, 0o700)
        path = self.folder / f"{self.run}.part"
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
        return path

    def unchanged(self, sha):
        return self.last is not None and self.last.get("sha256") == sha

    def keep(self, record, data=None):
        """data: a finished download. Without it, the record uses the same data file as the one before."""
        self.number += 1
        name = f"{self.run}-{self.number:06d}"
        if data:
            data.replace(self.folder / f"{name}.bin")
            record["data"] = f"{name}.bin"
        elif "sha256" in record:
            record["data"] = self.last["data"]
        record["at"] = datetime.now(timezone.utc).isoformat()
        part = self.temporary()
        part.write_text(json.dumps(record))
        part.replace(self.folder / f"{name}.json")
        self.last = record
        self._prune()

    def _records(self):
        return sorted(self.folder.glob("*-*-*.json"), reverse=True)

    def _prune(self):
        mine = [p for p in self._records() if p.name.startswith(self.run)]
        others = [p for p in self._records() if not p.name.startswith(self.run)]
        kept = mine[:2] + others[:1]
        for p in mine[2:] + others[1:]:
            p.unlink()
        used = {json.loads(p.read_text()).get("data") for p in kept}
        for p in self.folder.glob("*.bin"):
            if p.name not in used:
                p.unlink()

    def newest(self):
        """The newest save of this kernel, or else of an earlier one: (record, data path)."""
        records = self._records()
        for p in [p for p in records if p.name.startswith(self.run)] + records:
            try:
                record = json.loads(p.read_text())
            except ValueError:
                continue
            data = self.folder / record["data"] if record.get("data") else None
            if data is None or data.exists():
                return record, data
        return None
