"""Keeps chosen parts of the notebook's folder the same on this computer and in the session."""

import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from . import remote

MAX_FILE = 200 << 20
MAX_PUSH = 1 << 30


class Sync:
    def __init__(self, root, connection, say):
        self.root, self.connection, self.say = Path(root).resolve(), connection, say
        self.paths, self.base, self.told = [], {}, set()
        self.cache = Path.home() / ".cache/nooscompute"  # Not /tmp, which is often small.
        self.cache.mkdir(parents=True, exist_ok=True)

    def add(self, path):
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise ValueError(f"{path} is outside the notebook's folder, {self.root}.")
        if not full.exists():
            raise ValueError(f"{path} does not exist.")
        relative = full.relative_to(self.root).as_posix()
        if relative not in self.paths:
            self.paths.append(relative)

    def _temporary(self):
        handle, name = tempfile.mkstemp(dir=self.cache)
        os.close(handle)
        return Path(name)

    def _small(self, files, direction):
        for name in [n for n, (size, _) in files.items() if size > MAX_FILE]:
            size = files.pop(name)[0]
            if name not in self.told:
                self.told.add(name)
                self.say(f"Not {direction} automatically, {size >> 20} MB: {name}"
                         + (f"  (get it with: %kaggle pull {name})" if direction == "copied back" else "  (use a Kaggle dataset)"))
        return files

    async def push(self):
        """Sends local files that changed since the last sync."""
        if not self.paths:
            return
        now = remote.scan(self.root, self.paths)
        changed = self._small({n: s for n, s in now.items() if self.base.get(n, (None,))[0] != s}, "sent")
        total = sum(s for s, _ in changed.values())
        if total > MAX_PUSH:
            raise ValueError(f"{total >> 20} MB would be sent. Sync a smaller folder, or use a Kaggle dataset for large data.")
        if not changed:
            return
        package = self._temporary()
        try:
            remote.pack(self.root, list(changed), package)
            await self.connection.upload(package, self._progress("Sending", package.stat().st_size))
        finally:
            package.unlink()
        there = await self.connection.call("_unpack", list(changed))
        for n, s in changed.items():
            self.base[n] = (s, there.get(n))
        self.say(f"Sent {len(changed)} file{'s' * (len(changed) != 1)} to {self.connection.name} ({_size(total)}).")

    async def pull(self):
        """Fetches files that the session created or changed."""
        if not self.paths:
            return
        there = await self.connection.call("scan", ".", self.paths)
        changed = self._small({n: s for n, s in there.items() if self.base.get(n, (None, None))[1] != s}, "copied back")
        if changed:
            await self._fetch(changed)

    async def fetch(self, path):
        """Fetches named files of any size."""
        there = await self.connection.call("scan", ".", [path])
        if not there:
            raise ValueError(f"{path} does not exist in the {self.connection.name} session.")
        await self._fetch(there)

    async def _fetch(self, files):
        package = self._temporary()
        try:
            await self.connection.download(list(files), package, self._progress("Receiving", sum(s for s, _ in files.values())))
            here, saved = remote.scan(self.root, self.paths), []
            with tarfile.open(package) as tar:
                for item in tar:
                    target = self._target(item, files)
                    if target is None:
                        continue
                    known, mine = self.base.get(item.name, (None, None))[0], here.get(item.name)
                    if mine is None and target.exists():
                        s = target.stat()
                        mine = [s.st_size, s.st_mtime_ns]
                    kept = mine is not None and mine != known
                    if kept:
                        target = target.with_name(f"{target.stem}.from-kaggle{target.suffix}")
                        self.say(f"{item.name} also changed on this computer; the {self.connection.name} version is saved as {target.name}.")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    part = target.with_name(target.name + ".part")
                    with tar.extractfile(item) as source, part.open("wb") as f:
                        while data := source.read(1 << 20):
                            f.write(data)
                    part.replace(target)
                    s = target.stat()
                    self.base[item.name] = (mine if kept else [s.st_size, s.st_mtime_ns], files[item.name])
                    if kept:
                        # Already known, so the next push does not send the copy back.
                        self.base[target.relative_to(self.root).as_posix()] = ([s.st_size, s.st_mtime_ns], None)
                    saved.append(item.name)
        finally:
            package.unlink()
        shown = ", ".join(saved[:5]) + (f" and {len(saved) - 5} more" if len(saved) > 5 else "")
        self.say(f"Saved on this computer: {shown}")

    def _target(self, item, files):
        name = PurePosixPath(item.name)
        if not item.isfile() or item.name not in files or name.is_absolute() or ".." in name.parts:
            return None
        target = self.root / name
        # A local symlink must not redirect the write outside the notebook's folder.
        return target if target.parent.resolve().is_relative_to(self.root) and not target.is_symlink() else None

    def _progress(self, word, size):
        last = [0]

        def show(done, total):
            if size > 20 << 20 and done * 10 // total > last[0]:
                last[0] = done * 10 // total
                self.say(f"{word}: {last[0] * 10}% of {_size(total)}")
        return show


def _size(n):
    return f"{n / 2**20:.1f} MB" if n >= 1 << 20 else f"{n / 1024:.1f} KB"
