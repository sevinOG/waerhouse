"""An exclusive lock on Eche's data folder, so a second Waerhouse or an old Eche GUI cannot share it."""

from __future__ import annotations

import os
from pathlib import Path


class DataLock:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._fh = None

    def acquire(self) -> bool:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / ".waerhouse.lock"
        try:
            fh = open(path, "a+b")
        except OSError:
            return False
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()
