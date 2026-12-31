"""Download one GGUF into the models folder. Never deletes or moves a file that is already there."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import quote

import requests

from waerhouse.providers.base import USER_AGENT

_CHUNK = 1024 * 1024


class DownloadError(Exception):
    """A plain reason the download did not finish. outcome is start/saved/failed/cancelled/gated/refused."""

    def __init__(self, message: str, *, outcome: str = "failed"):
        super().__init__(message)
        self.outcome = outcome


def _cancelled(cancel) -> bool:
    if cancel is None:
        return False
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    if callable(cancel):
        return bool(cancel())
    return False


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _audit(repo: str, filename: str, size: int, outcome: str, *, required: bool) -> None:
    from waerhouse.safety.audit import record

    record("gguf_download", required=required, repo=repo, file=filename, size=int(size or 0), outcome=outcome)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _quarantine(part: Path) -> None:
    """Move a bad .part aside as .part.bad (replacing an older .bad), so the next try starts from zero.

    Only this download's own partial file is touched; a finished model is never moved or deleted.
    """
    if not part.name.endswith(".part"):
        return
    bad = part.with_name(part.name + ".bad")
    try:
        part.replace(bad)
    except OSError:
        try:
            part.unlink()
        except OSError:
            pass


def download(repo, file, dest_dir, expected_size, expected_sha256, progress=None, cancel=None, *, session=None):
    """Stream one .gguf from Hugging Face into dest_dir. Returns the finished path.

    A failed audit writes nothing. Cancel keeps the .part. A bad checksum leaves the .part and does not
    write the final file. Nothing that is already in the folder is deleted or replaced.
    """
    filename = Path(str(file or "")).name
    if filename != str(file or "").strip() or not filename.lower().endswith(".gguf") or ".." in filename:
        raise DownloadError("Only a .gguf file can be downloaded.", outcome="refused")
    repo = str(repo or "").strip().strip("/")
    if not repo or ".." in repo.split("/"):
        raise DownloadError("The download needs a Hugging Face repo name.", outcome="refused")
    from waerhouse.localgen.models import models_dir

    root = models_dir() / "gguf"
    try:
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
    except OSError as exc:
        raise DownloadError("The models folder could not be created.", outcome="failed") from exc
    folder = Path(dest_dir).expanduser()
    try:
        resolved = folder.resolve()
    except OSError as exc:
        raise DownloadError("Choose a file inside the models folder.", outcome="refused") from exc
    if resolved != root and not _inside(resolved, root):
        raise DownloadError("Choose a file inside the models folder.", outcome="refused")
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadError("The models folder could not be created.", outcome="failed") from exc
    final = folder / filename
    part = folder / f"{filename}.part"
    if not _inside(final, root) or not _inside(part, root):
        raise DownloadError("Choose a file inside the models folder.", outcome="refused")
    size = int(expected_size or 0)
    _audit(repo, filename, size, "start", required=True)  # a failed audit raises: nothing is downloaded
    if final.is_file():
        raise DownloadError("That model is already in the models folder.", outcome="refused")
    from waerhouse.localgen.models import free_disk_gb

    need = size + (1024 ** 3)
    free = int(float(free_disk_gb(folder) or 0) * (1024 ** 3))
    if free < need:
        _audit(repo, filename, size, "failed", required=False)
        raise DownloadError("Not enough free disk. Free some space and try again.", outcome="failed")
    digest = str(expected_sha256 or "").strip().lower()
    if len(digest) != 64:
        raise DownloadError("The download needs a checksum.", outcome="refused")
    url = f"https://huggingface.co/{quote(repo, safe='/')}/resolve/main/{quote(filename)}"
    own_session = session is None
    session = session or requests.Session()
    outcome = "failed"
    try:
        headers = {"User-Agent": USER_AGENT}
        existing = part.stat().st_size if part.is_file() else 0
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            response = session.get(url, headers=headers, stream=True, timeout=(15, 120), allow_redirects=True)
        except Exception as exc:
            outcome = "failed"
            raise DownloadError("The download failed. Try again.", outcome="failed") from exc
        status = int(getattr(response, "status_code", 0) or 0)
        if status == 416 and existing > 0:
            # The .part already holds every byte (or more). Check it instead of failing on every retry.
            close = getattr(response, "close", None)
            if callable(close):
                close()
            if _sha256(part) == digest:
                if final.is_file():
                    outcome = "refused"
                    raise DownloadError("That model is already in the models folder.", outcome="refused")
                part.replace(final)
                outcome = "saved"
                return final
            _quarantine(part)
            existing = 0
            headers.pop("Range", None)
            try:
                response = session.get(url, headers=headers, stream=True, timeout=(15, 120), allow_redirects=True)
            except Exception as exc:
                outcome = "failed"
                raise DownloadError("The download failed. Try again.", outcome="failed") from exc
        try:
            status = int(getattr(response, "status_code", 0) or 0)
            if status in {401, 403}:
                outcome = "gated"
                raise DownloadError("This model is gated or needs a Hugging Face login.", outcome="gated")
            if status not in {200, 206}:
                outcome = "failed"
                raise DownloadError("The download failed. Try again.", outcome="failed")
            mode = "ab" if status == 206 and existing else "wb"
            done = existing if mode == "ab" else 0
            total = size or done
            with part.open(mode) as handle:
                for chunk in response.iter_content(_CHUNK):
                    if _cancelled(cancel):
                        outcome = "cancelled"
                        raise DownloadError("Download cancelled.", outcome="cancelled")
                    if not chunk:
                        continue
                    handle.write(chunk)
                    done += len(chunk)
                    if progress is not None:
                        try:
                            progress(done, total or done)
                        except Exception:
                            pass
                    if _cancelled(cancel):
                        outcome = "cancelled"
                        raise DownloadError("Download cancelled.", outcome="cancelled")
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        if _cancelled(cancel):
            outcome = "cancelled"
            raise DownloadError("Download cancelled.", outcome="cancelled")
        if not part.is_file():
            outcome = "failed"
            raise DownloadError("The download failed. Try again.", outcome="failed")
        got = _sha256(part)
        if got != digest:
            _quarantine(part)  # resuming these bytes would fail the same way forever
            outcome = "failed"
            raise DownloadError("The file's checksum did not match. Try again.", outcome="failed")
        if final.is_file():
            outcome = "refused"
            raise DownloadError("That model is already in the models folder.", outcome="refused")
        part.replace(final)
        outcome = "saved"
        return final
    finally:
        if own_session:
            try:
                session.close()
            except Exception:
                pass
        if outcome != "start":
            try:
                _audit(repo, filename, size, outcome, required=False)
            except Exception:
                pass
