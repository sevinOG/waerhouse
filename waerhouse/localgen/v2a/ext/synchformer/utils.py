from hashlib import md5
from pathlib import Path


FNAME2LINK = {}  # Waerhouse: no download links; models come from the app's Download button only


def check_if_file_exists_else_download(path, fname2link=FNAME2LINK, chunk_size=1024):
    """Waerhouse: nothing is ever downloaded from here. A missing file is an error, so the app's Download button is
    the only thing that fetches models."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing model file: {path.name}")


def get_md5sum(path):
    hash_md5 = md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096 * 8), b''):
            hash_md5.update(chunk)
    md5sum = hash_md5.hexdigest()
    return md5sum
