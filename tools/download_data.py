"""Download CC-BY training archives from Zenodo and verify MD5."""

import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

ZENODO = "https://zenodo.org/api/records/14053985/files/{name}/content"
FILES = {
    "reg_luma_bc.tar.gz": "bc414a3bf416327c55cfe6181b66f7fd",
    "flyingarucov2.tar.gz": "d8438f39385bfc989028d9c7d70ca0be",
}
ROOT = Path(__file__).resolve().parents[1]


def verify_md5(path: Path, expected: str) -> bool:
    """Return True when the file at ``path`` hashes to ``expected`` (hex md5)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def download(name: str, dest: Path) -> None:
    print(f"downloading {name}", flush=True)
    subprocess.run(
        ["curl", "-fL", "--retry", "3", "-o", str(dest), ZENODO.format(name=name)],
        check=True,
    )


def _top_level(tf: tarfile.TarFile) -> set[str]:
    """Top-level members of the archive, ignoring the leading ``./`` some tars carry."""
    tops = set()
    for m in tf.getmembers():
        parts = [p for p in PurePosixPath(m.name).parts if p not in ("", ".")]
        if parts:
            tops.add(parts[0])
    return tops


def _extract(archive: Path, data_dir: Path) -> str:
    """Extract the archive, preferring the system ``tar`` (far faster on 1e5 small files)."""
    try:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(data_dir)], check=True)
        return "tar"
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"system tar unusable ({exc}); falling back to tarfile", flush=True)
    with tarfile.open(archive) as tf:
        tf.extractall(data_dir, filter="data")
    return "tarfile"


def extract(archive: Path, data_dir: Path) -> None:
    """Extract ``archive`` into ``data_dir`` once; reruns are a no-op."""
    with tarfile.open(archive) as tf:
        tops = _top_level(tf)
    done = all(
        (data_dir / t).exists()
        and (not (data_dir / t).is_dir() or any((data_dir / t).iterdir()))
        for t in tops
    )
    if tops and done:
        print(f"already extracted {archive.name} -> {data_dir}", flush=True)
        return
    how = _extract(archive, data_dir)
    print(f"extracted {archive.name} -> {data_dir} ({how})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["reg_luma_bc.tar.gz"])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    data = Path(args.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        if name not in FILES:
            sys.exit(f"unknown file {name}; known: {', '.join(FILES)}")
        dest = data / name
        if not dest.exists() or not verify_md5(dest, FILES[name]):
            download(name, dest)
        if not verify_md5(dest, FILES[name]):
            sys.exit(f"MD5 mismatch for {dest}")
        print(f"verified {dest}", flush=True)
        if name.endswith(".tar.gz"):
            extract(dest, data)


if __name__ == "__main__":
    main()
