"""Package a built engine-server into a release archive with a SHA-256 sidecar.

Usage:
  python scripts/package_release.py --binary PATH --target TRIPLE --out DIR

Writes, into DIR:
  engine-server-<target>.zip      (Windows targets) or engine-server-<target>.tar.gz
  <archive>.sha256                one line, `<hex>  <archive file name>`

The archive holds the binary plus LICENSE-APACHE and LICENSE-MIT, nothing else.
The asset name has no version in it, so `releases/latest/download/<name>` always
resolves, which is what `scripts/install.py --prebuilt` relies on. Timestamps and
owners are normalised so packaging the same binary twice gives the same bytes.
Standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LICENSES = ("LICENSE-APACHE", "LICENSE-MIT")
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def archive_name(target: str) -> str:
    return f"engine-server-{target}" + (".zip" if "windows" in target else ".tar.gz")


def binary_name(target: str) -> str:
    return "engine-server.exe" if "windows" in target else "engine-server"


def members(binary: Path, target: str) -> list[tuple[str, bytes, int]]:
    """(name inside the archive, bytes, unix mode) for every file to ship."""
    items = [(binary_name(target), binary.read_bytes(), 0o755)]
    for name in LICENSES:
        items.append((name, (ROOT / name).read_bytes(), 0o644))
    return items


def write_zip(path: Path, items: list[tuple[str, bytes, int]]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data, mode in items:
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (mode | 0o100000) << 16
            archive.writestr(info, data)


def write_tar_gz(path: Path, items: list[tuple[str, bytes, int]]) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data, mode in items:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            compressed.write(buffer.getvalue())


def package(binary: Path, target: str, out: Path) -> tuple[Path, Path]:
    if not binary.is_file():
        raise SystemExit(f"ERROR: {binary} is not a file")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / archive_name(target)
    items = members(binary, target)
    (write_zip if archive.suffix == ".zip" else write_tar_gz)(archive, items)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    sidecar = out / (archive.name + ".sha256")
    sidecar.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    return archive, sidecar


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--target", required=True, help="Rust target triple, e.g. x86_64-unknown-linux-gnu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive, sidecar = package(args.binary, args.target, args.out)
    print(f"{archive.name}  {archive.stat().st_size} bytes")
    print(sidecar.read_text(encoding="utf-8").strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
