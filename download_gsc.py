"""Download and unpack an official Google Speech Commands release."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR.parent / "DATA"
URLS = {
    "v0.01": "https://download.tensorflow.org/data/speech_commands_v0.01.tar.gz",
    "v0.02": "https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=tuple(URLS), default="v0.02")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--skip-if-present", action="store_true")
    return parser.parse_args(argv)


def _download(url: str, destination: Path) -> None:
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        raise FileExistsError(f"partial download already exists: {partial}")
    request = urllib.request.Request(url, headers={"User-Agent": "CircleMatch dataset downloader"})
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0") or 0)
        received = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            received += len(chunk)
            if total:
                print(f"\r  {received / 1024**2:.1f}/{total / 1024**2:.1f} MiB", end="", flush=True)
            else:
                print(f"\r  {received / 1024**2:.1f} MiB", end="", flush=True)
    print()
    partial.replace(destination)


def _safe_member_path(member_name: str) -> PurePosixPath:
    relative = PurePosixPath(member_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe archive path: {member_name!r}")
    return relative


def _extract(archive: Path, target: Path) -> None:
    staging = target.with_name(target.name + ".extracting")
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, mode="r:gz") as handle:
            for member in handle.getmembers():
                relative = _safe_member_path(member.name)
                destination = staging.joinpath(*relative.parts)
                if member.issym() or member.islnk():
                    raise ValueError(f"links are not allowed in archive: {member.name!r}")
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise ValueError(f"unsupported archive member: {member.name!r}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = handle.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read archive member: {member.name!r}")
                with source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
        if not (staging / "validation_list.txt").is_file() or not (staging / "testing_list.txt").is_file():
            raise ValueError("archive does not look like Speech Commands")
        staging.replace(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = args.data_root.resolve()
    target = data_root / f"speech_commands_{args.version}"
    archive = data_root / f"speech_commands_{args.version}.tar.gz"
    data_root.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if args.skip_if_present:
            print(f"Already present: {target}")
            return 0
        raise FileExistsError(f"target already exists: {target}")
    if archive.exists():
        raise FileExistsError(f"archive already exists: {archive}")

    success = False
    try:
        _download(URLS[args.version], archive)
        _extract(archive, target)
        success = True
    except Exception as error:
        print(f"Download failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        if success and archive.is_file() and not args.keep_archive:
            archive.unlink()

    task = "gsc_v1" if args.version == "v0.01" else "gsc_v2"
    print(f"Extracted {args.version} to {target}")
    print(f"Next: python check_data.py --dataset {task}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
