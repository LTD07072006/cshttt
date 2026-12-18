"""Validate the on-disk datasets expected by CircleMatch.

This command only inspects manifests and paths; it does not download or
modify data. It is intentionally separate from the training/evaluation code
so a missing dataset is reported before a long run starts.
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath

from circlematch.datasets import (
    DATASET_FOLDERS,
    DEFAULT_DATA_ROOT,
    GSC12_LABELS,
    MSWC_EN_LABELS,
    MSWC_ES_LABELS,
)


GSC_TASKS = ("gsc_v1", "gsc_v2")
MSWC_TASKS = ("mswc_en", "mswc_es")
TASKS = GSC_TASKS + MSWC_TASKS


class Report:
    def __init__(self, name: str, root: Path) -> None:
        self.name = name
        self.root = root
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.details: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)

    def detail(self, message: str) -> None:
        self.details.append(message)

    def print(self) -> None:
        status = "FAIL" if self.errors else "PASS"
        print(f"[{status}] {self.name}: {self.root}")
        for detail in self.details:
            print(f"  - {detail}")
        for warning in self.warnings:
            print(f"  ! WARNING: {warning}")
        for error in self.errors:
            print(f"  ! ERROR: {error}")


def _read_lines(path: Path, report: Report) -> list[str]:
    if not path.is_file():
        report.error(f"missing manifest: {path.name}")
        return []
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    except UnicodeDecodeError as error:
        report.error(f"cannot read {path.name} as UTF-8: {error}")
        return []
    lines = [line for line in lines if line]
    if not lines:
        report.error(f"empty manifest: {path.name}")
    return lines


def _gsc_relative(raw: str, report: Report, manifest_name: str) -> Path | None:
    relative = PurePosixPath(raw)
    if (
        not raw
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in raw
        or ":" in raw
    ):
        report.error(f"invalid path in {manifest_name}: {raw!r}")
        return None
    return Path(*relative.parts)


def check_gsc(name: str, root: Path) -> Report:
    report = Report(name, root)
    if not root.is_dir():
        report.error("dataset directory does not exist")
        return report

    manifests = {
        "validation_list.txt": _read_lines(root / "validation_list.txt", report),
        "testing_list.txt": _read_lines(root / "testing_list.txt", report),
    }
    all_links: dict[str, str] = {}
    known_labels = set(GSC12_LABELS[2:])

    for manifest_name, lines in manifests.items():
        seen: set[str] = set()
        counts: Counter[str] = Counter()
        for raw in lines:
            relative = _gsc_relative(raw, report, manifest_name)
            if relative is None:
                continue
            normalized = relative.as_posix()
            if normalized in seen:
                report.error(f"duplicate entry in {manifest_name}: {normalized}")
            seen.add(normalized)
            previous = all_links.get(normalized)
            if previous is not None and previous != manifest_name:
                report.error(f"entry appears in both split manifests: {normalized}")
            all_links[normalized] = manifest_name
            path = root / relative
            if not path.is_file():
                report.error(f"missing audio referenced by {manifest_name}: {normalized}")
                continue
            if path.suffix.lower() != ".wav":
                report.warning(f"non-WAV entry in {manifest_name}: {normalized}")
            counts[relative.parent.name] += 1
        if lines:
            known_count = sum(counts[label] for label in known_labels)
            report.detail(f"{manifest_name}: {len(lines)} entries, {known_count} known")

    candidates = [
        path
        for path in root.glob("*/*.wav")
        if "_nohash_" in path.name and path.parent.name != "_background_noise_"
    ]
    training = [
        path for path in candidates if path.relative_to(root).as_posix() not in all_links
    ]
    if not candidates:
        report.error("no training audio found (expected *_nohash_*.wav files)")
    elif not training:
        report.error("all candidate training audio is already in validation/testing manifests")
    else:
        report.detail(f"training candidates: {len(training)} audio files")

    missing_labels = sorted(label for label in known_labels if not (root / label).is_dir())
    if missing_labels:
        report.error("missing keyword directories: " + ", ".join(missing_labels))
    return report


def _mswc_relative(raw: str, report: Report, manifest_name: str) -> PurePosixPath | None:
    value = raw.strip()
    relative = PurePosixPath(value)
    if (
        not value
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in value
        or ":" in value
    ):
        report.error(f"invalid LINK in {manifest_name}: {raw!r}")
        return None
    return relative


def check_mswc(name: str, root: Path) -> Report:
    language = name[-2:]
    labels = MSWC_EN_LABELS if language == "en" else MSWC_ES_LABELS
    language_root = root / language
    report = Report(name, root)
    if not language_root.is_dir():
        report.error(f"missing language directory: {language_root}")
        return report
    clips = language_root / "clips"
    if not clips.is_dir():
        report.error(f"missing clips directory: {clips}")

    split_names = {"training": "train", "validation": "dev", "testing": "test"}
    expected_labels = set(labels)
    for _, suffix in split_names.items():
        manifest = language_root / f"{language}_{suffix}.csv"
        if not manifest.is_file():
            report.error(f"missing manifest: {manifest.name}")
            continue
        try:
            handle = manifest.open(encoding="utf-8-sig", newline="")
        except OSError as error:
            report.error(f"cannot open {manifest.name}: {error}")
            continue
        with handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            if not {"LINK", "WORD"}.issubset(fields):
                report.error(
                    f"{manifest.name} must contain LINK and WORD columns; found {sorted(fields)}"
                )
                continue
            counts: Counter[str] = Counter()
            seen: set[str] = set()
            rows = 0
            for row in reader:
                rows += 1
                word = unicodedata.normalize("NFC", (row.get("WORD") or "").strip())
                if word not in expected_labels:
                    report.error(f"unknown WORD {word!r} in {manifest.name}")
                else:
                    counts[word] += 1
                link = _mswc_relative(row.get("LINK") or "", report, manifest.name)
                if link is None:
                    continue
                normalized = link.as_posix()
                if normalized in seen:
                    report.error(f"duplicate LINK in {manifest.name}: {normalized}")
                seen.add(normalized)
                path = clips.joinpath(*link.parts)
                if not path.is_file():
                    report.error(f"missing clip referenced by {manifest.name}: {normalized}")
            if rows == 0:
                report.error(f"empty manifest: {manifest.name}")
            missing_labels = sorted(expected_labels - set(counts))
            if missing_labels:
                report.warning(f"{manifest.name} has no examples for: {', '.join(missing_labels)}")
            report.detail(f"{manifest.name}: {rows} rows, {len(counts)}/{len(labels)} labels present")
    return report


def task_root(name: str, override: Path | None) -> Path:
    if override is not None:
        return override
    base = Path(DEFAULT_DATA_ROOT)
    candidates = [base / DATASET_FOLDERS[name]]
    if name in MSWC_TASKS:
        candidates.extend(
            (
                base / "mswc_microset" / "mswc_microset",
                base / "mswc_microset",
            )
        )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=TASKS + ("all",), default="all",
        help="dataset task to validate (default: all)",
    )
    parser.add_argument(
        "--root", type=Path,
        help="actual task root for one selected dataset; MSWC points to its shared parent",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dataset == "all" and args.root is not None:
        raise SystemExit("--root can only be used with one selected dataset")
    names = TASKS if args.dataset == "all" else (args.dataset,)
    reports = []
    for name in names:
        root = task_root(name, args.root if args.dataset != "all" else None)
        reports.append(check_gsc(name, root) if name in GSC_TASKS else check_mswc(name, root))
    for report in reports:
        report.print()
    failed = sum(bool(report.errors) for report in reports)
    if failed:
        print(f"\n{failed} dataset check(s) failed.", file=sys.stderr)
        return 1
    print(f"\nAll {len(reports)} dataset check(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
