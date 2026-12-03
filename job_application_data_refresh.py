"""Refresh tracker matches using saved categorization results only.

Only the API-free matcher is imported. No categorization, merger, credentials,
API clients, or network requests are part of this update path.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import match_job_application_to_job_posting as matching


@dataclass(frozen=True)
class MatchingPaths:
    tracker: Path
    postings: Path
    categorizations: Path
    aliases: Path
    output: Path

    @classmethod
    def for_project(cls, root: Path) -> "MatchingPaths":
        root = root.resolve()
        return cls(root / "data/Job Applications (2026) - Applications.csv",
                   root / "data/combined_job_descriptions.txt",
                   root / "data/job_archetypes_llm.csv",
                   root / "data/company_aliases.json", root / "data/tracked_jobs_enriched.csv")

    @property
    def state(self) -> Path:
        return self.output.with_name(self.output.name + ".match-state.json")

    @property
    def lock(self) -> Path:
        return self.output.with_name(self.output.name + ".match.lock")

    @property
    def inputs(self) -> dict[str, Path]:
        return {"tracker": self.tracker, "postings": self.postings,
                "categorizations": self.categorizations, "aliases": self.aliases,
                "matching_code": Path(matching.__file__).resolve(),
                "refresh_code": Path(__file__).resolve()}


class MatchingBusyError(RuntimeError):
    """Another dashboard session or process is already refreshing this output."""


class DataChangingError(OSError):
    """An input changed during a read or matching run; retry after it settles."""


@dataclass(frozen=True)
class MatchingRefresh:
    refreshed: bool
    output_version: str


def file_version(path: Path) -> str:
    before = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    after = path.stat()
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise DataChangingError(f"The file is still being updated: {path.name}")
    return digest


def observed_data_revision(paths: MatchingPaths) -> str:
    """Include missing files so creating or restoring one triggers another check."""
    revisions = {}
    for name, path in {**paths.inputs, "output": paths.output}.items():
        try:
            revisions[name] = file_version(path)
        except OSError as exc:
            revisions[name] = type(exc).__name__
    return hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()


@contextmanager
def _output_lock(path: Path):
    """An OS lock releases automatically if a process exits or is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise MatchingBusyError("Application matching is already in progress.") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise MatchingBusyError("Application matching is already in progress.") from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _input_versions(paths: MatchingPaths) -> dict[str, str]:
    return {name: file_version(path) for name, path in paths.inputs.items()}


def _run_local_matching(paths: MatchingPaths, destination: Path) -> None:
    postings = list(matching.parse_source(paths.postings))
    with paths.categorizations.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {str(meta["Posting ID"]): meta for meta, _ in postings}
    ids = [row.get("Posting ID", "") for row in rows]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError("Saved categorization IDs must match the saved job postings. No categorization was run.")
    for row in rows:
        if any(row.get(key) != expected[row["Posting ID"]][key]
               for key in ("Company", "Job title", "Application date")):
            raise ValueError("Saved categorization metadata differs from the job postings. No categorization was run.")
    args = SimpleNamespace(source=paths.postings, tracker=paths.tracker,
                           aliases=paths.aliases, tracker_output=destination)
    matching.link_tracker(args, postings, rows)


def _write_state(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".match-state-", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, sort_keys=True, indent=2)
        handle.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def refresh_application_matches(paths: MatchingPaths) -> MatchingRefresh:
    """Reuse saved results; atomically publish only a successful, stable refresh."""
    if paths.output.resolve() in {path.resolve() for path in paths.inputs.values()}:
        raise ValueError("The enriched output must be different from every matching input.")
    with _output_lock(paths.lock):
        versions = _input_versions(paths)
        try:
            state = json.loads(paths.state.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                state = {}
        except (OSError, ValueError):
            state = {}
        if state.get("schema") == 1 and state.get("inputs") == versions and paths.output.exists():
            output_version = file_version(paths.output)
            if state.get("output") == output_version:
                return MatchingRefresh(False, output_version)
        with tempfile.NamedTemporaryFile(dir=paths.output.parent, prefix=".matching-",
                                         suffix=".csv", delete=False) as handle:
            temporary_output = Path(handle.name)
        try:
            _run_local_matching(paths, temporary_output)
            if _input_versions(paths) != versions:
                raise DataChangingError("The application data changed during matching. The update will be retried.")
            output_version = file_version(temporary_output)
            os.replace(temporary_output, paths.output)
            _write_state(paths.state, {"schema": 1, "inputs": versions, "output": output_version})
            return MatchingRefresh(True, output_version)
        finally:
            temporary_output.unlink(missing_ok=True)
