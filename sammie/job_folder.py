"""
Folder of jobs shared by the stations that send projects and the machines that render them.

This file is the same in RotoRenderQueue and in Sammie-Roto-2, and only needs Python. Everything is
done with files, so any network folder works, and nothing depends on the clocks of the computers:

    roto-jobs.json              Marks the folder, with the version of this format
    paused                      While it exists, no machine takes new jobs
    incoming/<id>/              A job that is still being copied. Ignored
    jobs/<id>/
        job.json                Who sent it, its input file and what it needs. It never changes
        <input>                 The .sammie project
        claim-1/, claim-2/...   One for each time that a machine took the job. The last one is valid
            status.json         Written only by that machine: state, progress, and a beat that changes
        cancel-<n>, retry-<n>   Requests about claim n (0: not taken yet)
        priority                Number. The highest goes first
        output/                 The result. When rendering again, the old one becomes replaced-<n>/
    workers/<id>.json           Written by each machine while it runs, with a beat too

A machine takes a job by creating the next claim folder: that only works for one of them.
"""
from __future__ import annotations

import getpass
import json
import os
import platform
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

VERSION = 1
MARKER = "roto-jobs.json"
BEAT_SECONDS = 15  # How often a machine shows that it is alive
SILENCE_SECONDS = 180  # Without a new beat for this long, its job is given to another one
MAX_ABANDONED = 3  # A job that stops this many machines in a row is not tried again
FINISHED = ("completed", "failed", "review", "cancelled")
ID_PATTERN = re.compile(r"[A-Za-z0-9][\w.-]*")


class JobFolderError(Exception):
    """The folder cannot be used. The message is for the user, and can be translated with its parts."""

    def __init__(self, text: str, **values: object):
        super().__init__(text.format(**values))
        self.text = text
        self.values = values


def write_json(path: Path, data: object) -> None:
    """Replace a file at once, so that nobody reads it half written."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:  # Windows: somebody is reading it
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, object]:
    """The content of a file, or an empty dict if it does not exist or is not valid."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def user_name() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return ""


@dataclass
class Job:
    id: str
    path: Path
    info: dict[str, object]
    claim: int = 0  # Number of the last claim
    status: dict[str, object] = field(default_factory=dict)  # Of the last claim
    abandoned: int = 0  # Claims in a row that never finished, without counting the last one
    cancel: bool = False
    retry: bool = False
    priority: int = 0

    @property
    def name(self) -> str:
        return str(self.info.get("name") or self.id)

    @property
    def input(self) -> Path:
        return self.path / str(self.info.get("input"))

    @property
    def needs(self) -> dict[str, object]:
        needs = self.info.get("needs")
        return needs if isinstance(needs, dict) else {}

    @property
    def state(self) -> str:
        """waiting, running, completed, failed, review or cancelled."""
        if self.claim == 0:
            return "cancelled" if self.cancel else "waiting"
        state = self.status.get("state")
        if state in FINISHED:
            return "waiting" if self.retry else str(state)
        if state == "interrupted":  # The machine was stopped in an orderly way
            return "cancelled" if self.cancel else "waiting"
        return "running"

    @property
    def output(self) -> Path | None:
        """Where the result is, as this computer sees it."""
        if self.status.get("state") != "completed":
            return None
        return Path(str(self.status.get("output_dir") or self.path / "output"))


class Beats:
    """Tells how long something has been silent, measured here because the clocks may differ."""

    def __init__(self) -> None:
        self.seen: dict[str, tuple[object, float, float]] = {}

    def silence(self, key: str, beat: object) -> float:
        """Seconds with the same beat. They only count while somebody goes on looking."""
        now = time.monotonic()
        known, since, looked = self.seen.get(key, (None, now, now))
        # After a pause, maybe because the network failed for everybody, there was no chance to see a new one
        if known != beat or now - looked > SILENCE_SECONDS / 3:
            since = now
        self.seen[key] = (beat, since, now)
        return now - since


class JobFolder:
    def __init__(self, root: str | Path, create: bool = False):
        self.root = Path(root).expanduser()
        self.jobs_dir = self.root / "jobs"
        self.incoming_dir = self.root / "incoming"
        self.workers_dir = self.root / "workers"
        self.paused_file = self.root / "paused"
        self._infos: dict[str, dict[str, object]] = {}  # What never changes is only read once
        self._finished: dict[tuple[str, int], dict[str, object]] = {}
        try:
            if not self.root.is_dir():
                raise JobFolderError("The folder does not exist: {path}", path=self.root)
            marker = self.root / MARKER
            if not marker.exists():
                if not create:
                    raise JobFolderError("This is not a folder of render jobs: {path}", path=self.root)
                if any(self.root.iterdir()):
                    raise JobFolderError("A new folder of render jobs must be empty: {path}", path=self.root)
                write_json(marker, {"version": VERSION})
            version = read_json(marker).get("version")
            if version != VERSION:
                raise JobFolderError(
                    "The folder of render jobs is from another version ({version}): {path}",
                    version=version, path=self.root)
            for folder in (self.jobs_dir, self.incoming_dir, self.workers_dir):
                folder.mkdir(exist_ok=True)
        except OSError as exc:
            raise JobFolderError("The folder of render jobs cannot be used: {error}", error=exc) from exc

    # ---- Sending ----

    @property
    def reachable(self) -> bool:
        """False if the network folder is not there now."""
        try:
            return read_json(self.root / MARKER).get("version") == VERSION
        except OSError:
            return False

    def begin(self, name: str) -> Path:
        """Create the folder where the input of a new job is written. Its name is the id of the job."""
        clean = re.sub(r"[^\w.-]+", "_", name, flags=re.ASCII).strip("._-")[:60] or "clip"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = self.incoming_dir / f"{stamp}-{clean}-{uuid.uuid4().hex[:6]}"
        path.mkdir()
        return path

    def submit(self, folder: Path, name: str, input_name: str, **info: object) -> str:
        """Send the job of begin(), once its input is complete. Returns its id."""
        write_json(folder / "job.json", {
            "version": VERSION, "name": name, "input": input_name, "size": (folder / input_name).stat().st_size,
            "user": user_name(), "station": platform.node(),
            "submitted_at": datetime.now(timezone.utc).isoformat(), **info,
        })
        os.rename(folder, self.jobs_dir / folder.name)
        return folder.name

    def discard(self, folder: Path) -> None:
        """Delete a job that was not sent."""
        if folder.parent == self.incoming_dir:
            shutil.rmtree(folder, ignore_errors=True)

    # ---- Looking ----

    def read(self, job_id: str) -> Job | None:
        path = self.jobs_dir / job_id
        if not ID_PATTERN.fullmatch(job_id):
            return None
        info = self._infos.get(job_id) or read_json(path / "job.json")
        name = info.get("input")
        if not isinstance(name, str) or Path(name).name != name or "\\" in name:
            return None
        self._infos[job_id] = info
        try:
            names = {entry.name for entry in os.scandir(path)}
        except (FileNotFoundError, NotADirectoryError):
            return None
        claims = sorted(int(n[6:]) for n in names if n.startswith("claim-") and n[6:].isdigit())
        last = claims[-1] if claims else 0
        job = Job(job_id, path, info, last, cancel=f"cancel-{last}" in names, retry=f"retry-{last}" in names)
        if last:
            job.status = self._status(job_id, last)
            for number in reversed(claims[:-1]):
                if self._status(job_id, number).get("state", "running") != "running":
                    break
                if f"retry-{number}" in names:
                    break
                job.abandoned += 1
        if "priority" in names:
            try:
                job.priority = int((path / "priority").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return job

    def _status(self, job_id: str, claim: int) -> dict[str, object]:
        status = self._finished.get((job_id, claim))
        if status is None:
            status = read_json(self.jobs_dir / job_id / f"claim-{claim}" / "status.json")
            if status.get("state") in FINISHED:
                self._finished[job_id, claim] = status
        return status

    def jobs(self) -> list[Job]:
        """Every job, in the order in which they are rendered."""
        jobs = [self.read(entry.name) for entry in os.scandir(self.jobs_dir) if not entry.name.startswith(".")]
        return sorted((job for job in jobs if job is not None), key=lambda job: (-job.priority, job.id))

    def workers(self) -> list[dict[str, object]]:
        workers = [read_json(path) for path in sorted(self.workers_dir.glob("*.json"))]
        return [worker for worker in workers if worker.get("id")]

    @property
    def paused(self) -> bool:
        return self.paused_file.exists()

    # ---- Asking ----

    def cancel(self, job: Job) -> None:
        (job.path / f"retry-{job.claim}").unlink(missing_ok=True)
        (job.path / f"cancel-{job.claim}").touch()

    def retry(self, job: Job) -> None:
        """Render again a job that finished, was cancelled or was abandoned too many times."""
        (job.path / f"cancel-{job.claim}").unlink(missing_ok=True)
        (job.path / f"retry-{job.claim}").touch()

    def delete(self, job: Job) -> None:
        """Delete a job with its project and its result."""
        folder = self.incoming_dir / f"{job.id}.deleted-{uuid.uuid4().hex[:6]}"
        os.rename(job.path, folder)  # so that no machine takes it meanwhile
        shutil.rmtree(folder)

    def set_priority(self, job: Job, priority: int) -> None:
        write_json(job.path / "priority", priority)

    def pause(self, paused: bool) -> None:
        if paused:
            self.paused_file.touch()
        else:
            self.paused_file.unlink(missing_ok=True)

    # ---- Rendering ----

    def claim(self, job: Job, status: dict[str, object]) -> Path | None:
        """Take a job. Returns the folder of the claim, or None if another machine was faster."""
        path = job.path / f"claim-{job.claim + 1}"
        try:
            path.mkdir()
        except FileExistsError:
            return None
        except FileNotFoundError:
            if not self.reachable:
                raise
            return None  # it was deleted
        write_json(path / "status.json", status)
        return path

    def is_last_claim(self, claim: Path) -> bool:
        """False if another machine took the job because this one was silent for too long."""
        numbers = [int(entry.name[6:]) for entry in os.scandir(claim.parent)
                   if entry.name.startswith("claim-") and entry.name[6:].isdigit()]
        return max(numbers, default=0) == int(claim.name[6:])


def accepts(worker: dict[str, object], needs: dict[str, object]) -> bool:
    """Whether a machine can render a job with those needs."""
    models, model = worker.get("models"), needs.get("model")
    if isinstance(models, list) and models and model and model not in models:
        return False
    limit, resolution = worker.get("max_resolution"), needs.get("resolution")
    return not (isinstance(limit, int) and limit > 0 and isinstance(resolution, int) and resolution > limit)
