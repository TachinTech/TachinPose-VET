"""Loopback web service for local TachinPose-VET batch jobs."""
import fcntl
import json
import os
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from .session import preview_mode, export_episode, relative_path, run_pipeline, session_candidate, session_files, stage_files, stereo_pairs

INPUT = Path("/inputs").resolve()
OUTPUT = Path("/output").resolve()
WORK = Path("/jobs").resolve()
DB = WORK / "queue.sqlite3"
RUNNING = ("preparing", "inferencing", "exporting")
ACTIVE = ("queued", *RUNNING)
MAX_WORKERS = max(1, min(4, int(os.environ.get("LOCAL_MAX_WORKERS", "2"))))
DEFAULT_WORKERS = max(1, min(MAX_WORKERS, int(os.environ.get("LOCAL_DEFAULT_WORKERS", "1"))))
HTML = Path(__file__).with_name("index.html")
wake = threading.Event()


@contextmanager
def database():
    with closing(sqlite3.connect(DB, timeout=30)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            yield conn


Mode = Literal["auto", "camera", "world", "vision"]


def output_dir(source, mode):
    return relative_path(OUTPUT, str(Path(source) / (mode if mode in ("camera", "vision") else "lerobot")))


def source_key(folder):
    return folder.relative_to(INPUT).as_posix()


def change(job_id, state, detail):
    with database() as conn:
        conn.execute(
            "UPDATE jobs SET state=?, detail=?, updated=? WHERE id=?",
            (state, detail, time.time(), job_id),
        )


def count_running(conn):
    return conn.execute("SELECT COUNT(*) FROM jobs WHERE state IN (?,?,?)", RUNNING).fetchone()[0]


def worker_status(conn):
    return {
        "num_workers": conn.execute("SELECT num_workers FROM worker_settings WHERE id=1").fetchone()[0],
        "default_workers": DEFAULT_WORKERS,
        "max_workers": MAX_WORKERS,
        "peak_vram_mib": int(os.environ.get("LOCAL_WORKER_PEAK_VRAM_MIB", "6850")),
        "peak_sm_percent": int(os.environ.get("LOCAL_WORKER_PEAK_SM_PERCENT", "62")),
        "running": count_running(conn),
        "queued": conn.execute("SELECT COUNT(*) FROM jobs WHERE state='queued'").fetchone()[0],
    }


def completed(dest, job_id):
    camera = dest.name in ("camera", "vision")
    marker = dest / ("local_job.json" if camera else "meta/local_job.json")
    if not marker.is_file() or not (dest / ("CameraPose.npz" if camera else "meta/info.json")).is_file():
        return False
    try:
        return json.loads(marker.read_text()).get("job_id") == job_id
    except (ValueError, OSError):
        return False


def execute(job):
    job_id = job["id"]
    job_dir = WORK / "sessions" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / "job.log").open("a", buffering=1) as log:
        dest = pending = None
        try:
            folder = relative_path(INPUT, job["source"])
            requested = job["mode"]
            files, missing = session_files(folder, INPUT, requested)
            if missing:
                raise ValueError("Input validation failed · " + ", ".join(missing))
            expected = preview_mode(folder, files, requested)
            dest = output_dir(job["source"], expected)
            if dest.exists():
                raise ValueError("Output exists. Choose a new output folder.")
            stage = job_dir / "input"
            stage_files(files, stage)
            # Vision jobs can use relative timestamps or frame-index pairing.
            pairs = None if requested == "vision" else stereo_pairs(stage)
            label = "Vision-only reconstruction" if pairs is None else f"{len(pairs):,} frames · {requested}"
            print(f"session={job['source']} {label}", file=log)
            change(job_id, "inferencing", label)
            work = job_dir / "infer"
            infer = run_pipeline(stage, work, log, requested)
            resolved = "vision" if infer.get("vision_only") else infer["mode"]
            frame_count = infer["n_frames"]
            dest = output_dir(job["source"], resolved)
            with database() as conn:
                conn.execute("UPDATE job_modes SET resolved=? WHERE id=?", (resolved, job_id))
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.parent / f".{dest.name}-{job_id}.partial"
            if resolved in ("camera", "vision"):
                change(job_id, "exporting", "Saving camera-space hand poses")
                pending.mkdir()
                shutil.copy2(work / "CameraPose.npz", pending / "CameraPose.npz")
                shutil.copy2(stage / "infer_meta.json", pending / "infer_meta.json")
                if (work / "meshes").is_dir():
                    shutil.copytree(work / "meshes", pending / "meshes")
            else:
                change(job_id, "exporting", "Aligning sensors and exporting LeRobot")
                export_episode(stage, pending, pairs, job["task"], log)
                if (work / "meshes").is_dir():
                    shutil.copytree(work / "meshes", pending / "meshes")
            result = {
                "job_id": job_id, "mode": resolved, "source": job["source"], "frames": frame_count,
                "left_valid": infer["n_left"], "right_valid": infer["n_right"],
                "release": infer["release"], "calibration_warnings": infer["calibration_source"].get("warnings", []),
                "slam_valid": infer["slam_valid_frames"], "calibration": infer["calibration_source"]["source"],
            }
            (pending / ("local_job.json" if resolved in ("camera", "vision") else "meta/local_job.json")).write_text(json.dumps(result, indent=2) + "\n")
            if dest.exists():
                raise ValueError("Output already exists")
            pending.rename(dest)
            change(job_id, "done", f"{frame_count:,} frames · {dest.name}")
        except Exception as exc:
            traceback.print_exc(file=log)
            if dest is not None and completed(dest, job_id):
                change(job_id, "done", "Exported")
            else:
                change(job_id, "failed", str(exc))
        finally:
            for directory in (pending, job_dir / "input", job_dir / "infer"):
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)


def worker(stop):
    while not stop.is_set():
        with database() as conn:
            conn.execute("BEGIN IMMEDIATE")
            job = conn.execute("""SELECT jobs.*, COALESCE(job_modes.mode, 'auto') AS mode
                                FROM jobs LEFT JOIN job_modes USING(id)
                                WHERE state='queued' ORDER BY jobs.rowid LIMIT 1""").fetchone()
            if job:
                limit = conn.execute("SELECT num_workers FROM worker_settings WHERE id=1").fetchone()[0]
                if count_running(conn) >= limit or stop.is_set():
                    job = None
                else:
                    conn.execute(
                        "UPDATE jobs SET state='preparing', detail=?, updated=? WHERE id=?",
                        ("Checking inputs and synchronization", time.time(), job["id"]),
                    )
        if job:
            try:
                execute(job)
            except OSError as exc:
                change(job["id"], "failed", str(exc))
        else:
            wake.wait(1)
            wake.clear()


@asynccontextmanager
async def lifespan(app):
    stop = threading.Event()
    with (WORK / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with database() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, task TEXT NOT NULL,
                    state TEXT NOT NULL, detail TEXT NOT NULL, updated REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS jobs_by_state ON jobs(state)")
            conn.execute("CREATE TABLE IF NOT EXISTS job_modes (id TEXT PRIMARY KEY, mode TEXT, resolved TEXT)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS worker_settings (
                    id INTEGER PRIMARY KEY CHECK (id=1), num_workers INTEGER NOT NULL
                )
            """)
            conn.execute("INSERT OR IGNORE INTO worker_settings VALUES (1, ?)", (DEFAULT_WORKERS,))
            conn.execute("UPDATE worker_settings SET num_workers=min(num_workers, ?) WHERE id=1", (MAX_WORKERS,))
            interrupted = conn.execute("SELECT jobs.*, resolved FROM jobs LEFT JOIN job_modes USING(id) WHERE state IN (?,?,?)", RUNNING).fetchall()
        for job in interrupted:
            dest = output_dir(job["source"], job["resolved"])
            if completed(dest, job["id"]):
                change(job["id"], "done", "Exported")
            else:
                change(job["id"], "failed", "Interrupted by a restart. Submit the recording again.")
            shutil.rmtree(dest.parent / f".{dest.name}-{job['id']}.partial", ignore_errors=True)
            for directory in ("input", "infer"):
                shutil.rmtree(WORK / "sessions" / job["id"] / directory, ignore_errors=True)
        for index in range(MAX_WORKERS):
            threading.Thread(target=worker, args=(stop,), name=f"local-worker-{index + 1}", daemon=True).start()
        try:
            yield
        finally:
            stop.set()
            wake.set()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class JobList(BaseModel):
    mode: Mode = "auto"
    sessions: list[str] = Field(min_length=1, max_length=500)
    task: str = Field(default="", max_length=250)


class WorkerSettings(BaseModel):
    num_workers: int = Field(ge=1, le=MAX_WORKERS, strict=True)


def check_origin(request):
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.headers['host']}":
        raise HTTPException(403, "Submit requests from the local workstation.")


def checked_folder(path):
    try:
        folder = relative_path(INPUT, path)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if not folder.is_dir():
        raise HTTPException(404, "Folder not found")
    return folder


def describe(folder, mode):
    result = {"source": source_key(folder), "missing": []}
    try:
        files, result["missing"] = session_files(folder, INPUT, mode)
        if not result["missing"]:
            result["mode"] = preview_mode(folder, files, mode)
            result["exported"] = output_dir(result["source"], result["mode"]).exists()
    except (OSError, ValueError, RuntimeError) as exc:
        result["missing"] = [str(exc)]
    return result


@app.get("/health")
def health():
    return {"ok": True, "version": os.getenv("TACHINPOSE_VERSION", "local")}


@app.get("/")
def index():
    return FileResponse(HTML)


@app.get("/api/folders")
def folders(path: str = ".", mode: Mode = "auto"):
    folder = checked_folder(path)
    children, sessions = [], []
    files = {p.name for p in folder.iterdir() if p.is_file()}
    if session_candidate(files):
        sessions.append(describe(folder, mode))
    for child in sorted(folder.iterdir()):
        if child.name.startswith(".") or not child.is_dir() or child.is_symlink():
            continue
        try:
            child_files = {p.name for p in child.iterdir() if p.is_file()}
        except PermissionError:
            continue
        if session_candidate(child_files):
            sessions.append(describe(child, mode))
        else:
            children.append({"name": child.name, "source": source_key(child)})
    return {
        "current": source_key(folder), "parent": source_key(folder.parent) if folder != INPUT else None,
        "children": children, "sessions": sessions, "host_input": os.getenv("LOCAL_INPUT_DISPLAY", ""),
        "host_output": os.getenv("LOCAL_OUTPUT_DISPLAY", ""),
    }


@app.get("/api/jobs")
def jobs():
    with database() as conn:
        rows = conn.execute("SELECT jobs.*, mode, resolved FROM jobs LEFT JOIN job_modes USING(id) ORDER BY jobs.rowid DESC LIMIT 500").fetchall()
    return [dict(row) for row in rows]


@app.get("/api/workers")
def get_workers():
    with database() as conn:
        conn.execute("BEGIN")
        return worker_status(conn)


@app.put("/api/workers")
def set_workers(payload: WorkerSettings, request: Request):
    check_origin(request)
    with database() as conn:
        conn.execute("UPDATE worker_settings SET num_workers=? WHERE id=1", (payload.num_workers,))
        status = worker_status(conn)
    wake.set()
    return status


@app.post("/api/jobs", status_code=202)
def enqueue(payload: JobList, request: Request):
    check_origin(request)
    candidates, errors = {}, []
    for name in payload.sessions:
        try:
            folder = checked_folder(name)
            desc = describe(folder, payload.mode)
            if desc["missing"]:
                raise ValueError("Input validation failed · " + ", ".join(desc["missing"]))
            if desc.get("exported"):
                raise ValueError("Output exists")
            candidates[desc["source"]] = desc["mode"]
        except (HTTPException, ValueError) as exc:
            errors.append({"source": name, "reason": exc.detail if isinstance(exc, HTTPException) else str(exc)})
    accepted = []
    with database() as conn:
        conn.execute("BEGIN IMMEDIATE")
        active = {row["source"] for row in conn.execute(
            "SELECT source FROM jobs WHERE state IN (?,?,?,?)", ACTIVE
        )}
        for source in sorted(candidates):
            if source in active or output_dir(source, candidates[source]).exists():
                errors.append({"source": source, "reason": "Already queued or exported"})
                continue
            job_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?)",
                (job_id, source, payload.task.strip(), "queued", "Queued", time.time()),
            )
            conn.execute("INSERT INTO job_modes VALUES (?,?,?)", (job_id, payload.mode, candidates[source]))
            accepted.append({"id": job_id, "source": source, "mode": candidates[source]})
    wake.set()
    return {"accepted": accepted, "skipped": errors}


@app.get("/api/jobs/{job_id}/log")
def log_tail(job_id: str):
    if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
        raise HTTPException(404, "Job not found")
    log = WORK / "sessions" / job_id / "job.log"
    if not log.is_file():
        return {"text": "The log will be available when processing starts."}
    with log.open("rb") as file:
        file.seek(max(log.stat().st_size - 16000, 0))
        return {"text": file.read(16000).decode("utf-8", errors="replace")}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
