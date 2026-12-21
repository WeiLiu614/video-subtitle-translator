"""FastAPI backend for the SubGen local Web UI."""

from __future__ import annotations

import asyncio
import errno
import json
import mimetypes
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from subgen import __version__
from subgen.audio import FFmpegNotFoundError, find_ffmpeg
from subgen.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL,
    SUPPORTED_AUDIO_EXTENSIONS,
    SUPPORTED_SUBTITLE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    WHISPER_MODEL_CHOICES,
    configure_model_cache,
    get_model_cache_dir,
    load_settings,
)
from subgen.hardware import detect_hardware, has_module
from subgen.models import PipelineConfig, ProgressEvent, SubtitleSegment
from subgen.pipeline import run_pipeline
from subgen.srt import render_srt, render_vtt, write_srt

STATIC_DIR = Path(__file__).parent / "static"
UPLOAD_ROOT = Path.cwd() / ".subgen_uploads"
SUPPORTED_PICKER_EXTENSIONS = (
    SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS | SUPPORTED_SUBTITLE_EXTENSIONS
)


def _open_native_file_dialog(initial_dir: str | None = None) -> str | None:
    """Open the host OS native file chooser dialog and return the chosen absolute path, or None if cancelled."""
    system = platform.system()

    if system == "Darwin":
        prompt = "选择视频、音频或 .srt 字幕文件"
        loc_clause = ""
        if initial_dir:
            p = Path(initial_dir).expanduser()
            if p.is_dir():
                escaped = str(p).replace("\\", "\\\\").replace('"', '\\"')
                loc_clause = f' default location POSIX file "{escaped}"'
        script = f'activate\nPOSIX path of (choose file with prompt "{prompt}"{loc_clause})'
        proc = subprocess.run(
            ["osascript", "-e", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            chosen = proc.stdout.strip()
            return chosen or None
        if "-128" in proc.stderr or "User canceled" in proc.stderr:
            return None
        raise RuntimeError(proc.stderr.strip() or "Failed to open macOS Finder file dialog.")

    if system == "Windows":
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            raise RuntimeError("PowerShell is not available to open the Windows file picker.")
        exts = ";".join(f"*{ext}" for ext in sorted(SUPPORTED_PICKER_EXTENSIONS))
        init_ps = ""
        if initial_dir:
            p = Path(initial_dir).expanduser()
            if p.is_dir():
                escaped = str(p).replace("'", "''")
                init_ps = f"$dlg.InitialDirectory = '{escaped}';"
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;"
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog;"
            "$dlg.Title = '选择视频、音频或 .srt 字幕文件';"
            f"$dlg.Filter = 'Media & Subtitles ({exts})|{exts}|All Files (*.*)|*.*';"
            f"{init_ps}"
            "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
        )
        proc = subprocess.run(
            [powershell, "-NoProfile", "-STA", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            chosen = proc.stdout.strip()
            return chosen or None
        raise RuntimeError(proc.stderr.strip() or "Failed to open Windows file dialog.")

    # Linux / other desktop OS fallbacks
    if shutil.which("zenity"):
        proc = subprocess.run(
            ["zenity", "--file-selection", "--title=选择视频、音频或 .srt 字幕文件"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

    if shutil.which("kdialog"):
        proc = subprocess.run(
            ["kdialog", "--getopenfilename", initial_dir or str(Path.home())],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askopenfilename(
            title="选择视频、音频或 .srt 字幕文件",
            initialdir=initial_dir or str(Path.home()),
        )
        root.destroy()
        return chosen or None
    except Exception as exc:
        raise RuntimeError(f"Native file picker is unavailable on this system: {exc}") from exc


def _list_fs_roots() -> list[dict[str, str]]:
    """Return quick-access local directories for the built-in Web file browser."""
    roots: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(label: str, path: Path) -> None:
        try:
            resolved = path.expanduser().resolve()
            key = str(resolved)
            if key not in seen and resolved.exists() and resolved.is_dir():
                seen.add(key)
                roots.append({"label": label, "path": key})
        except OSError:
            return

    home = Path.home()
    add("当前工作目录", Path.cwd())
    if platform.system() == "Darwin":
        volumes = Path("/Volumes")
        try:
            if volumes.is_dir():
                for vol in sorted(volumes.iterdir(), key=lambda p: p.name.lower()):
                    try:
                        if vol.is_dir() and not vol.name.startswith("."):
                            add(f"磁盘: {vol.name}", vol)
                    except OSError:
                        continue
        except OSError:
            pass
    elif platform.system() == "Windows":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = Path(f"{letter}:\\")
            try:
                if drive.exists():
                    add(f"磁盘 {letter}:", drive)
            except OSError:
                continue

    add("主目录 (Home)", home)
    for folder_name, label in (
        ("Movies", "影片 (Movies)"),
        ("Videos", "视频 (Videos)"),
        ("Downloads", "下载 (Downloads)"),
        ("Desktop", "桌面 (Desktop)"),
    ):
        add(label, home / folder_name)

    return roots


@dataclass
class JobRecord:
    """In-memory state for a Web UI subtitle generation job."""

    job_id: str
    filename: str
    input_path: Path
    output_srt_path: Path | None = None
    bilingual: bool = True
    status: Literal["queued", "running", "completed", "error"] = "queued"
    stage: str = "preparing"
    progress: float = 0.0
    message: str = "Queued..."
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    detected_language: str | None = None
    duration: float | None = None
    created_at: float = field(default_factory=time.time)
    segments: list[SubtitleSegment] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def is_media(self) -> bool:
        return self.input_path.suffix.lower() not in SUPPORTED_SUBTITLE_EXTENSIONS

    def push_event(self, event: ProgressEvent) -> None:
        with self.lock:
            self.stage = event.stage
            self.progress = event.progress
            self.message = event.message
            self.detail = dict(event.detail)
            self.events.append(event.model_dump())

    def to_list_item(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "filename": self.filename,
                "status": self.status,
                "stage": self.stage,
                "progress": self.progress,
                "message": self.message,
                "detail": dict(self.detail),
                "error": self.error,
                "detected_language": self.detected_language,
                "created_at": self.created_at,
                "segment_count": len(self.segments),
            }

    def to_summary(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "filename": self.filename,
                "status": self.status,
                "stage": self.stage,
                "progress": self.progress,
                "message": self.message,
                "detail": dict(self.detail),
                "error": self.error,
                "detected_language": self.detected_language,
                "duration": self.duration,
                "created_at": self.created_at,
                "output_srt_path": str(self.output_srt_path) if self.output_srt_path else None,
                "media_available": self.is_media and self.input_path.exists(),
                "segments": [s.model_dump(exclude={"words"}) for s in self.segments],
            }


class SegmentUpdateItem(BaseModel):
    index: int
    translated_text: str


class SegmentsUpdatePayload(BaseModel):
    segments: list[SegmentUpdateItem]


def _cleanup_stale_uploads(storage_root: Path, keep_job_ids: set[str] | None = None) -> None:
    """Remove temporary uploaded media copies from old/inactive jobs so disk space never fills up."""
    if not storage_root.exists():
        return
    keep = keep_job_ids or set()
    for entry in storage_root.iterdir():
        if not entry.is_dir() or entry.name in keep:
            continue
        for child in entry.iterdir():
            if child.is_file() and child.suffix.lower() not in SUPPORTED_SUBTITLE_EXTENSIONS:
                child.unlink(missing_ok=True)
        # Remove directory if empty (or only macOS AppleDouble files left)
        remaining = [p for p in entry.iterdir() if not p.name.startswith("._")]
        if not remaining:
            shutil.rmtree(entry, ignore_errors=True)


def create_app(upload_root: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    configure_model_cache()
    app = FastAPI(title="SubGen Web UI", version=__version__)
    jobs: dict[str, JobRecord] = {}
    storage_root = upload_root or UPLOAD_ROOT
    _cleanup_stale_uploads(storage_root)

    app.state.jobs = jobs
    app.state.upload_root = storage_root

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def no_cache_ui_assets(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        settings = load_settings()
        hw = detect_hardware()
        try:
            ffmpeg_path = find_ffmpeg()
        except FFmpegNotFoundError:
            ffmpeg_path = None

        return {
            "version": __version__,
            "apple_silicon": hw.is_apple_silicon,
            "hardware": hw.model_dump(),
            "model_cache_dir": str(get_model_cache_dir()) if get_model_cache_dir() else None,
            "ffmpeg_available": ffmpeg_path is not None,
            "asr_backends": {
                "mlx": has_module("mlx_whisper"),
                "faster_whisper": has_module("faster_whisper"),
                "openvino": has_module("openvino_genai"),
            },
            "whisper_models": WHISPER_MODEL_CHOICES,
            "defaults": {
                "asr_backend": settings.default_asr_backend,
                "whisper_model": settings.default_whisper_model,
                "translator": settings.default_translator,
                "gemini_model": settings.default_gemini_model or DEFAULT_GEMINI_MODEL,
                "openai_model": settings.default_openai_model or DEFAULT_OPENAI_MODEL,
                "openai_base_url": settings.openai_base_url or "",
            },
            "api_keys_configured": {
                "gemini": bool(settings.gemini_api_key),
                "openai": bool(settings.openai_api_key),
            },
        }

    @app.post("/api/pick-file")
    async def pick_local_file(initial_dir: str | None = Query(default=None)) -> dict[str, Any]:
        try:
            chosen = await asyncio.to_thread(_open_native_file_dialog, initial_dir)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not chosen:
            return {"cancelled": True, "path": None, "name": None, "size": None}

        resolved = Path(chosen).expanduser().resolve()
        if not resolved.exists() or not resolved.is_file():
            raise HTTPException(status_code=400, detail=f"所选文件不存在：{resolved}")
        return {
            "cancelled": False,
            "path": str(resolved),
            "name": resolved.name,
            "size": resolved.stat().st_size,
        }

    @app.get("/api/fs/roots")
    def get_fs_roots() -> dict[str, Any]:
        return {"roots": _list_fs_roots()}

    @app.get("/api/fs/list")
    def list_fs_directory(
        path: str = Query(default=""),
        show_all: bool = Query(default=False),
    ) -> dict[str, Any]:
        target = Path(path).expanduser() if path.strip() else Path.cwd()
        try:
            resolved = target.resolve()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"无效路径：{exc}") from exc

        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在：{resolved}")

        dirs: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            with os.scandir(resolved) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name.startswith("._"):
                        continue
                    try:
                        is_dir = entry.is_dir()
                    except OSError:
                        continue
                    full_path = str(Path(entry.path))
                    if is_dir:
                        dirs.append({"name": name, "path": full_path, "is_dir": True, "size": None})
                    else:
                        ext = Path(name).suffix.lower()
                        if show_all or ext in SUPPORTED_PICKER_EXTENSIONS:
                            try:
                                size = entry.stat().st_size
                            except OSError:
                                size = None
                            files.append({"name": name, "path": full_path, "is_dir": False, "size": size})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"无权限访问该目录：{resolved}") from exc

        dirs.sort(key=lambda item: item["name"].lower())
        files.sort(key=lambda item: item["name"].lower())
        parent = str(resolved.parent) if resolved.parent != resolved else None
        return {
            "current_path": str(resolved),
            "parent_path": parent,
            "entries": dirs + files,
        }

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile | None = File(default=None),
        local_path: str = Form(default=""),
        source_lang: str = Form(default="auto"),
        asr_backend: str = Form(default="auto"),
        whisper_model: str = Form(default="auto"),
        translator: str = Form(default="openai"),
        translation_model: str = Form(default=""),
        api_key: str = Form(default=""),
        api_base_url: str = Form(default=""),
        context_prompt: str = Form(default=""),
        batch_size: int = Form(default=30),
        bilingual: bool = Form(default=True),
        save_source_srt: bool = Form(default=False),
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]

        if file is not None and file.filename:
            # Prune uploaded media copies from finished/older jobs before saving a new upload.
            active_ids = {jid for jid, rec in jobs.items() if rec.status in ("queued", "running")}
            _cleanup_stale_uploads(storage_root, keep_job_ids=active_ids)

            job_dir = storage_root / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(file.filename).name
            dest = job_dir / safe_name
            try:
                with dest.open("wb") as out_f:
                    shutil.copyfileobj(file.file, out_f)
            except OSError as exc:
                shutil.rmtree(job_dir, ignore_errors=True)
                if exc.errno == errno.ENOSPC:
                    raise HTTPException(
                        status_code=507,
                        detail="磁盘空间不足（No space left on device）。请清理磁盘空间，或改用「本地文件路径」模式（无需复制视频文件）。",
                    ) from exc
                raise HTTPException(status_code=500, detail=f"保存上传文件失败：{exc}") from exc
            input_path = dest
            display_name = safe_name
            output_srt = job_dir / f"{dest.stem}{'.bilingual.srt' if bilingual else '.zh.srt'}"
        elif local_path.strip():
            resolved = Path(local_path.strip()).expanduser().resolve()
            if not resolved.exists() or not resolved.is_file():
                raise HTTPException(status_code=400, detail=f"Local file not found: {resolved}")
            input_path = resolved
            display_name = resolved.name
            output_srt = None  # Save beside the original local file.
        else:
            raise HTTPException(status_code=400, detail="Provide either an uploaded file or a local_path.")

        cfg = PipelineConfig(
            source_lang=source_lang,  # type: ignore[arg-type]
            asr_backend=asr_backend,  # type: ignore[arg-type]
            whisper_model=whisper_model.strip() or "auto",
            translator=translator,  # type: ignore[arg-type]
            translation_model=translation_model.strip() or None,
            api_key=api_key.strip() or None,
            api_base_url=api_base_url.strip() or None,
            context_prompt=context_prompt.strip(),
            batch_size=max(1, min(100, batch_size)),
            bilingual=bilingual,
            save_source_srt=save_source_srt,
        )

        record = JobRecord(
            job_id=job_id,
            filename=display_name,
            input_path=input_path,
            output_srt_path=output_srt,
            bilingual=cfg.bilingual,
        )
        jobs[job_id] = record

        def worker() -> None:
            record.status = "running"
            try:
                result = run_pipeline(
                    record.input_path,
                    output_path=record.output_srt_path,
                    config=cfg,
                    on_event=record.push_event,
                )
                with record.lock:
                    record.output_srt_path = Path(result.output_srt_path)
                    record.detected_language = result.detected_language
                    record.duration = result.duration
                    record.segments = result.segments
                    record.status = "completed"
            except Exception as exc:
                err_msg = str(exc)
                with record.lock:
                    record.status = "error"
                    record.error = err_msg
                record.push_event(
                    ProgressEvent(
                        stage="error",
                        progress=record.progress,
                        message=err_msg,
                    )
                )

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        return {
            "job_id": job_id,
            "filename": display_name,
            "status": record.status,
        }

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        items = [rec.to_list_item() for rec in jobs.values()]
        items.sort(key=lambda item: item["created_at"], reverse=True)
        return {"jobs": items}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return record.to_summary()

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(
        job_id: str,
        latest_only: bool = Query(default=False),
    ) -> StreamingResponse:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        async def event_generator():
            with record.lock:
                sent = max(0, len(record.events) - 1) if latest_only else 0
            idle_ticks = 0
            while True:
                with record.lock:
                    pending = list(record.events[sent:])
                    status = record.status
                    total_events = len(record.events)
                if pending:
                    idle_ticks = 0
                    for evt in pending:
                        sent += 1
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                if status in ("completed", "error") and sent >= total_events:
                    yield f"event: done\ndata: {json.dumps({'status': status})}\n\n"
                    break
                idle_ticks += 1
                if idle_ticks >= 60:  # ~15s keepalive comment for sleep/wake & proxy resilience
                    idle_ticks = 0
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.put("/api/jobs/{job_id}/segments")
    def update_segments(job_id: str, payload: SegmentsUpdatePayload) -> dict[str, Any]:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        updates = {item.index: item.translated_text for item in payload.segments}
        with record.lock:
            updated_list: list[SubtitleSegment] = []
            for seg in record.segments:
                if seg.index in updates:
                    updated_list.append(seg.model_copy(update={"translated_text": updates[seg.index]}))
                else:
                    updated_list.append(seg)
            record.segments = updated_list
            if record.output_srt_path is not None:
                srt_mode: Literal["translated", "bilingual"] = "bilingual" if record.bilingual else "translated"
                write_srt(record.segments, record.output_srt_path, mode=srt_mode)

        return {"updated": len(updates), "total": len(record.segments)}

    @app.get("/api/jobs/{job_id}/media")
    def get_job_media(job_id: str) -> FileResponse:
        record = jobs.get(job_id)
        if record is None or not record.is_media or not record.input_path.exists():
            raise HTTPException(status_code=404, detail="Media file not available for preview.")
        media_type, _ = mimetypes.guess_type(str(record.input_path))
        return FileResponse(path=str(record.input_path), media_type=media_type or "application/octet-stream")

    @app.get("/api/jobs/{job_id}/subtitles.vtt", response_class=PlainTextResponse)
    def get_job_vtt(
        job_id: str,
        mode: Literal["translated", "bilingual", "source"] = Query(default="bilingual"),
    ) -> PlainTextResponse:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        with record.lock:
            vtt = render_vtt(record.segments, mode=mode)
        return PlainTextResponse(content=vtt, media_type="text/vtt; charset=utf-8")

    @app.get("/api/jobs/{job_id}/download", response_class=PlainTextResponse)
    def download_job_srt(
        job_id: str,
        mode: Literal["translated", "bilingual", "source"] = Query(default="bilingual"),
    ) -> PlainTextResponse:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        with record.lock:
            srt_content = render_srt(record.segments, mode=mode)
            stem = Path(record.filename).stem
            lang_tag = (record.detected_language or "src").lower()

        suffix = {"translated": ".zh.srt", "bilingual": ".bilingual.srt", "source": f".{lang_tag}.srt"}[mode]
        download_name = f"{stem}{suffix}"
        encoded_name = quote(download_name)
        headers = {
            "Content-Disposition": f"attachment; filename=\"subtitles{suffix}\"; filename*=UTF-8''{encoded_name}"
        }
        return PlainTextResponse(content=srt_content, media_type="application/x-subrip; charset=utf-8", headers=headers)

    return app


app = create_app()
