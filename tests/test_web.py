"""Tests for the FastAPI Web UI endpoints."""

import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from subgen.models import PipelineResult, SubtitleSegment
from subgen.srt import write_srt
from subgen.web.app import create_app


def test_status_and_index(tmp_path: Path):
    app = create_app(upload_root=tmp_path)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert "SubGen" in res.text

    status = client.get("/api/status").json()
    assert "whisper_models" in status
    assert "auto" in status["whisper_models"]
    assert "asr_backends" in status
    assert "openvino" in status["asr_backends"]
    assert "hardware" in status
    assert "recommended_backend" in status["hardware"]


def test_job_lifecycle_edit_and_download(tmp_path: Path):
    app = create_app(upload_root=tmp_path)
    client = TestClient(app)

    def fake_run_pipeline(input_path, output_path=None, config=None, on_event=None, **kwargs):
        segs = [
            SubtitleSegment(
                index=1,
                start=0.0,
                end=2.0,
                source_text="Hello there",
                translated_text="你好呀",
            )
        ]
        out = Path(output_path) if output_path else Path(input_path).with_suffix(".zh.srt")
        write_srt(segs, out, mode="translated")
        return PipelineResult(
            input_path=str(input_path),
            output_srt_path=str(out),
            detected_language="en",
            segments=segs,
            duration=2.0,
        )

    with patch("subgen.web.app.run_pipeline", side_effect=fake_run_pipeline):
        upload_res = client.post(
            "/api/jobs",
            files={"file": ("clip.srt", b"1\n00:00:00,000 --> 00:00:02,000\nHello there\n", "text/plain")},
            data={"source_lang": "en", "translator": "gemini"},
        )
        assert upload_res.status_code == 200
        job_id = upload_res.json()["job_id"]

        # Wait briefly for background worker thread
        for _ in range(30):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.05)

        assert job["status"] == "completed"
        assert job["segments"][0]["translated_text"] == "你好呀"

        # Edit subtitle via PUT
        edit_res = client.put(
            f"/api/jobs/{job_id}/segments",
            json={"segments": [{"index": 1, "translated_text": "嗨，你好！"}]},
        )
        assert edit_res.status_code == 200

        # Check WebVTT preview reflects edit
        vtt_res = client.get(f"/api/jobs/{job_id}/subtitles.vtt?mode=translated")
        assert vtt_res.status_code == 200
        assert "嗨，你好！" in vtt_res.text

        # Check SRT download reflects edit
        dl_res = client.get(f"/api/jobs/{job_id}/download?mode=translated")
        assert dl_res.status_code == 200
        assert "嗨，你好！" in dl_res.text
        assert ".zh.srt" in dl_res.headers["content-disposition"]


def test_upload_enospc_returns_json_507_and_cleans_up(tmp_path: Path):
    import errno

    app = create_app(upload_root=tmp_path)
    client = TestClient(app)

    def fail_enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with patch("subgen.web.app.shutil.copyfileobj", side_effect=fail_enospc):
        res = client.post(
            "/api/jobs",
            files={"file": ("big.mp4", b"fake-video-bytes", "video/mp4")},
        )

    assert res.status_code == 507
    body = res.json()
    assert "No space left on device" in body["detail"]
    # Partial job directory was cleaned up
    assert list(tmp_path.iterdir()) == []


def test_native_file_picker_and_fs_browser_endpoints(tmp_path: Path):
    sample_video = tmp_path / "episode01.mp4"
    sample_video.write_bytes(b"video-data")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "._episode01.mp4").write_bytes(b"appledouble")
    sub_dir = tmp_path / "season1"
    sub_dir.mkdir()

    app = create_app(upload_root=tmp_path / "uploads")
    client = TestClient(app)

    # Native picker returns chosen file info
    with patch("subgen.web.app._open_native_file_dialog", return_value=str(sample_video)):
        res = client.post("/api/pick-file")
    assert res.status_code == 200
    data = res.json()
    assert data["cancelled"] is False
    assert data["name"] == "episode01.mp4"
    assert data["size"] == len(b"video-data")

    # Native picker handles user cancellation cleanly
    with patch("subgen.web.app._open_native_file_dialog", return_value=None):
        cancel_res = client.post("/api/pick-file")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["cancelled"] is True

    # Built-in FS roots & directory listing filter out unsupported & AppleDouble files
    roots_res = client.get("/api/fs/roots")
    assert roots_res.status_code == 200
    assert len(roots_res.json()["roots"]) >= 1

    list_res = client.get("/api/fs/list", params={"path": str(tmp_path)})
    assert list_res.status_code == 200
    entries = list_res.json()["entries"]
    names = [e["name"] for e in entries]
    assert "season1" in names
    assert "episode01.mp4" in names
    assert "notes.txt" not in names
    assert "._episode01.mp4" not in names


def test_job_list_detail_and_sse_latest_only_reconnect(tmp_path: Path):
    from subgen.models import ProgressEvent

    app = create_app(upload_root=tmp_path)
    client = TestClient(app)

    def fake_run_pipeline(input_path, output_path=None, config=None, on_event=None, **kwargs):
        if on_event:
            on_event(ProgressEvent(stage="transcribing", progress=25.0, message="Whisper 25%", detail={"stage_progress": 25.0}))
            on_event(ProgressEvent(stage="transcribing", progress=45.0, message="Whisper 75%", detail={"stage_progress": 75.0}))
            on_event(ProgressEvent(stage="completed", progress=100.0, message="Done!", detail={"stage_progress": 100.0}))
        segs = [SubtitleSegment(index=1, start=0.0, end=1.0, source_text="Hi", translated_text="嗨")]
        out = Path(output_path) if output_path else Path(input_path).with_suffix(".bilingual.srt")
        write_srt(segs, out, mode="bilingual")
        return PipelineResult(
            input_path=str(input_path),
            output_srt_path=str(out),
            detected_language="en",
            segments=segs,
            duration=1.0,
        )

    with patch("subgen.web.app.run_pipeline", side_effect=fake_run_pipeline):
        upload_res = client.post(
            "/api/jobs",
            files={"file": ("clip.srt", b"1\n00:00:00,000 --> 00:00:01,000\nHi\n", "text/plain")},
        )
        job_id = upload_res.json()["job_id"]
        for _ in range(30):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] == "completed":
                break
            time.sleep(0.05)

        assert job["detail"]["stage_progress"] == 100.0

        # GET /api/jobs lists active/recent jobs without segments payload
        list_res = client.get("/api/jobs")
        assert list_res.status_code == 200
        jobs_list = list_res.json()["jobs"]
        assert len(jobs_list) == 1
        assert jobs_list[0]["job_id"] == job_id
        assert "segments" not in jobs_list[0]
        assert jobs_list[0]["segment_count"] == 1

        # Reconnecting with latest_only=true skips historical events and emits only latest + done
        sse_res = client.get(f"/api/jobs/{job_id}/events", params={"latest_only": "true"})
        assert sse_res.status_code == 200
        assert "Whisper 25%" not in sse_res.text
        assert "Done!" in sse_res.text
        assert "event: done" in sse_res.text



