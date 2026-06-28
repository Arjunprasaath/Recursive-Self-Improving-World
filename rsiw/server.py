"""FastAPI server for the RSIW Pipeline Flow UI.

Start with:
    python -m rsiw.server
    # or
    rsiw-ui
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

from .events import bus as _bus, PipelineEvent

_PROJECT_ROOT = Path(__file__).parent.parent
_UI_DIST = _PROJECT_ROOT / "ui" / "dist"
_DATA_DIR = _PROJECT_ROOT / ".rsiw_data"

# ---------------------------------------------------------------------------
# Global run state
# ---------------------------------------------------------------------------

class _RunState:
    def __init__(self) -> None:
        self.running: bool = False
        self.run_id: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def start(self, run_id: str) -> None:
        with self._lock:
            self.running = True
            self.run_id = run_id
            self.error = None

    def finish(self, run_id: str) -> None:
        with self._lock:
            self.running = False
            self.run_id = run_id

    def fail(self, err: str) -> None:
        with self._lock:
            self.running = False
            self.error = err


_state = _RunState()


# ---------------------------------------------------------------------------
# WebSocket connection manager
# ---------------------------------------------------------------------------

class _ConnectionManager:
    def __init__(self) -> None:
        self._active: list[WebSocket] = []
        self._queues: list[asyncio.Queue[PipelineEvent | None]] = []
        self._lock = threading.Lock()

    def add(self, ws: WebSocket, q: "asyncio.Queue[PipelineEvent | None]") -> None:
        with self._lock:
            self._active.append(ws)
            self._queues.append(q)
            _bus.add_queue(q)

    def remove(self, ws: WebSocket, q: "asyncio.Queue[PipelineEvent | None]") -> None:
        with self._lock:
            try:
                self._active.remove(ws)
            except ValueError:
                pass
            try:
                self._queues.remove(q)
            except ValueError:
                pass
            _bus.remove_queue(q)


_manager = _ConnectionManager()


# ---------------------------------------------------------------------------
# Background pipeline thread
# ---------------------------------------------------------------------------

def _run_pipeline_thread(task_request: str) -> None:
    """Run the RSIW pipeline in a background thread, emitting events via the bus."""
    try:
        from .orchestrator import run_task  # noqa: PLC0415
        result = run_task(task_request, project_root=_PROJECT_ROOT)
        _state.finish(result["task_run"]["task_run_id"])
    except Exception as exc:
        log.exception("Pipeline error")
        _state.fail(str(exc))
        _bus.emit(PipelineEvent(
            event_type="run_error",
            generation=0,
            difficulty=0,
            data={"error": str(exc)},
        ))


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

def create_app() -> "FastAPI":
    if not HAS_FASTAPI:
        raise RuntimeError("FastAPI not installed. Run: pip install 'fastapi' 'uvicorn[standard]'")

    app = FastAPI(title="RSIW Pipeline UI", version="1.0.0")

    # ── WebSocket ────────────────────────────────────────────────────────────

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        q: asyncio.Queue[PipelineEvent | None] = asyncio.Queue()
        _manager.add(websocket, q)
        # Send current run status immediately on connect
        await websocket.send_text(json.dumps({
            "event_type": "connection_ack",
            "generation": 0,
            "difficulty": 0,
            "phase": None,
            "phase_name": None,
            "data": {
                "running": _state.running,
                "run_id": _state.run_id,
                "error": _state.error,
            },
            "timestamp": "",
        }))
        try:
            while True:
                event = await asyncio.wait_for(q.get(), timeout=30.0)
                if event is None:
                    break
                await websocket.send_text(event.to_json())
        except asyncio.TimeoutError:
            # Send a heartbeat ping so the connection stays alive
            try:
                await websocket.send_text(json.dumps({"event_type": "ping"}))
            except Exception:
                pass
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            _manager.remove(websocket, q)

    # ── REST API ─────────────────────────────────────────────────────────────

    @app.post("/api/run")
    async def start_run(body: dict[str, Any] = None) -> JSONResponse:
        task = "build a walking agent"
        if body and "task" in body:
            task = body["task"]

        if _state.running:
            return JSONResponse(
                {"error": "A run is already in progress", "run_id": _state.run_id},
                status_code=409,
            )

        import uuid  # noqa: PLC0415
        placeholder_id = f"run_{uuid.uuid4().hex[:8]}"
        _state.start(placeholder_id)

        thread = threading.Thread(target=_run_pipeline_thread, args=(task,), daemon=True)
        thread.start()

        return JSONResponse({"run_id": placeholder_id, "task": task, "status": "started"})

    @app.get("/api/status")
    async def get_status() -> JSONResponse:
        return JSONResponse({
            "running": _state.running,
            "run_id": _state.run_id,
            "error": _state.error,
        })

    @app.get("/api/runs/{run_id}/videos")
    async def list_videos(run_id: str) -> JSONResponse:
        renders = _DATA_DIR / "renders"
        if not renders.exists():
            return JSONResponse({"videos": []})
        videos = []
        for mp4 in renders.rglob("*.mp4"):
            rel = mp4.relative_to(_DATA_DIR)
            videos.append(str(rel))
        return JSONResponse({"videos": videos})

    @app.get("/api/artifacts/{artifact_path:path}")
    async def serve_artifact(artifact_path: str) -> FileResponse:
        full_path = _DATA_DIR / artifact_path
        if not full_path.exists() or not full_path.is_file():
            from fastapi import HTTPException  # noqa: PLC0415
            raise HTTPException(status_code=404, detail="Artifact not found")
        # Validate path stays within data dir (prevent path traversal)
        try:
            full_path.resolve().relative_to(_DATA_DIR.resolve())
        except ValueError:
            from fastapi import HTTPException  # noqa: PLC0415
            raise HTTPException(status_code=403, detail="Forbidden")
        return FileResponse(str(full_path))

    # ── Static frontend ──────────────────────────────────────────────────────

    if _UI_DIST.exists():
        app.mount("/assets", StaticFiles(directory=str(_UI_DIST / "assets")), name="assets")

        @app.get("/")
        async def serve_index() -> FileResponse:
            return FileResponse(str(_UI_DIST / "index.html"))

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            # Serve index.html for all non-API routes (SPA client-side routing)
            requested = _UI_DIST / full_path
            if requested.exists() and requested.is_file():
                return FileResponse(str(requested))
            return FileResponse(str(_UI_DIST / "index.html"))
    else:
        @app.get("/")
        async def serve_placeholder() -> JSONResponse:
            return JSONResponse({
                "message": "RSIW API is running. Build the frontend with 'cd ui && npm run build'.",
                "endpoints": ["/api/run", "/api/status", "/ws", "/api/artifacts/{path}"],
            })

    return app


def main() -> None:
    """Entry point for the rsiw-ui CLI command."""
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="RSIW Pipeline Flow UI server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    args = parser.parse_args()

    if not HAS_FASTAPI:
        print("ERROR: FastAPI not installed. Run: pip install 'fastapi' 'uvicorn[standard]'")
        raise SystemExit(1)

    print(f"  Starting RSIW UI server at http://{args.host}:{args.port}")
    if not _UI_DIST.exists():
        print("  Frontend not built yet. Run: cd ui && npm install && npm run build")

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
