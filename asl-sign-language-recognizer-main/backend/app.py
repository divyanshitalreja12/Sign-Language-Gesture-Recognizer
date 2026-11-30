"""FastAPI entry point. Wire feature routes to application dependencies."""

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .errors import ServiceError
from .features import accounts, custom_signs, diagnostics, learning, recognition
from .services import AppServices, default_services


def create_app(services: AppServices | None = None) -> FastAPI:
    app = FastAPI(
        title="SignScope ASL Recognition API",
        version="0.2.0",
        description="Local inference for WLASL-100 & Custom Signs with MediaPipe Keypoints & CNN-LSTM.",
    )
    app.state.services = services if services is not None else default_services()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    app.add_exception_handler(ServiceError, handle_service_error)
    for feature in (diagnostics, recognition, custom_signs, accounts, learning):
        app.include_router(feature.router)
    mount_frontend(app, Path("frontend/dist"))
    return app


async def handle_service_error(_request: Request, error: ServiceError) -> JSONResponse:
    return JSONResponse({"detail": error.detail}, status_code=error.status_code)


def mount_frontend(app: FastAPI, dist: Path):
    if not dist.is_dir():
        return

    frontend_dist = dist.resolve()
    app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = (frontend_dist / full_path).resolve()
        if not target.is_relative_to(frontend_dist):
            raise HTTPException(status_code=404, detail="Page not found")
        if target.is_file():
            return FileResponse(target)
        return FileResponse(frontend_dist / "index.html")


app = create_app()
