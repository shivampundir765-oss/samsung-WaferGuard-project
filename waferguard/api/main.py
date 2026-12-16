"""FastAPI application factory with lifespan resource management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from waferguard.api.deps import build_service_container
from waferguard.api.routes import router
from waferguard.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Preload model, memmap, Parquet indexes, and process pool on startup."""
    container = build_service_container(Settings())
    app.state.container = container
    try:
        yield
    finally:
        container.process_pool.shutdown(wait=True)


def create_app() -> FastAPI:
    """Create configured WaferGuard FastAPI service."""
    app = FastAPI(
        title="WaferGuard Triage API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
