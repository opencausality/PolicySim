"""FastAPI application factory for PolicySim.

The server is optional and is only started when ``policysim serve`` is run.
It provides a REST interface for model queries and simulation.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from policysim import __version__

logger = logging.getLogger("policysim.api")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        Configured application instance with all routes registered.
    """
    app = FastAPI(
        title="PolicySim API",
        description=(
            "REST interface for causal policy simulation. "
            "Upload a policy model and simulate the effect of rule changes."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Allow browser-based clients from any origin (tighten in production)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    from policysim.api.routes import router
    app.include_router(router)

    @app.on_event("startup")
    async def _on_startup() -> None:
        logger.info("PolicySim API v%s started", __version__)

    return app
