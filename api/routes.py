"""FastAPI route definitions for PolicySim.

Endpoints:
- GET  /health         — health check
- POST /simulate       — run a simulation against an uploaded model
- POST /scenarios      — list available scenarios for a model
- POST /model/validate — validate a model JSON payload
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from policysim.data.schema import PolicyModel, SimulationResult
from policysim.exceptions import PolicySimError, SimulationError
from policysim.simulation.engine import SimulationEngine
from policysim.simulation.scenarios import list_scenarios

logger = logging.getLogger("policysim.api.routes")

router = APIRouter()


# ── Request / Response schemas ────────────────────────────────────────────────


class SimulateRequest(BaseModel):
    """Request body for the /simulate endpoint."""

    model: PolicyModel
    changed_rule: str
    change_description: str
    change_factor: float = 1.0


class ScenariosRequest(BaseModel):
    """Request body for the /scenarios endpoint."""

    model: PolicyModel


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str


# ── Routes ────────────────────────────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Return service health status."""
    from policysim import __version__

    return HealthResponse(status="ok", version=__version__)


@router.post("/simulate", response_model=SimulationResult, tags=["simulation"])
async def simulate(request: SimulateRequest) -> SimulationResult:
    """Simulate the effect of changing a policy rule.

    Accepts a full ``PolicyModel`` JSON and a change specification.
    Returns a ``SimulationResult`` with per-outcome deltas and 95% CIs.

    Raises
    ------
    422
        If the request body is malformed.
    400
        If the rule is not found or the simulation fails.
    """
    try:
        engine = SimulationEngine(model=request.model)
        result = engine.simulate_rule_change(
            changed_rule=request.changed_rule,
            change_description=request.change_description,
            change_factor=request.change_factor,
        )
        return result
    except SimulationError as exc:
        logger.warning("Simulation failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except PolicySimError as exc:
        logger.error("PolicySim error during simulation: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/scenarios", tags=["simulation"])
async def get_scenarios(request: ScenariosRequest) -> dict:
    """List all simulatable rule changes for a policy model.

    Returns a list of scenario descriptors including the rule name,
    condition, action, and suggested example change descriptions.
    """
    try:
        scenarios = list_scenarios(request.model)
        return {"scenarios": scenarios, "count": len(scenarios)}
    except PolicySimError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/model/validate", tags=["model"])
async def validate_model(model: PolicyModel) -> dict:
    """Validate a policy model JSON payload.

    Checks that the causal graph is a valid DAG with no cycles.

    Returns
    -------
    dict
        ``{"valid": bool, "node_count": int, "edge_count": int,
           "errors": list[str], "warnings": list[str]}``
    """
    from policysim.causal.builder import build_policy_graph
    from policysim.causal.validator import validate_policy_graph

    try:
        graph = build_policy_graph(model.rules, model.effects)
        report = validate_policy_graph(graph)
        return {
            "valid": report.is_valid,
            "node_count": report.node_count,
            "edge_count": report.edge_count,
            "errors": report.errors,
            "warnings": report.warnings,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Model validation failed: {exc}")
