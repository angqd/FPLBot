"""HTTP API + static UI. Run locally with `fplbot web`."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException, Path as PathParam, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fplbot.web.engine import Engine, TTLCache
from fplbot.web.explain import explain
from fplbot.web.team_state import TeamError

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
ID = Annotated[int, PathParam(gt=0, lt=100_000_000)]


class SuggestRequest(BaseModel):
    entry: int = Field(gt=0, lt=100_000_000)
    chip: str | None = Field(default=None, pattern="^(wildcard|freehit|bboost|3xc)$")
    free_transfers: int | None = Field(default=None, ge=0, le=5)
    bank: float | None = Field(default=None, ge=0, le=50)
    allow_hits: bool = False
    sell: list[int] = Field(default_factory=list, max_length=15)   # players who must go


def create_app(engine: Engine | None = None, llm=None) -> FastAPI:
    app = FastAPI(title="fplbot", docs_url=None, redoc_url=None)
    engine = engine or Engine()
    explanations = TTLCache(30 * 60)

    @app.exception_handler(TeamError)
    def team_error(_: Request, e: TeamError):
        return JSONResponse({"detail": str(e)}, status_code=400)

    @app.exception_handler(httpx.HTTPError)
    def fpl_error(_: Request, e: httpx.HTTPError):
        if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404:
            return JSONResponse({"detail": "FPL has nothing with that ID. Check the number."}, status_code=404)
        log.warning("FPL request failed: %s", e)
        return JSONResponse({"detail": "Couldn't reach FPL. It may be updating; try again shortly."}, status_code=502)

    @app.get("/api/warm")
    def warm():
        return engine.warm()

    @app.get("/api/league/{league_id}")
    def league(league_id: ID):
        return engine.league(league_id)

    @app.get("/api/team/{entry}")
    def team(entry: ID):
        return engine.team(entry)

    @app.get("/api/player/{pid}")
    def player(pid: ID):
        return engine.card(pid)

    @app.post("/api/suggest")
    def suggest(body: SuggestRequest):
        try:
            return engine.suggest(**body.model_dump())
        except RuntimeError as e:
            log.exception("solver failed")
            raise HTTPException(500, "The optimiser couldn't solve this squad.") from e

    # Takes the same inputs as /api/suggest rather than a result, so callers can't feed the
    # model (and the API key) arbitrary text.
    @app.post("/api/explain")
    def explanation(body: SuggestRequest):
        result = engine.suggest(**body.model_dump())
        key = (result["gw"], body.model_dump_json())
        out = explanations.get(key, lambda: explain(result, engine.cards_for(result), llm))
        if out["source"] == "template":
            explanations.data.pop(key, None)   # don't hold on to a failed AI call
        return out

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app()
