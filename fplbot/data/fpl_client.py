"""Thin client for the (unofficial, undocumented) FPL JSON API.

Public endpoints need no auth. Everything the model needs is here:
  bootstrap-static/          players (price, form, xG/xA per 90, DefCon/90, status, news, ep_next),
                             teams (home/away attack/defence strength), gameweeks (deadlines)
  fixtures/                  every fixture with event (GW), home/away, FDR
  element-summary/{id}/      per-player GW-by-GW history + upcoming fixtures
  event/{gw}/live/           live/final points per player for a GW
Authenticated (see auth.py):
  my-team/{entry}/           current picks with *selling prices*, bank, free transfers
  transfers/                 POST to make transfers
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any, Callable, Iterable

import httpx

BASE = "https://fantasy.premierleague.com/api/"
UA = {"User-Agent": "fplbot/0.1 (+personal project)"}
MAX_IN_FLIGHT = 5   # be polite: never more requests than this at once


def fetch_all(fetch: Callable[[Any], Any], keys: Iterable) -> dict:
    """{key: fetch(key)}, up to MAX_IN_FLIGHT at a time. The first failure is raised, calls not yet
    started are dropped, and none are left running afterwards."""
    pool = ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT)
    try:
        futures = {key: pool.submit(fetch, key) for key in keys}
        done, _ = wait(futures.values(), return_when=FIRST_EXCEPTION)
        for f in futures.values():
            if f in done and f.exception():
                raise f.exception()
        return {key: f.result() for key, f in futures.items()}
    finally:
        pool.shutdown(cancel_futures=True)


class FPLClient:
    def __init__(self, auth=None, timeout: float = 30.0, min_interval: float = 0.5):
        self._http = httpx.Client(base_url=BASE, headers=UA, timeout=timeout)
        self._auth = auth
        self._min_interval = min_interval
        self._next = 0.0                        # earliest time the next request may start
        self._pace = threading.Lock()           # guards _next only; never held while waiting
        self._slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)

    # -- plumbing -------------------------------------------------------------
    def _wait_turn(self) -> None:
        """Space request starts `min_interval` apart, across threads (FPL rate-limits aggressive
        clients)."""
        with self._pace:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._min_interval
        if start > now:
            time.sleep(start - now)

    def _hold_off(self, seconds: float) -> None:
        """FPL asked for a pause: other threads shouldn't start requests during it either."""
        with self._pace:
            self._next = max(self._next, time.monotonic() + seconds)

    def _req(self, method: str, path: str, *, authed: bool = False, **kw) -> Any:
        headers = kw.pop("headers", {})
        if authed:
            if not self._auth:
                raise RuntimeError("This endpoint needs auth; configure FPL_REFRESH_TOKEN")
            headers["X-API-Authorization"] = f"Bearer {self._auth.access_token()}"
        for attempt in range(4):
            with self._slots:
                self._wait_turn()
                r = self._http.request(method, path, headers=headers, **kw)
            if r.status_code in (401, 403) and authed and attempt == 0:
                self._auth.invalidate()
                headers["X-API-Authorization"] = f"Bearer {self._auth.access_token()}"
                continue
            if r.status_code in (429, 502, 503):
                self._hold_off(2 ** attempt)
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json() if r.content else None
        r.raise_for_status()

    # -- public ---------------------------------------------------------------
    def bootstrap(self) -> dict:
        return self._req("GET", "bootstrap-static/")

    def fixtures(self) -> list[dict]:
        return self._req("GET", "fixtures/")

    def element_summary(self, player_id: int) -> dict:
        return self._req("GET", f"element-summary/{player_id}/")

    def live(self, gw: int) -> dict:
        return self._req("GET", f"event/{gw}/live/")

    def entry_picks(self, entry: int, gw: int) -> dict:
        """Public view of a team's picks for a past/current GW (no selling prices)."""
        return self._req("GET", f"entry/{entry}/event/{gw}/picks/")

    def entry(self, entry: int) -> dict:
        return self._req("GET", f"entry/{entry}/")

    def entry_history(self, entry: int) -> dict:
        """current[] (per-GW bank, transfers, cost) and chips[] played."""
        return self._req("GET", f"entry/{entry}/history/")

    def entry_transfers(self, entry: int) -> list[dict]:
        return self._req("GET", f"entry/{entry}/transfers/")

    def league_standings(self, league_id: int) -> dict:
        return self._req("GET", f"leagues-classic/{league_id}/standings/")

    # -- authenticated --------------------------------------------------------
    def my_team(self, entry: int) -> dict:
        """picks[] with selling_price/purchase_price, transfers{bank, limit, made, ...}, chips."""
        return self._req("GET", f"my-team/{entry}/", authed=True)

    def post_transfers(self, payload: dict) -> Any:
        return self._req("POST", "transfers/", authed=True, json=payload)

    def post_lineup(self, entry: int, payload: dict) -> Any:
        return self._req("POST", f"my-team/{entry}/", authed=True, json=payload)
