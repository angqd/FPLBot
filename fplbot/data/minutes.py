"""Per-gameweek minutes for every player, from event/{gw}/live/, so the minutes model can weigh
recent matches more. Bootstrap only has season totals."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fplbot import config
from fplbot.data.fpl_client import fetch_all

log = logging.getLogger(__name__)


def _played(fx: dict) -> bool:
    return bool(fx.get("finished") or fx.get("finished_provisional"))


def _gw_stats(client, gw: int, final: bool, path: Path) -> dict[int, tuple[int, int]]:
    """{element: (minutes, starts)} for one gameweek. Cached on disk once FPL marks it final."""
    if final and path.exists():
        return {int(k): tuple(v) for k, v in json.loads(path.read_text()).items()}
    stats = {e["id"]: (e["stats"]["minutes"], e["stats"].get("starts", 0)) for e in client.live(gw)["elements"]}
    if final:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stats))
        except OSError as e:
            log.warning("couldn't cache GW%s minutes: %s", gw, e)
    return stats


def attach_minute_history(client, bootstrap: dict, fixtures: list[dict], cache_dir: Path | None = None) -> bool:
    """Set `minute_history` on each bootstrap element: [{gw, minutes, starts, games}] over the
    club's played gameweeks since the player joined. On failure nothing is set (the model then
    uses season totals) and False is returned."""
    cache_dir = Path(cache_dir or config.DATA_DIR / "cache") / "minutes"
    events = {e["id"]: e for e in bootstrap["events"]}
    season = (bootstrap["events"][0].get("deadline_time") or "")[:4]
    played: dict[int, dict[int, list[str]]] = {}   # gw -> team -> kickoff dates
    for fx in fixtures:
        if fx.get("event") is None or not _played(fx):
            continue
        for team in (fx["team_h"], fx["team_a"]):
            played.setdefault(fx["event"], {}).setdefault(team, []).append((fx.get("kickoff_time") or "")[:10])
    try:
        weeks = fetch_all(lambda gw: _gw_stats(client, gw, bool(events.get(gw, {}).get("data_checked")),
                                               cache_dir / f"{season}_gw{gw}.json"), sorted(played))
    except Exception as e:  # noqa: BLE001 - recency is an improvement, not a requirement
        log.warning("recent minutes unavailable, using season totals (%s: %s)", type(e).__name__, e)
        return False
    for p in bootstrap["elements"]:
        joined = (p.get("team_join_date") or "")[:10]
        history = []
        for gw, stats in weeks.items():
            games = sum(1 for day in played[gw].get(p["team"], []) if not joined or not day or day >= joined)
            if games and p["id"] in stats:
                minutes, starts = stats[p["id"]]
                history.append({"gw": gw, "minutes": minutes, "starts": min(starts, games), "games": games})
        p["minute_history"] = history
    return True
