"""Rebuild a manager's current squad, bank, free transfers, selling prices and chips from FPL's
public (no-login) endpoints. All money is in FPL's tenths (£4.5m = 45).

Limit: transfers made since the last deadline are not visible publicly.
"""
from __future__ import annotations

from dataclasses import dataclass

from fplbot.data.fpl_client import fetch_all

TRANSFER_CHIPS = ("wildcard", "freehit")
CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}


class TeamError(ValueError):
    """A problem worth showing to the person using the app."""


@dataclass
class TeamState:
    entry: int
    team_name: str
    manager: str
    picks: list[dict]            # {element, position, is_captain, is_vice_captain}
    selling: dict[int, int]      # element -> selling price
    bank: int
    free_transfers: int
    chips: list[str]             # chip codes playable in the next GW
    squad_gw: int                # GW the squad was read from
    notes: list[str]


def selling_price(purchase: int, now: int) -> int:
    """FPL keeps half of any rise (rounded down); falls are passed on in full."""
    return purchase + (now - purchase) // 2 if now > purchase else now


def free_transfers(history: list[dict], chips: list[dict], started: int, next_gw: int, cap: int = 5) -> int:
    """Replay the season: 1 FT after the first GW, +1 each GW up to `cap`. A Wildcard or Free Hit
    week leaves the banked count unchanged. Hits (event_transfers_cost) don't consume FTs."""
    chip_gws = {c["event"] for c in chips if c["name"] in TRANSFER_CHIPS}
    ft = 1
    for h in sorted(history, key=lambda h: h["event"]):
        if not started < h["event"] < next_gw or h["event"] in chip_gws:
            continue
        used = h["event_transfers"] - h["event_transfers_cost"] // 4
        ft = min(cap, max(0, ft - used) + 1)
    return ft


def available_chips(bootstrap: dict, used: list[dict], next_gw: int) -> list[str]:
    out = []
    for c in bootstrap.get("chips", []):
        lo, hi = c["start_event"], c["stop_event"]
        if lo <= next_gw <= hi and not any(u["name"] == c["name"] and lo <= u["event"] <= hi for u in used):
            out.append(c["name"])
    return out


def purchase_prices(element_ids: list[int], transfers: list[dict], chips: list[dict], started: int,
                    elements: dict[int, dict], element_history) -> dict[int, int]:
    """Price paid for each owned player: the latest permanent transfer in, otherwise the price
    in the manager's first GW. `element_history(id)` returns element-summary history rows and
    is called from several threads."""
    free_hit = {c["event"] for c in chips if c["name"] == "freehit"}
    bought: dict[int, int] = {}
    for t in sorted(transfers, key=lambda t: t["time"]):
        if t["event"] not in free_hit:
            bought[t["element_in"]] = t["element_in_cost"]
    # only players owned since a late first GW need their price history
    histories = fetch_all(element_history, [pid for pid in element_ids if pid not in bought and started > 1])
    out = {}
    for pid in element_ids:
        if pid in bought:
            out[pid] = bought[pid]
            continue
        p = elements[pid]
        season_start = p["now_cost"] - p.get("cost_change_start", 0)
        if started <= 1:
            out[pid] = season_start
            continue
        rows = sorted((r for r in histories[pid] if r["round"] >= started), key=lambda r: r["round"])
        out[pid] = rows[0]["value"] if rows else season_start
    return out


def load_team(source, bootstrap: dict, entry: int, next_gw: int) -> TeamState:
    """`source` is an FPLClient (or anything with entry/entry_history/entry_picks/entry_transfers/
    element_summary)."""
    info = source.entry(entry)
    last = info.get("current_event")
    if not last:
        raise TeamError("This team hasn't played a gameweek yet, so FPL doesn't show its squad.")
    hist = source.entry_history(entry)
    current, used = hist["current"], hist["chips"]
    started = info["started_event"]
    notes = ["Transfers made since the last deadline aren't visible. Adjust free transfers and bank if you've made any."]

    squad_gw = last
    if any(c["name"] == "freehit" and c["event"] == last for c in used):
        if last <= started:
            raise TeamError("Can't rebuild the squad from before a Free Hit in your first gameweek.")
        squad_gw = last - 1
        notes.append(f"You played a Free Hit in GW{last}, so this is your GW{squad_gw} squad.")
    picks = source.entry_picks(entry, squad_gw)["picks"]
    bank = next(h["bank"] for h in current if h["event"] == squad_gw)

    elements = {p["id"]: p for p in bootstrap["elements"]}
    ids = [p["element"] for p in picks]
    paid = purchase_prices(ids, source.entry_transfers(entry), used, started, elements,
                           lambda pid: source.element_summary(pid)["history"])
    return TeamState(
        entry=entry,
        team_name=info.get("name", ""),
        manager=f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        picks=[{k: p[k] for k in ("element", "position", "is_captain", "is_vice_captain")} for p in picks],
        selling={pid: selling_price(paid[pid], elements[pid]["now_cost"]) for pid in ids},
        bank=bank,
        free_transfers=free_transfers(current, used, started, next_gw),
        chips=available_chips(bootstrap, used, next_gw),
        squad_gw=squad_gw,
        notes=notes,
    )
