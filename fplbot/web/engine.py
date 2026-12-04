"""Stateless suggestion service behind the web UI. The only memory is a short-lived cache of
public FPL data, projections and finished results."""
from __future__ import annotations

import copy
import threading
import time

import pandas as pd

from fplbot.config import load_config
from fplbot.data import store
from fplbot.data.fpl_client import FPLClient, fetch_all
from fplbot.data.minutes import attach_minute_history
from fplbot.model.team_strength import fit_team_model
from fplbot.model.xpts import model_config, project
from fplbot.optimize.solver import SquadState, candidate_plans, solve
from fplbot.web.team_state import CHIP_NAMES, TeamError, TeamState, load_team

N_OPTIONS = 3


class TTLCache:
    def __init__(self, ttl: float, size: int = 500):
        self.ttl, self.size, self.data = ttl, size, {}

    def fresh(self, key) -> bool:
        hit = self.data.get(key)
        return bool(hit) and time.monotonic() - hit[0] < self.ttl

    def put(self, key, value) -> None:
        if len(self.data) >= self.size:
            self.data.pop(next(iter(self.data)))
        self.data[key] = (time.monotonic(), value)

    def get(self, key, make):
        if self.fresh(key):
            return self.data[key][1]
        value = make()
        self.put(key, value)
        return value


class Engine:
    def __init__(self, client=None, cfg: dict | None = None, results: pd.DataFrame | None = None):
        """`results` overrides the downloaded match results (tests)."""
        self.client = client or FPLClient(min_interval=0.1, timeout=15)
        self.cfg = cfg or load_config().raw
        self.results = results
        self._public = TTLCache(30 * 60)
        self._teams = TTLCache(5 * 60)
        self._suggestions = TTLCache(30 * 60)
        self._histories = TTLCache(30 * 60, size=1000)
        self._lock = threading.RLock()   # the caches are shared between requests

    # -- data -----------------------------------------------------------------
    def _world(self) -> dict:
        """bootstrap, fixtures, next GW and projections, refreshed together."""
        def make():
            bs, fx = self.client.bootstrap(), self.client.fixtures()
            gw = store.current_gw(bs)
            tm = fit_team_model(bs, self.cfg, results=self.results)
            attach_minute_history(self.client, bs, fx)
            proj = project(bs, fx, gw, self.cfg["horizon"], self.cfg["model"], team_model=tm)
            return {"bs": bs, "fx": fx, "gw": gw, "proj": proj, "tm": tm,
                    "elements": {p["id"]: p for p in bs["elements"]},
                    "rows": proj.set_index("id").to_dict("index"),
                    "short": {t["id"]: t["short_name"] for t in bs["teams"]},
                    "deadline": next(e["deadline_time"] for e in bs["events"] if e["id"] == gw)}
        return self._public.get("world", make)

    def warm(self) -> dict:
        """Load the shared data and projections ahead of the first real request."""
        with self._lock:
            return {"gw": self._world()["gw"]}

    def _team(self, world: dict, entry: int) -> TeamState:
        return self._teams.get((entry, world["gw"]),
                               lambda: load_team(self.client, world["bs"], entry, world["gw"]))

    def league(self, league_id: int) -> dict:
        data = self.client.league_standings(league_id)   # no lock: needn't wait for a warm-up
        entries = [{"entry": r["entry"], "team": r["entry_name"], "manager": r["player_name"]}
                   for r in data["standings"]["results"]]
        entries += [{"entry": r["entry"], "team": r["entry_name"],
                     "manager": f"{r['player_first_name']} {r['player_last_name']}"}
                    for r in data.get("new_entries", {}).get("results", [])]
        return {"name": data["league"]["name"], "entries": entries,
                "truncated": bool(data["standings"].get("has_next"))}

    # -- presentation ---------------------------------------------------------
    def _fixtures(self, world: dict, team: int, n: int = 3) -> list[str]:
        out = []
        for gw in range(world["gw"], world["gw"] + n):
            games = [f"{world['short'][f['team_a']]} (H)" if f["team_h"] == team else f"{world['short'][f['team_h']]} (A)"
                     for f in world["fx"] if f.get("event") == gw and team in (f["team_h"], f["team_a"])]
            out.append(", ".join(games) or "blank")
        return out

    def _player(self, world: dict, pid: int, sell: int | None = None) -> dict:
        p, row, gw = world["elements"][pid], world["rows"][pid], world["gw"]
        return {
            "id": pid, "name": p["web_name"], "pos": p["element_type"], "club": world["short"][p["team"]],
            "price": p["now_cost"] / 10, "sell": None if sell is None else sell / 10,
            "xp": round(float(row[f"xp_{gw}"]), 2), "xp_horizon": round(float(row["xp_total"]), 1),
            "xmins": round(float(row[f"xmins_{gw}"])), "fixtures": self._fixtures(world, p["team"]),
            "defcon_xp": round(float((row.get("parts") or {}).get("defcon", 0)), 2),
            "status": p.get("status", "a"), "news": p.get("news", ""),
        }

    def _team_view(self, world: dict, t: TeamState) -> dict:
        players = []
        for pick in sorted(t.picks, key=lambda p: p["position"]):
            players.append({**self._player(world, pick["element"], t.selling[pick["element"]]),
                            "bench": pick["position"] > 11, "captain": pick["is_captain"],
                            "vice": pick["is_vice_captain"]})
        return {
            "entry": t.entry, "team_name": t.team_name, "manager": t.manager, "gw": world["gw"],
            "deadline": world["deadline"], "squad_gw": t.squad_gw, "bank": t.bank / 10,
            # last gameweek the projections and the transfer plan look at (fewer near the season's end)
            "last_gw": max(int(c[3:]) for c in world["proj"].columns if c.startswith("xp_") and c != "xp_total"),
            "free_transfers": t.free_transfers, "players": players, "notes": t.notes,
            "chips": [{"code": c, "name": CHIP_NAMES.get(c, c)} for c in t.chips],
            "xp": round(sum(p["xp"] * (2 if p["captain"] else 1) for p in players if not p["bench"]), 1),
        }

    def team(self, entry: int) -> dict:
        with self._lock:
            world = self._world()
            return self._team_view(world, self._team(world, entry))

    # -- player cards ---------------------------------------------------------
    def _defcon_threshold(self, pos: int) -> int | None:
        """Defensive actions needed in a match for the DefCon points (goalkeepers can't earn them)."""
        v = model_config(self.cfg["model"])["defcon"]["threshold"].get({2: "DEF", 3: "MID", 4: "FWD"}.get(pos))
        return int(v) if v else None

    def _history(self, pid: int) -> list[dict]:
        return self.client.element_summary(pid)["history"]

    def _recent(self, pid: int, threshold: int | None, n: int = 5) -> list[dict]:
        """Last `n` gameweeks played by the player's club (a double gameweek is summed)."""
        rows = self._histories.get(pid, lambda: self._history(pid))
        weeks: dict[int, dict] = {}
        for r in rows:
            w = weeks.setdefault(r["round"], {"gw": r["round"], "points": 0, "minutes": 0, "xg": 0.0, "xa": 0.0,
                                              "defcon": 0, "defcon_hits": 0})
            actions = int(r.get("defensive_contribution") or 0)
            w["defcon"] += actions
            w["defcon_hits"] += int(bool(threshold) and actions >= threshold)
            w["points"] += r["total_points"]
            w["minutes"] += r["minutes"]
            w["xg"] += float(r.get("expected_goals") or 0)
            w["xa"] += float(r.get("expected_assists") or 0)
        return [{**w, "xg": round(w["xg"], 2), "xa": round(w["xa"], 2)} for _, w in sorted(weeks.items())[-n:]]

    def _matches(self, world: dict, team: int, n: int = 3) -> list[dict]:
        tm, out = world["tm"], []
        for f in sorted(world["fx"], key=lambda f: f.get("event") or 99):
            gw = f.get("event")
            if gw is None or not world["gw"] <= gw < world["gw"] + n or team not in (f["team_h"], f["team_a"]):
                continue
            home = f["team_h"] == team
            opp = f["team_a"] if home else f["team_h"]
            out.append({"gw": gw, "opponent": world["short"][opp], "home": home,
                        "team_goals": round(float(tm.expected_goals(team, opp, home)), 2),
                        "clean_sheet": round(float(tm.p_clean_sheet(team, opp, home)), 2)})
        return out

    def card(self, pid: int) -> dict:
        """Everything shown when a player is tapped, and what the AI is given about them."""
        with self._lock:
            world = self._world()
            if pid not in world["elements"]:
                raise TeamError("Unknown player.")
            p = world["elements"][pid]
            threshold = self._defcon_threshold(p["element_type"])
            return {
                **self._player(world, pid),
                "season": {
                    "points": p.get("total_points"), "points_per_game": p.get("points_per_game"),
                    "starts": p.get("starts"), "minutes": p.get("minutes"),
                    "xg_per_90": p.get("expected_goals_per_90"), "xa_per_90": p.get("expected_assists_per_90"),
                    "owned_percent": p.get("selected_by_percent"),
                },
                "recent": self._recent(pid, threshold),
                "defcon": {"threshold": threshold, "per_90": p.get("defensive_contribution_per_90")},
                "breakdown": world["rows"][pid].get("parts") or {},
                "matches": self._matches(world, p["team"]),
            }

    def cards_for(self, result: dict) -> dict[int, dict]:
        """Cards for every player the write-up talks about."""
        ids = {p["id"] for p in result["team"]["players"] if p["news"]}
        for o in result["options"]:
            ids |= {t[side]["id"] for t in o["transfers"] for side in ("out", "in")}
            ids |= {p["id"] for p in o["squad"] if p["captain"]}
        with self._lock:
            known = self._world()["elements"]
            missing = [pid for pid in sorted(ids) if pid in known and not self._histories.fresh(pid)]
            # The workers only talk to FPL: they must not take the lock (we hold it while waiting)
            # or touch the caches.
            for pid, rows in fetch_all(self._history, missing).items():
                self._histories.put(pid, rows)
            return {pid: self.card(pid) for pid in sorted(ids)}

    # -- suggestions ----------------------------------------------------------
    def suggest(self, entry: int, chip: str | None = None, free_transfers: int | None = None,
                bank: float | None = None, allow_hits: bool = False, sell: list[int] | None = None) -> dict:
        with self._lock:
            world = self._world()
            t = self._team(world, entry)
            if chip and chip not in t.chips:
                raise TeamError(f"{CHIP_NAMES.get(chip, chip)} isn't available to this team in GW{world['gw']}.")
            ft = t.free_transfers if free_transfers is None else free_transfers
            money = t.bank / 10 if bank is None else bank
            sell = sorted(set(sell or []))
            if set(sell) - set(t.selling):
                raise TeamError("You can only sell players who are in your squad.")
            if len(sell) > ft and not allow_hits and chip not in ("wildcard", "freehit"):
                raise TeamError(f"Selling {len(sell)} player(s) needs {len(sell)} free transfer(s) and you have {ft}. "
                                "Sell fewer, or allow extra transfers for -4 points.")
            key = (entry, world["gw"], chip, ft, money, allow_hits, tuple(sell))
            return self._suggestions.get(key, lambda: self._solve(world, t, chip, ft, money, allow_hits, sell))

    def _solve(self, world: dict, t: TeamState, chip: str | None, ft: int, bank: float, allow_hits: bool,
               sell: list[int]) -> dict:
        gw, proj = world["gw"], world["proj"]
        cfg = copy.deepcopy(self.cfg)
        cfg["allow_hits"] = allow_hits
        cfg["max_transfers_per_gw"] = max(cfg["max_transfers_per_gw"], min(ft, cfg["max_free_transfers"]))
        state = SquadState(picks={pid: s / 10 for pid, s in t.selling.items()}, bank=bank, free_transfers=ft)
        if chip == "bboost":
            cfg["bench_boost_gw"] = gw
        if chip in ("wildcard", "freehit"):
            state.unlimited_first_gw = True
        if chip == "freehit":   # the squad reverts afterwards, so only this GW counts
            later = [c for c in proj.columns if c.startswith("xp_") and c not in (f"xp_{gw}", "xp_total")]
            proj = proj.drop(columns=later).assign(xp_total=proj[f"xp_{gw}"])
            cfg["min_gain_per_transfer"] = 0.0

        # the "keep everyone" comparison ignores the sell list
        no_moves = {**cfg, "transfers_by_gw": {gw: 0}}
        base_state = SquadState(picks=state.picks, bank=bank, free_transfers=ft)
        roll = solve(proj, base_state, no_moves, time_limit=30)
        if sell:
            cfg["sell"] = sell
            cfg["max_transfers_per_gw"] = max(cfg["max_transfers_per_gw"], len(sell))
        try:
            if chip in ("wildcard", "freehit"):
                plans = [solve(proj, state, cfg, time_limit=30)]
            else:
                plans = candidate_plans(proj, state, cfg, N_OPTIONS + 1)
        except RuntimeError:
            if not sell:
                raise
            plans = []
        moves = [p for p in plans if p["gameweeks"][0]["transfers_in"]][:N_OPTIONS]
        if sell and not moves:
            raise TeamError("No legal replacement fits your budget and the 3-per-club rule. Try selling someone else.")

        keep = self._option(world, t, roll, roll, chip)
        options = [self._option(world, t, p, roll, chip) for p in moves]
        if not sell:   # keeping the squad isn't an option once you've said who goes
            options.append(keep)
        options.sort(key=lambda o: -o["score"])
        return {
            "team": self._team_view(world, t), "gw": gw, "chip": chip,
            "chip_name": CHIP_NAMES.get(chip) if chip else None,
            "free_transfers": ft, "bank": bank, "allow_hits": allow_hits,
            "sell": [world["elements"][i]["web_name"] for i in sell], "keep_xp": keep["xp"],
            "horizon": 1 if chip == "freehit" else cfg["horizon"], "options": options,
        }

    def _lineup_changes(self, world: dict, t: TeamState, squad: list[dict]) -> dict:
        """How the suggested XI, formation and armbands differ from the team as it stands."""
        name = lambda pid: world["elements"][pid]["web_name"]  # noqa: E731
        pos = lambda pid: world["elements"][pid]["element_type"]  # noqa: E731
        formation = lambda ids: "-".join(str(sum(pos(i) == k for i in ids)) for k in (2, 3, 4))  # noqa: E731
        old_xi = {p["element"] for p in t.picks if p["position"] <= 11}
        new_xi = {p["id"] for p in squad if not p["bench"]}
        owned = set(t.selling)

        def armband(flag: str, key: str) -> dict:
            before = next((p["element"] for p in t.picks if p[flag]), None)
            after = next(p["id"] for p in squad if p[key])
            return {"from": None if before is None else name(before), "to": name(after), "changed": before != after}

        def players(ids: set[int]) -> list[dict]:
            return [{"id": i, "name": name(i)} for i in sorted(ids, key=lambda i: (pos(i), name(i)))]

        return {
            "formation_before": formation(old_xi), "formation_after": formation(new_xi),
            "promoted": players((new_xi - old_xi) & owned),          # owned, off the bench
            "benched": players((old_xi - new_xi) & {p["id"] for p in squad}),
            "new_starters": players(new_xi - owned),
            "new_on_bench": players({p["id"] for p in squad} - new_xi - owned),
            "captain": armband("is_captain", "captain"), "vice": armband("is_vice_captain", "vice"),
        }

    def _option(self, world: dict, t: TeamState, plan: dict, roll: dict, chip: str | None) -> dict:
        first = plan["gameweeks"][0]
        outs = sorted(first["transfers_out"], key=lambda p: (p["pos"], -p["cost"]))
        ins = sorted(first["transfers_in"], key=lambda p: (p["pos"], -p["cost"]))
        bought = {p["id"] for p in ins}

        def player(p: dict, bench: bool) -> dict:
            return {**self._player(world, p["id"], t.selling.get(p["id"])), "bench": bench,
                    "captain": p["id"] == first["captain"]["id"], "vice": p["id"] == first["vice"]["id"],
                    "new": p["id"] in bought}

        squad = [player(p, False) for p in first["starting_xi"]] + [player(p, True) for p in first["bench"]]
        hit = 4 * first["hits"]
        xp = first["xp_xi"] - hit
        if chip == "bboost":
            xp += sum(p["xp"] for p in first["bench"])
        if chip == "3xc":
            xp += first["captain"]["xp"]
        return {
            "roll": not ins,
            "transfers": [{"out": self._player(world, o["id"], t.selling.get(o["id"])),
                           "in": self._player(world, i["id"])} for o, i in zip(outs, ins)],
            "hit": hit, "bank_after": first["bank"], "squad": squad,
            "lineup": self._lineup_changes(world, t, squad),
            "xp": round(xp, 1),
            "score": round(plan["objective"], 2),
            "gain": round(plan["objective"] - roll["objective"], 1),
            "later": [{"gw": g["gw"], "out": [p["name"] for p in g["transfers_out"]],
                       "in": [p["name"] for p in g["transfers_in"]]}
                      for g in plan["gameweeks"][1:] if g["transfers_in"]],
        }
