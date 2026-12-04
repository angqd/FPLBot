"""Web UI backend, end to end through the HTTP API on synthetic data. Only FPL and the LLM are faked."""
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from fplbot import config  # noqa: E402
from fplbot.config import load_config  # noqa: E402
from fplbot.data import fpl_client  # noqa: E402
from fplbot.data.fpl_client import MAX_IN_FLIGHT, FPLClient  # noqa: E402
from fplbot.data.minutes import attach_minute_history  # noqa: E402
from fplbot.model.team_strength import parse_results_csv  # noqa: E402
from fplbot.web.app import create_app  # noqa: E402
from fplbot.web.engine import Engine  # noqa: E402
from fplbot.web.team_state import free_transfers, load_team, purchase_prices, selling_price  # noqa: E402
from tests import make_fixture  # noqa: E402

ENTRY = 42


class FakeFPL:
    def __init__(self):
        self.bs, self.fx = make_fixture.make()
        for f in self.fx:
            if f["event"] < make_fixture.NEXT_GW:
                f.update(finished=True, kickoff_time=f"2026-09-{f['event']:02d}T14:00:00Z")
        self.bs["chips"] = [{"name": n, "start_event": 1, "stop_event": 19} for n in ("wildcard", "bboost")]
        # a cheap legal squad: shape 2/5/5/3, one player per club
        self.picks, clubs, position = [], set(), 1
        for pos, count in ((1, 2), (2, 5), (3, 5), (4, 3)):
            pool = sorted((p for p in self.bs["elements"] if p["element_type"] == pos), key=lambda p: p["now_cost"])
            for p in [p for p in pool if p["team"] not in clubs]:
                if count and p["team"] not in clubs:
                    self.picks.append(p["id"])
                    clubs.add(p["team"])
                    count -= 1
        # the last squad player was an ever-present on season totals, until `live` benches him
        next(p for p in self.bs["elements"] if p["id"] == self.picks[-1]).update(
            minutes=1080, starts=12, status="a", news="", chance_of_playing_next_round=None)

    def bootstrap(self):
        return self.bs

    def fixtures(self):
        return self.fx

    def entry(self, entry):
        return {"name": "<b>Testers</b>", "player_first_name": "A", "player_last_name": "B",
                "current_event": 12, "started_event": 1}

    def entry_history(self, entry):
        return {"chips": [{"name": "bboost", "event": 5}],
                "current": [{"event": g, "bank": 30, "event_transfers": 0, "event_transfers_cost": 0}
                            for g in range(1, 13)]}

    def entry_picks(self, entry, gw):
        return {"picks": [{"element": e, "position": i + 1, "is_captain": i == 0, "is_vice_captain": i == 1}
                          for i, e in enumerate(self.picks)]}

    def entry_transfers(self, entry):
        return []

    def live(self, gw):
        # everyone played 90 every week, except the last squad player: benched from GW10
        return {"elements": [{"id": p["id"], "stats": {"minutes": 0 if p["id"] == self.picks[-1] and gw >= 10 else 90,
                                                      "starts": 0 if p["id"] == self.picks[-1] and gw >= 10 else 1}}
                             for p in self.bs["elements"]]}

    def element_summary(self, pid):
        return {"history": [{"round": g, "total_points": 2, "minutes": 90, "expected_goals": "0.10",
                             "expected_assists": "0.05", "value": 50, "defensive_contribution": 11} for g in (7, 8, 9, 10, 11, 12, 12)]}

    def league_standings(self, league_id):
        return {"league": {"name": "Mates"},
                "standings": {"results": [{"entry": ENTRY, "entry_name": "Testers", "player_name": "A B"}]}}


@pytest.fixture(scope="module")
def client():
    fpl = FakeFPL()
    results = parse_results_csv(make_fixture.make_results().to_csv(index=False))
    engine = Engine(client=fpl, cfg=load_config().raw, results=results)
    return TestClient(create_app(engine))


def test_lookup_then_suggest(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client.get("/api/league/7").json()["entries"][0]["entry"] == ENTRY

    team = client.get(f"/api/team/{ENTRY}").json()
    assert len(team["players"]) == 15 and team["free_transfers"] == 5 and team["bank"] == 3.0
    assert [c["code"] for c in team["chips"]] == ["wildcard"]  # bench boost already used

    r = client.post("/api/suggest", json={"entry": ENTRY, "free_transfers": 1}).json()
    assert any(o["roll"] for o in r["options"])
    current = {p["id"] for p in team["players"] if not p["bench"]}
    for o in r["options"]:
        assert len(o["squad"]) == 15 and sum(not p["bench"] for p in o["squad"]) == 11
        lineup, suggested = o["lineup"], {p["id"] for p in o["squad"] if not p["bench"]}
        assert sum(map(int, lineup["formation_after"].split("-"))) == 10
        assert {p["id"] for p in lineup["promoted"] + lineup["new_starters"]} == suggested - current
        assert lineup["captain"]["to"] == next(p["name"] for p in o["squad"] if p["captain"])
        assert len(o["transfers"]) <= 2 and o["hit"] == 0 and o["bank_after"] >= 0
    assert [o["score"] for o in r["options"]] == sorted((o["score"] for o in r["options"]), reverse=True)

    text = client.post("/api/explain", json={"entry": ENTRY, "free_transfers": 1}).json()
    assert text["source"] == "template" and len(text["options"]) == len(r["options"])

    card = client.get(f"/api/player/{team['players'][0]['id']}").json()
    assert [w["gw"] for w in card["recent"]] == [8, 9, 10, 11, 12]
    assert card["recent"][-1]["minutes"] == 180  # double gameweek summed
    assert card["matches"] and sum(card["breakdown"].values()) == pytest.approx(card["xp"], abs=0.05)
    assert client.get("/api/player/999999").status_code == 400


def test_recent_benching_lowers_expected_minutes(client):
    players = client.get(f"/api/team/{ENTRY}").json()["players"]
    benched = players[-1]["id"]
    assert client.get(f"/api/player/{benched}").json()["xmins"] < 60   # over 80 on season totals alone


def test_selling_chosen_players(client):
    team = client.get(f"/api/team/{ENTRY}").json()
    first, second = [p["id"] for p in team["players"] if p["pos"] == 2][:2]
    r = client.post("/api/suggest", json={"entry": ENTRY, "free_transfers": 2, "sell": [first]}).json()
    assert r["sell"] and r["options"] and not any(o["roll"] for o in r["options"])
    for o in r["options"]:
        assert first in [t["out"]["id"] for t in o["transfers"]]
        assert first not in [p["id"] for p in o["squad"]]

    short = client.post("/api/suggest", json={"entry": ENTRY, "free_transfers": 1, "sell": [first, second]})
    assert short.status_code == 400 and "needs 2 free transfer" in short.json()["detail"]
    paid = client.post("/api/suggest", json={"entry": ENTRY, "free_transfers": 1, "sell": [first, second], "allow_hits": True}).json()
    assert paid["options"][0]["hit"] >= 4
    assert client.post("/api/suggest", json={"entry": ENTRY, "sell": [999999]}).status_code == 400

    card = client.get(f"/api/player/{first}").json()
    assert card["defcon"]["threshold"] == 10 and card["recent"][0]["defcon_hits"] == 1
    assert card["defcon_xp"] == pytest.approx(card["breakdown"]["defcon"])


def test_wildcard_and_unavailable_chip(client):
    r = client.post("/api/suggest", json={"entry": ENTRY, "chip": "wildcard"}).json()
    best = r["options"][0]
    assert len(best["transfers"]) > 2 and best["hit"] == 0
    res = client.post("/api/suggest", json={"entry": ENTRY, "chip": "bboost"})
    assert res.status_code == 400 and "Bench Boost" in res.json()["detail"]


def test_llm_gets_facts_without_user_text_and_bad_reply_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    sent = []

    class FakeLLM:
        def __init__(self, reply):
            self.responses = SimpleNamespace(create=lambda **kw: (sent.append(kw), reply)[1])

    fpl = FakeFPL()
    engine = Engine(client=fpl, cfg=load_config().raw,
                    results=parse_results_csv(make_fixture.make_results().to_csv(index=False)))
    n = len(engine.suggest(ENTRY, free_transfers=1)["options"])
    options = engine.suggest(ENTRY, free_transfers=1)["options"]
    bought = " ".join(t["in"]["name"] for t in options[0]["transfers"]) or "save"
    reasons = [{"number": i, "reason": f"why {i}"} for i in range(n)]
    body = {"headline": f"Go with {bought}", "summary": "s", "options": reasons[::-1], "risk": "r"}

    def ask(reply):
        api = TestClient(create_app(engine, llm=FakeLLM(SimpleNamespace(**reply))))
        return api.post("/api/explain", json={"entry": ENTRY, "free_transfers": 1}).json()

    out = ask({"status": "completed", "output_text": json.dumps(body)})
    assert out["options"] == [f"why {i}" for i in range(n)]  # matched by number, not by position
    assert "Testers" not in sent[0]["input"] and "recent_matches_oldest_first" in sent[0]["input"]
    assert sent[0]["store"] is True and "prompt" not in out and "second_opinion" not in out

    wrong_pick = {**body, "headline": "Someone else entirely"}
    assert ask({"status": "completed", "output_text": json.dumps(wrong_pick)})["source"] == "template"
    muddled = {**body, "options": [reasons[0]] * n}
    assert ask({"status": "completed", "output_text": json.dumps(muddled)})["source"] == "template"
    assert ask({"status": "incomplete", "output_text": ""})["source"] == "template"

    logged = [json.loads(line) for line in (tmp_path / "logs" / "ai.jsonl").read_text().splitlines()]
    assert logged[0]["output"]["headline"] == body["headline"] and "error" not in logged[0]
    errors = [line.get("error", "") for line in logged[1:]]
    assert "aren't about" in errors[0] and "don't match" in errors[1] and "response status" in errors[2]


# Warm-up and parallel fetching.

class SlowFPL(FakeFPL):
    """Takes a moment over each request and notes who asked for what, and how many at once."""

    def __init__(self):
        super().__init__()
        self.calls, self.busy, self.peak, self.broken = [], 0, 0, set()
        self._count = threading.Lock()
        for f in self.fx:
            f["finished"] = f["event"] <= 12

    def _slow(self, name, key, answer):
        with self._count:
            self.calls.append((name, key))
            self.busy += 1
            self.peak = max(self.peak, self.busy)
        try:
            time.sleep(0.02)
            if (name, key) in self.broken:
                raise httpx.ConnectError("down")
            return answer()
        finally:
            with self._count:
                self.busy -= 1

    def bootstrap(self):
        return self._slow("bootstrap", None, lambda: self.bs)

    def live(self, gw):
        return self._slow("live", gw, lambda: FakeFPL.live(self, gw))

    def element_summary(self, pid):
        return self._slow("element_summary", pid, lambda: FakeFPL.element_summary(self, pid))

    def entry(self, entry):   # joined late, so every owned player needs his price history
        return {**FakeFPL.entry(self, entry), "started_event": 8}

    def asked(self, name):
        return [k for n, k in self.calls if n == name]


def slow_engine(monkeypatch, tmp_path, fpl):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return Engine(client=fpl, cfg=load_config().raw,
                  results=parse_results_csv(make_fixture.make_results().to_csv(index=False)))


def test_warm_loads_the_shared_data_once(monkeypatch, tmp_path):
    fpl = SlowFPL()
    api = TestClient(create_app(slow_engine(monkeypatch, tmp_path, fpl)))
    fpl.broken = {("bootstrap", None)}
    down = api.get("/api/warm")
    assert down.status_code == 502 and "Couldn't reach FPL" in down.json()["detail"]
    fpl.broken, fpl.calls = set(), []
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda path: api.get(path), ["/api/warm"] * 3 + [f"/api/team/{ENTRY}"]))
    assert all(r.status_code == 200 for r in replies)
    assert replies[0].json() == {"gw": replies[3].json()["gw"]}
    assert len(fpl.asked("bootstrap")) == 1 and sorted(fpl.asked("live")) == list(range(1, 13))


def test_league_lookup_does_not_wait_for_a_warm_up(monkeypatch, tmp_path):
    started, release = threading.Event(), threading.Event()

    class Stuck(FakeFPL):
        def bootstrap(self):
            started.set()
            assert release.wait(10)
            return self.bs

    engine = slow_engine(monkeypatch, tmp_path, Stuck())
    with ThreadPoolExecutor(2) as pool:
        warming = pool.submit(engine.warm)
        assert started.wait(5)
        try:
            assert pool.submit(engine.league, 7).result(timeout=5)["name"] == "Mates"
        finally:
            release.set()
        assert warming.result(timeout=10)["gw"]


def test_parallel_minutes_match_one_at_a_time_and_fall_back(monkeypatch, tmp_path):
    def run(fpl, cache):
        bs = copy.deepcopy(fpl.bs)
        ok = attach_minute_history(fpl, bs, fpl.fx, cache_dir=tmp_path / cache)
        return ok, [p.get("minute_history") for p in bs["elements"]]

    fpl = SlowFPL()
    for event in fpl.bs["events"]:
        event["data_checked"] = event["id"] <= 5
    parallel = run(fpl, "a")
    weeks = fpl.asked("live")
    assert parallel[0] and 1 < fpl.peak <= MAX_IN_FLIGHT and len(weeks) > MAX_IN_FLIGHT
    with monkeypatch.context() as m:
        m.setattr(fpl_client, "MAX_IN_FLIGHT", 1)
        assert run(fpl, "b") == parallel
    fpl.calls = []
    assert run(fpl, "a") == parallel                              # final weeks come from disk
    assert sorted(fpl.asked("live")) == [g for g in sorted(weeks) if g > 5]
    fpl.broken = {("live", sorted(weeks)[0])}
    ok, histories = run(fpl, "c")
    assert not ok and set(map(str, histories)) == {"None"} and fpl.busy == 0


def test_parallel_price_histories_and_cards(monkeypatch, tmp_path):
    fpl = SlowFPL()
    engine = slow_engine(monkeypatch, tmp_path, fpl)
    team = load_team(fpl, fpl.bs, ENTRY, 13)
    assert sorted(fpl.asked("element_summary")) == sorted(fpl.picks) and 1 < fpl.peak <= MAX_IN_FLIGHT
    with monkeypatch.context() as m:
        m.setattr(fpl_client, "MAX_IN_FLIGHT", 1)
        assert load_team(fpl, fpl.bs, ENTRY, 13) == team

    result = engine.suggest(ENTRY, free_transfers=1)
    result["team"]["players"][0]["news"] = result["team"]["players"][1]["news"] = "knock"
    fpl.calls, fpl.peak = [], 0
    cards = engine.cards_for(result)
    assert sorted(fpl.asked("element_summary")) == sorted(cards) and 1 < fpl.peak <= MAX_IN_FLIGHT
    fpl.calls = []
    assert engine.cards_for(result) == cards and not fpl.calls    # histories were cached
    alone = slow_engine(monkeypatch, tmp_path, fpl)
    assert {pid: alone.card(pid) for pid in cards} == cards

    fpl.broken = {("element_summary", fpl.picks[3])}
    api = TestClient(create_app(slow_engine(monkeypatch, tmp_path, fpl)))
    assert api.get(f"/api/team/{ENTRY}").status_code == 502 and fpl.busy == 0


def test_client_paces_threads_caps_requests_and_retries(monkeypatch):
    starts, tokens, seen = [], ["old", "new"], []
    count, busy, peak = threading.Lock(), [0], [0]

    def answer(request):
        with count:
            starts.append(time.monotonic())
            busy[0] += 1
            peak[0] = max(peak[0], busy[0])
        time.sleep(0.15)
        with count:
            busy[0] -= 1
        if "my-team" in request.url.path:
            seen.append(request.headers["X-API-Authorization"])
            return httpx.Response(401 if len(seen) == 1 else 200, json={})
        return httpx.Response(200, json={})

    auth = SimpleNamespace(access_token=lambda: tokens[0], invalidate=lambda: tokens.pop(0))
    client = FPLClient(auth=auth, min_interval=0.02)
    client._http = httpx.Client(base_url=fpl_client.BASE, transport=httpx.MockTransport(answer))
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(client.element_summary, range(12)))
    gaps = [b - a for a, b in zip(sorted(starts), sorted(starts)[1:])]
    assert peak[0] == MAX_IN_FLIGHT and min(gaps) > 0.01 and starts[-1] - starts[0] < 12 * 0.15
    assert client.my_team(1) == {} and seen == ["Bearer old", "Bearer new"]


# Unit tables: budget and free-transfer maths, where edge cases are hard to reach from outside.

@pytest.mark.parametrize("paid,now,sells", [(55, 55, 55), (55, 56, 55), (55, 63, 59), (60, 57, 57)])
def test_selling_price(paid, now, sells):
    assert selling_price(paid, now) == sells


@pytest.mark.parametrize("weeks,chips,expected", [
    ([], [], 1),
    ([(2, 0, 0), (3, 0, 0)], [], 3),
    ([(g, 0, 0) for g in range(2, 12)], [], 5),                       # capped
    ([(2, 0, 0), (3, 2, 0)], [], 1),                                  # used both
    ([(2, 3, 4)], [], 1),                                             # -4 hit
    ([(2, 0, 0), (3, 9, 0)], [{"name": "wildcard", "event": 3}], 2),  # chip week keeps the bank
])
def test_free_transfers(weeks, chips, expected):
    history = [{"event": g, "event_transfers": n, "event_transfers_cost": c} for g, n, c in weeks]
    assert free_transfers(history, chips, started=1, next_gw=len(weeks) + 2) == expected


def test_purchase_prices_ignore_free_hit_and_use_first_gw_price():
    elements = {1: {"now_cost": 70}, 2: {"now_cost": 50}, 3: {"now_cost": 90}}
    transfers = [{"element_in": 1, "element_in_cost": 64, "event": 4, "time": "a"},
                 {"element_in": 2, "element_in_cost": 49, "event": 6, "time": "b"}]  # free hit week
    history = {2: [{"round": 3, "value": 45}], 3: [{"round": 2, "value": 99}, {"round": 3, "value": 85}]}
    paid = purchase_prices([1, 2, 3], transfers, [{"name": "freehit", "event": 6}], 3, elements, history.get)
    assert paid == {1: 64, 2: 45, 3: 85}
