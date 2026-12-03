"""Single-shot LLM write-up of the solver's options. The model only explains: the engine alone decides
which option is recommended. Without an API key, or if the call fails, a templated write-up is returned.

Every AI call is stored with OpenAI (visible in its dashboard logs) and appended to
DATA_DIR/logs/ai.jsonl so past advice can be checked against what happened."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone

from fplbot import config

log = logging.getLogger(__name__)

MODEL = os.environ.get("FPLBOT_EXPLAIN_MODEL", "gpt-6-luna")

SYSTEM = """You are the friendly voice of FplBot, a Fantasy Premier League helper. Under a set of transfer suggestions you write a short explanation of them.

Who reads it: a casual football fan on their phone. They know what goals, clean sheets and minutes are. They don't know how the numbers were calculated and don't care about the model behind them.

How to write:
- Lead with what to do, then the main football reason, then the catch.
- Say what a number means for the decision instead of reciting data. Use only the one or two numbers that matter most in each sentence or two, rounded sensibly.
- "Expected points", "expected goals", "clean sheet" and "DefCon" (bonus points for defensive work) are fine. The first time you use one, explain it in a few plain words, for example "expected points (our estimate of what he'll score)" or "expected goals (how good his chances have been)".
- Never use analyst or software words such as horizon, optimiser, solver, model output, baseline, projection breakdown, gain, roll, index or option number. Say "the next five matches", "save your transfer", "about the same", and name the players.
- Speak as "we" for our estimates.
- Keep sentences short and conversational.

What you can rely on: only the facts in the JSON. Your own football knowledge may be out of date, so any claim about form, injuries, fixtures, clubs or prices that isn't in the data would mislead the reader. You can't change, invent or re-rank transfers.

If the manager has decided to sell certain players, accept that: judge the replacements and don't argue for keeping them. You may mention briefly if selling costs points compared with keeping the squad.

Each suggestion also comes with a starting team. Alongside the transfer, the summary must say who to captain (and whether that's a change), and must call out a formation change and who moves into or out of the team whenever there is one. Captaincy is one short sentence, not the headline. The extra points this week include those team changes, not just the transfer, so don't credit them all to the new signing.

The recommendation: suggestions are listed in our order, and the first one is our recommendation. It is already decided. The headline and summary must be about that first suggestion, naming the players bought. Never say or imply that you would pick a different suggestion, or that another one is better or safer. If there is a real worry about the recommendation, such as the minutes we expect compared with minutes actually played lately, or injury news, put it in the risk as something to check, without proposing an alternative. When the recommendation is only about the same as saving the transfer, say it's close. Keep this week and the coming matches separate: never present one as the other.

For each suggestion, give one reason that describes that suggestion only, and return it with that suggestion's number.

Length: headline under 10 words; summary 3-4 short sentences; one reason of 1-2 sentences for each suggestion; risk 1-2 sentences."""


def _object(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


TEXT = {"type": "string"}
SCHEMA = _object(
    headline=TEXT,
    summary=TEXT,
    options={"type": "array", "items": _object(number={"type": "integer"}, reason=TEXT),
             "description": "Exactly one entry per suggestion"},
    risk=TEXT,
)


def player_facts(card: dict) -> dict:
    """Plain field names on purpose: the model tends to repeat whatever words it's given."""
    season = card["season"]
    d = {
        "club": card["club"], "price_in_millions": card["price"],
        "expected_points_this_week": round(card["xp"], 1),
        "expected_points_over_coming_matches": round(card["xp_horizon"], 1),
        "minutes_we_expect_this_week": card["xmins"],
        "defcon_defensive_work": {
            "expected_points_this_week_from_it": card["defcon_xp"],
            "defensive_actions_needed_in_a_match_for_2_points": card["defcon"]["threshold"],
            "defensive_actions_per_90_minutes": card["defcon"]["per_90"],
        },
        "this_season": {
            "points": season["points"], "points_per_match": season["points_per_game"],
            "matches_started": season["starts"], "expected_goals_per_90_minutes": season["xg_per_90"],
            "expected_assists_per_90_minutes": season["xa_per_90"], "percent_of_managers_who_own_him": season["owned_percent"],
        },
        "recent_matches_oldest_first": [
            {"gameweek": w["gw"], "points": w["points"], "minutes": w["minutes"],
             "expected_goals": w["xg"], "expected_assists": w["xa"], "defensive_actions": w["defcon"]} for w in card["recent"]],
        "coming_matches": [
            {"gameweek": m["gw"], "opponent": m["opponent"], "venue": "home" if m["home"] else "away",
             "goals_we_expect_his_team_to_score": round(m["team_goals"], 1),
             "clean_sheet_chance_percent": round(100 * m["clean_sheet"])} for m in card["matches"]],
    }
    if card["news"]:
        d["injury_or_team_news"] = card["news"]
    return d


def versus_saving(gain: float) -> str:
    """The optimiser's gain is a weighted multi-match score, not a points total, so it's put in words."""
    if abs(gain) < 1:
        return "about the same"
    if gain < 0:
        return "worse"
    return "a bit better" if gain < 3 else "clearly better"


def facts(result: dict, cards: dict[int, dict]) -> dict:
    """What the model sees. Fantasy team and manager names are left out: they're user-written text."""
    suggestions = []
    for i, o in enumerate(result["options"]):
        suggestions.append({
            "number": i,
            "what_to_do": "save your transfer" if o["roll"] else
                          [{"sell": t["out"]["name"], "buy": t["in"]["name"]} for t in o["transfers"]],
            "team_expected_points_this_week": o["xp"],
            "extra_expected_points_THIS_WEEK_compared_with_saving": round(o["xp"] - result["keep_xp"], 1),
            "overall_value_over_all_coming_matches_compared_with_saving": versus_saving(o["gain"]),
            "points_deducted_for_extra_transfers": o["hit"],
            "captain": o["lineup"]["captain"]["to"],
            "captain_is_a_change": o["lineup"]["captain"]["changed"],
            "formation_now": o["lineup"]["formation_before"], "formation_suggested": o["lineup"]["formation_after"],
            "move_from_bench_into_team": [p["name"] for p in o["lineup"]["promoted"]],
            "move_from_team_to_bench": [p["name"] for p in o["lineup"]["benched"]],
            "new_signings_who_start_on_the_bench": [p["name"] for p in o["lineup"]["new_on_bench"]],
            "possible_later_transfers": [{"gameweek": g["gw"], "sell": g["out"], "buy": g["in"]} for g in o["later"]],
        })
    names = [c["name"] for c in cards.values()]
    return {
        "gameweek": result["gw"], "coming_matches_considered": result["horizon"],
        "chip_being_played": result["chip_name"], "free_transfers": result["free_transfers"],
        "players_the_manager_has_decided_to_sell": result["sell"],
        "money_in_bank_millions": result["bank"],
        "squad_players_with_news": [p["name"] for p in result["team"]["players"] if p["news"]],
        "suggestions": suggestions,
        "players": {c["name"] if names.count(c["name"]) == 1 else f"{c['name']} ({c['club']})": player_facts(c)
                    for c in cards.values()},
    }


def template(result: dict) -> dict:
    ahead = "this week" if result["horizon"] == 1 else f"over the next {result['horizon']} matches"

    def describe(o):
        if o["roll"]:
            return f"Save your transfer and keep the squad. We expect about {o['xp']:.0f} points this week."
        moves = ", ".join(f"sell {t['out']['name']} and buy {t['in']['name']}" for t in o["transfers"])
        hit = f", after losing {o['hit']} points for the extra transfer" if o["hit"] else ""
        value = versus_saving(o["gain"])
        extra = f"{value} as" if value == "about the same" else f"{value} than"
        keeping = "keeping your squad" if result["sell"] else "saving your transfer"
        return (f"{moves[0].upper() + moves[1:]}. We expect about {o['xp']:.0f} points this week{hit}; "
                f"{ahead} it looks {extra} {keeping}.")

    best = result["options"][0]
    headline = "Save your transfer this week" if best["roll"] else \
        "Bring in " + " and ".join(t["in"]["name"] for t in best["transfers"][:3])
    close = len(result["options"]) > 1 and best["score"] - result["options"][1]["score"] < 1
    flagged = [p["name"] for p in result["team"]["players"] if p["news"]]
    return {
        "headline": headline,
        "summary": describe(best) + (" The next idea is very close, so go with your preference." if close else ""),
        "options": [describe(o) for o in result["options"]],
        "risk": f"Check the team news for {', '.join(flagged)}." if flagged else
                "We can't see late team news, so check line-ups before the deadline.",
    }


def record(entry: dict):
    """Append one line per AI call. Never lets a logging problem break a suggestion."""
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    log.warning("AI call: gw=%s team=%s %.1fs tokens=%s%s", entry["gw"], entry["team_id"], entry["seconds"],
                entry.get("tokens"),
                f" FAILED {entry['error']}" if entry.get("error") else "")
    try:
        path = config.DATA_DIR / "logs" / "ai.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("couldn't write the AI log: %s", e)


def checked(data: dict, result: dict) -> dict:
    """Reject a write-up that doesn't match the engine's options. Returns reasons in option order."""
    reasons = {r["number"]: r["reason"] for r in data["options"]}
    n = len(result["options"])
    if len(data["options"]) != n or set(reasons) != set(range(n)):
        raise ValueError("reasons don't match the suggestions")
    best = result["options"][0]
    lead = f"{data['headline']} {data['summary']}".casefold()
    wanted = ["sav", "keep", "hold"] if best["roll"] else [t["in"]["name"].casefold() for t in best["transfers"][:3]]
    if not (any if best["roll"] else all)(w in lead for w in wanted):
        raise ValueError("headline and summary aren't about the recommended option")
    return {**data, "options": [reasons[i] for i in range(n)]}


def explain(result: dict, cards: dict[int, dict], client=None) -> dict:
    fallback = {**template(result), "source": "template"}
    if client is None and not os.environ.get("OPENAI_API_KEY"):
        return fallback
    started = time.monotonic()
    entry = {"gw": result["gw"], "team_id": result["team"]["entry"], "model": MODEL, "chip": result["chip"], "sell": result["sell"],
             "suggestions": ["save" if o["roll"] else ", ".join(f"{t['out']['name']} -> {t['in']['name']}" for t in o["transfers"])
                             for o in result["options"]]}
    try:
        if client is None:
            from openai import OpenAI

            client = OpenAI(timeout=30, max_retries=1)
        reply = client.responses.create(
            model=MODEL,
            instructions=SYSTEM,
            input=json.dumps(facts(result, cards), ensure_ascii=False),
            reasoning={"effort": "low"},
            text={"format": {"type": "json_schema", "name": "explanation", "schema": SCHEMA, "strict": True}},
            max_output_tokens=8000,
            store=True,
            metadata={"app": "fplbot", "gameweek": str(result["gw"]), "team_id": str(result["team"]["entry"])},
        )
        usage = getattr(reply, "usage", None)
        entry.update(response_id=getattr(reply, "id", None),
                     tokens=None if usage is None else [usage.input_tokens, usage.output_tokens])
        if reply.status != "completed":
            raise ValueError(f"response status {reply.status}")
        data = json.loads(reply.output_text)   # empty on a refusal, which also falls back
        entry["output"] = data
        data = checked(data, result)
        record({**entry, "seconds": round(time.monotonic() - started, 1)})
        return {**data, "source": MODEL}
    except Exception as e:  # noqa: BLE001 - the suggestion must still show
        record({**entry, "seconds": round(time.monotonic() - started, 1), "error": f"{type(e).__name__}: {e}"})
        return fallback
