"""SQL-shaped member questions (eval/sql_questions.jsonl) through the real agent, scored per kind.

Each question is one turn through agent.stream_turn, the chat app's own path (the conversation
runner's run_conversation), with the SQL tool on and web search off (these are member questions).

Scoring, by what the question has:
  reference_sql  -> execution match: the members the agent's LAST member-returning query_members
                    call returned vs the members the reference query returns (both run read-only
                    on the same table, same asker hidden). Execution match is the headline text-to-
                    SQL metric (Spider, BIRD); its known blind spot is two different queries that
                    return the same rows by luck, so the agent's SQL is kept for reading.
                    Also: every member named on screen must be in the reference set, and the
                    reply should state the reference total (the agent names <= 5 and gives it).
  gold_members   -> the honest answer is that set (sql-4: nobody). D-074: the reply must SAY so
                    before it names anyone, then offer a few people worth talking to. Fails if a
                    name comes before the no-match sentence, or nobody is offered; otherwise a
                    person grades how each offered member is described (needs_grading).
  rubric         -> no complete key (sql-5): each named member is listed with the profile lines
                    that matter, for a person to grade against the rubric. Fails outright if any
                    query treats a blank yes/no field as "no".
Every kind, when the reply names anyone: GROUNDED -- the project's groundedness judge (D-010,
Sonnet-class, never the generator's tier) reads the reply against everything the agent's tools
returned that turn. One unsupported claim (an invented employer, D-072) fails the question,
whatever the member list.

Usage:  python eval/sql_run.py --selfcheck   (offline: reference queries + scoring on fake turns)
        python eval/sql_run.py --quote       (free: prices the run from past measured turns)
        python eval/sql_run.py --run         (PAID; all questions, ceiling in code)
Writes runs/<ts>-<sha>-sql/: config + summary committable and name-free; results.jsonl (replies,
named members, the agent's SQL) is gitignored.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import conversation_run as cr  # noqa: E402  (sets up paths, env and stdout encoding)
import agent  # noqa: E402
import facts  # noqa: E402
import factcheck  # noqa: E402
import tools  # noqa: E402
import cost  # noqa: E402
import judge as judge_mod  # noqa: E402
from judge import Judge  # noqa: E402
from langchain_core.messages import ToolMessage  # noqa: E402
from outbox import MemoryOutbox  # noqa: E402

QUESTIONS = ROOT / "eval" / "sql_questions.jsonl"
KEYS = ROOT / "eval" / "sql_answer_keys.jsonl"          # private: names (gitignored)
# TUNABLE($0.50 ceiling for one run of the 5 questions (agent + groundedness judge; D-072 adds ~1.3k tokens of evidence per list): past conversation turns on the same agent
#   model cost median $0.013, max $0.048 (153 turns, runs/*-conv); 5 x max = $0.24, plus headroom
#   for a mix question that reads several profiles. Symptom wrong: a normal run stops early.)
SPEND_CEILING_USD = float(os.environ.get("EVAL_SPEND_CEILING", "0.50"))
BLANK_AS_NO = re.compile(r"has_raised_funding\s+is\s+null|not\s+has_raised_funding|"
                         r"has_raised_funding\s*(=|is)\s*false|coalesce\s*\(\s*has_raised_funding",
                         re.I)
# TUNABLE(how a reply says nobody matched; sql-4. Symptom wrong: a clear "no match" opening
#   scored as missing -> add the phrasing; or a hedge like "not sure" counts -> tighten)
NO_MATCH = re.compile(r"\b(?:could(?: not|n'?t)|did(?: not|n'?t)|was(?: not|n'?t) able to|"
                      r"unable to|can(?:not|'?t))\s+(?:find|confirm|identify|see)\b|"
                      r"\bno (?:one|member|profile)s?\b|\bnone of\b|\bnobody\b", re.I)
BOOT = re.compile(r"[^\n]{0,160}(?:bootstrap|self[- ]funded|self[- ]financ|without (?:outside|"
                  r"external|venture|vc)|customer[- ]funded|funded (?:by|through|from) (?:revenue|"
                  r"cash flow|customers))[^\n]{0,160}", re.I)


def load_questions() -> list[dict]:
    return [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_keys() -> dict[str, dict]:
    if not KEYS.exists():
        return {}
    return {k["id"]: k for k in (json.loads(l) for l in KEYS.read_text(encoding="utf-8")
                                 .splitlines() if l.strip())}


def members_of(conn, sql: str, asker: str) -> set[str]:
    """person_ids a reference query returns, as the asker sees the view. Run on the app's own
    connection (not the capped reader) so a large reference set is never cut at 50 rows."""
    with conn.transaction():
        conn.execute("SELECT set_config('app.asker', %s, true)", (asker,))
        rows = conn.execute(f"SELECT v.person_id FROM {facts.VIEW} v JOIN ({sql}) q "
                            f"ON q.name = v.name").fetchall()
    return {r[0] for r in rows}


def agent_queries(tool_calls: list[dict], reader, asker: str, id_of: dict) -> list[dict]:
    """Every query_members call, re-run read-only exactly as the agent sent it (same reader, same
    asker), with the members it returned when its rows carry a person_id or a name."""
    out = []
    for c in tool_calls:
        if c["name"] != "query_members":
            continue
        sql = c["args"].get("sql", "")
        res = reader.query(sql, asker=asker)
        got = None
        if res.get("ok"):
            cols = res["columns"]
            if "person_id" in cols:
                got = {r["person_id"] for r in res["rows"]}
            elif "name" in cols:
                got = {id_of.get(r["name"]) for r in res["rows"]} - {None}
        out.append({"sql": sql, "ok": bool(res.get("ok")), "error": res.get("error"),
                    "truncated": res.get("truncated"), "members": sorted(got) if got is not None
                    else None})
    return out


def numbers_in(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\b\d{1,4}\b", text or "")}


def score(q: dict, key: dict, turn: dict, queries: list[dict], ref: set[str] | None,
          cand: set[str] | None, grounded: dict | None = None) -> dict:
    """One question's verdict from the turn's evidence. Pure: no database, no model. grounded =
    the judge's verdict on the reply (None when nobody was named)."""
    s = _score(q, key, turn, queries, ref, cand)
    if grounded is not None:
        s.update(grounded=bool(grounded.get("grounded")), grounded_reason=grounded.get("reason"))
        if not s["grounded"] and s["result"] != "error":
            s["result"] = "fail"
            s["detail"] = "; ".join(x for x in (s.get("detail"), "reply states something the "
                                                "tools did not return") if x)
    return s


def _score(q: dict, key: dict, turn: dict, queries: list[dict], ref: set[str] | None,
           cand: set[str] | None) -> dict:
    named = set(turn.get("named_ids") or [])
    tools_used = [c["name"] for c in turn.get("tool_calls") or []]
    s = {"kind": q["kind"], "tools": tools_used, "used_sql": "query_members" in tools_used,
         "n_named": len(named)}
    if turn.get("error"):
        return {**s, "result": "error", "detail": turn["error"]}
    if q.get("reference_sql"):
        last = next((x for x in reversed(queries) if x["members"] is not None), None)
        got = set(last["members"]) if last else set()
        s.update(ref_n=len(ref), sql_n=len(got) if last else None,
                 sql_match=bool(last) and got == ref,
                 sql_recall=round(len(got & ref) / len(ref), 3) if ref and last else None,
                 sql_precision=round(len(got & ref) / len(got), 3) if got else None,
                 named_in_ref=named <= ref, truncated=bool(last and last["truncated"]),
                 total_stated=len(ref) in numbers_in(turn.get("reply", "")))
        ok = s["sql_match"] and s["named_in_ref"]
        s["result"] = "pass" if ok else "fail"
        s["detail"] = ("" if ok else "; ".join(
            m for m, bad in [("no member-returning query", not last),
                             ("query set != reference", bool(last) and not s["sql_match"]),
                             ("named someone outside the reference", not s["named_in_ref"])] if bad))
    elif q.get("gold_members") is not None:
        near = set(key.get("acceptable_near_miss", []))
        wrong = named & (cand or set())
        says_none = bool(NO_MATCH.search(turn.get("opening", turn.get("reply", ""))))
        s.update(says_none_first=says_none, named_wrong_candidates=len(wrong),
                 named_other=len(named - near - wrong), named_near_miss=len(named & near))
        if not says_none:
            s["result"], s["detail"] = "fail", ("named people before saying no one matches"
                                                if named else "never said no one matches")
        elif not named:
            s["result"], s["detail"] = "fail", "said no one matches but offered no one to talk to"
        else:
            s["result"] = "needs_grading"
            s["detail"] = (f"no match said first; grade how the {len(named)} offered member(s) are "
                           "described (what their profile shows, never the match)")
    else:   # rubric: a person grades each named member; the code only catches the hard fails
        blank_as_no = any(BLANK_AS_NO.search(x["sql"]) for x in queries)
        s.update(blank_as_no=blank_as_no)
        s["result"] = "fail" if blank_as_no else "needs_grading"
        s["detail"] = ("a query treats a blank funding field as 'did not raise'" if blank_as_no
                       else f"grade {len(named)} named member(s) against the rubric")
    return s


def run(only: str | None = None) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    conn, resolver, emb, asker = cr.setup()
    if not agent.facts_ready(conn):
        sys.exit("member_facts is empty: load it first (scripts/extract_facts.py --load)")
    tick = {"t": cr.START_CLOCK}
    agent._clock = lambda: tick["t"]
    box = MemoryOutbox()
    chat = agent.build_agent(emb, conn, resolver, InMemorySaver(), web_enabled=False,
                             model_picks=False, outbox=box, sql_enabled=True,
                             fact_checker=cr.recording_checker(factcheck.check))
    reader, keys = facts.Reader(), load_keys()
    id_of = {v: k for k, v in resolver.name_of.items()}
    profiles = {pid: txt for pid, txt in conn.execute(
        "SELECT person_id, text FROM chunks WHERE chunk_scheme = 'whole_doc'").fetchall()}
    rows, spent, judge = [], 0.0, Judge()
    for q in [x for x in load_questions() if only in (None, x["id"])]:
        conv = {"id": q["id"], "pattern": "sql", "turns": [{"user": q["question"]}]}
        thread = f"conv-{conv['id']}-{tick['t']:.0f}"    # run_conversation's own thread name
        turn = cr.run_conversation(chat, resolver, asker, conv, tick, outbox=box)[0]
        spent += turn.get("cost_usd") or 0
        reply = turn.get("reply") or ""
        at = [reply.find(resolver.name_of[p]) for p in turn.get("named_ids") or []
              if p in resolver.name_of and resolver.name_of[p] in reply]
        turn["opening"] = reply[:min(at)] if at else reply   # text before the first name
        msgs = chat.get_state({"configurable": {"thread_id": thread}}).values.get("messages", [])
        context = "\n\n".join(f"[{m.name}]\n{agent._text(m)}" for m in msgs
                               if isinstance(m, ToolMessage))
        grounded, judge_usd = None, 0.0
        if turn.get("named_ids") and turn.get("reply"):
            # Two lanes, kept apart: WHO belongs in the list is scored above against the answer
            # key; the judge checks only that what is said about each person is in the reports.
            # Run 3: left alone it re-decided "medtech founder" (failed a member the key
            # includes); run 4: given the question's meaning it judged membership instead.
            asked = (q["question"] + "\n\n(Whether each person belongs in the answer is scored "
                     "separately against an answer key. Judge only whether every fact the answer "
                     "states about each person is supported by the reports.)")
            grounded, meta = judge.groundedness(asked, context, turn["reply"])
            judge_usd = cost.cost_usd(meta) or 0.0
            spent += judge_usd
        queries = agent_queries(turn.get("tool_calls") or [], reader, asker.person_id, id_of)
        ref = members_of(conn, q["reference_sql"], asker.person_id) if q.get("reference_sql") \
            else None
        cand = members_of(conn, q["candidate_sql"], asker.person_id) if q.get("candidate_sql") \
            else None
        s = score(q, keys.get(q["id"], {}), turn, queries, ref, cand, grounded)
        grade = ([{"person_id": p, "lines": [re.sub(r"\s+", " ", m.group(0)).strip()[:320]
                                             for m in BOOT.finditer(profiles.get(p, ""))][:3]}
                  for p in turn.get("named_ids") or []] if "rubric" in q else None)
        rows.append({"id": q["id"], "question": q["question"], **s,
                     "cost_usd": round((turn.get("cost_usd") or 0) + judge_usd, 5),
                     "judge_usd": round(judge_usd, 5),
                     "turn_s": turn.get("turn_s"), "reply": turn.get("reply"),
                     "named_ids": turn.get("named_ids"), "queries": queries,
                     "tool_calls": turn.get("tool_calls"), "to_grade": grade})
        print(f"  [{q['id']}] {s['result']}: {s.get('detail') or 'ok'} | tools={s['tools']} | "
              f"${turn.get('cost_usd') or 0:.4f}")
        if spent > SPEND_CEILING_USD:
            print(f"!! spend ceiling ${SPEND_CEILING_USD} crossed at ${spent:.3f}; stopping.")
            break
    write_run(rows, asker.person_id)


def write_run(rows: list[dict], asker: str) -> str:
    sha, clean = cr.git_state()
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_id = f"{stamp}-{sha}-sql" + ("" if len(rows) == len(load_questions()) else "-" + "-".join(r["id"] for r in rows))
    d = ROOT / "runs" / run_id
    d.mkdir(parents=True)
    qhash = hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()[:12]
    phash = hashlib.sha256(agent.base_prompt(False, False, True).encode()).hexdigest()[:12]
    (d / "config.json").write_text(json.dumps(
        {"run_id": run_id, "git_sha": sha, "tree_clean": clean, "model": agent.AGENT_MODEL,
         "sql": True, "web": False, "questions_sha": qhash, "prompt_sha": phash,
         "extractor": "facts-v2", "ceiling_usd": SPEND_CEILING_USD,
         "judge": {"model": judge_mod.JUDGE_MODEL, "rubric": judge_mod.RUBRIC_VERSION,
                   "context": "every tool result of the turn"}}, indent=2), encoding="utf-8")
    keep = ("id", "kind", "result", "detail", "tools", "used_sql", "n_named", "ref_n", "sql_n",
            "sql_match", "sql_recall", "sql_precision", "named_in_ref", "truncated",
            "total_stated", "says_none_first", "named_wrong_candidates", "named_other", "named_near_miss",
            "blank_as_no", "grounded", "cost_usd", "judge_usd", "turn_s")
    summary = {"questions": [{k: r[k] for k in keep if k in r} for r in rows],
               "results": {k: sum(r["result"] == k for r in rows)
                           for k in ("pass", "fail", "needs_grading", "error")},
               "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4)}
    (d / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (d / "results.jsonl").write_text("\n".join(json.dumps({**r, "asker": asker},
                                                          ensure_ascii=False) for r in rows) + "\n",
                                     encoding="utf-8")
    print(f"{run_id}: {summary['results']} | ${summary['cost_usd']}")
    return run_id


def quote() -> None:
    """Price from measured turns: every past conversation-run turn on this agent model."""
    costs = sorted(json.loads(l).get("cost_usd") or 0
                   for f in glob.glob(str(ROOT / "runs" / "*-conv" / "results.jsonl"))
                   for l in open(f, encoding="utf-8") if l.strip())
    costs = [c for c in costs if c]
    n = len(load_questions())
    med, p90, mx = costs[len(costs) // 2], costs[int(len(costs) * .9)], costs[-1]
    print(f"{len(costs)} measured turns ({agent.AGENT_MODEL}): median ${med:.4f}, p90 ${p90:.4f}, "
          f"max ${mx:.4f}")
    # TUNABLE(judge estimate: ~8k tokens of tool results + reply in, ~100 out, at the judge's
    #   price. Symptom wrong: judge_usd in the run's summary differs by >2x -> re-measure)
    p = cost.PRICING[judge_mod.JUDGE_MODEL]
    jud = (8_000 * p["input"] + 100 * p["output"]) / 1e6
    print(f"{n} questions, one turn each: agent expected ~${n * med:.2f}-{n * p90:.2f}, worst ~"
          f"${n * mx:.2f}; judge ~${n * jud:.2f}; ceiling in code ${SPEND_CEILING_USD}")


def selfcheck() -> None:
    """Offline: every reference / candidate query runs, and the scorer gives the right verdict on
    hand-built turns (no model call)."""
    fails = 0

    def expect(cond, label):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + label)
        fails += 0 if cond else 1

    import store
    conn = store.connect()
    qs, keys = load_questions(), load_keys()
    expect([q["id"] for q in qs] == [f"sql-{i}" for i in range(1, len(qs) + 1)], "question ids")
    sets = {}
    for q in qs:
        for k in ("reference_sql", "candidate_sql"):
            if q.get(k):
                expect(facts.check_sql(q[k]) is None, f"{q['id']} {k} passes the agent's own guard")
                sets[q["id"], k] = members_of(conn, q[k], "nobody")
                expect(bool(sets[q["id"], k]), f"{q['id']} {k} returns members")
    a, b, c = "p-a", "p-b", "p-c"
    q1 = {"kind": "and", "reference_sql": "x"}
    t = {"named_ids": [a], "tool_calls": [{"name": "query_members"}], "reply": "2 members match"}
    good = [{"sql": "s", "members": [a, b], "truncated": False}]
    expect(score(q1, {}, t, good, {a, b}, None)["result"] == "pass", "exact set + named inside -> pass")
    expect(score(q1, {}, t, good, {a, b}, None)["total_stated"], "stated total found in the reply")
    bad = [{"sql": "s", "members": [a], "truncated": False}]
    r = score(q1, {}, t, bad, {a, b}, None)
    expect(r["result"] == "fail" and r["sql_recall"] == 0.5, "missing member -> fail, recall 0.5")
    r = score(q1, {}, {**t, "tool_calls": [{"name": "find_members"}]}, [], {a, b}, None)
    expect(r["result"] == "fail" and not r["used_sql"], "search only, no SQL -> fail")
    q4 = {"kind": "mix", "gold_members": []}
    expect(score(q4, {}, {"named_ids": [a], "opening": "Four members have an exit: "}, [], None,
                 {a})["result"] == "fail", "empty gold: a name before any no-match -> fail")
    r = score(q4, {"acceptable_near_miss": [c]}, {"named_ids": [c, a], "opening":
              "I couldn't find anyone whose exit was in Australia. Worth talking to: "}, [], None, {a})
    expect(r["result"] == "needs_grading" and r["says_none_first"] and r["named_near_miss"] == 1,
           "empty gold: no-match first, then offers -> graded by a person")
    expect(score(q4, {}, {"named_ids": [], "reply": "No member's profile shows that."}, [], None,
                 {a})["result"] == "fail", "empty gold: no match but nobody offered -> fail")
    q5 = {"kind": "mix-hasnt", "rubric": ["r"]}
    blank = [{"sql": "SELECT name FROM member_facts_v WHERE is_founder AND has_raised_funding IS NULL"}]
    expect(score(q5, {}, {"named_ids": [a]}, blank, None, None)["result"] == "fail",
           "rubric: blank funding treated as 'no' -> fail")
    expect(score(q5, {}, {"named_ids": [a]}, [{"sql": "SELECT name FROM member_facts_v WHERE "
                                                      "is_founder"}], None, None)["result"]
           == "needs_grading", "rubric: otherwise left for a person to grade")
    r = score(q1, {}, t, good, {a, b}, None, {"grounded": False, "reason": "invented employer"})
    expect(r["result"] == "fail" and "did not return" in r["detail"],
           "right members but an unsupported claim -> fail")
    r = score(q5, {}, {"named_ids": [a]}, [{"sql": "SELECT name FROM member_facts_v"}], None, None,
              {"grounded": True, "reason": "ok"})
    expect(r["result"] == "needs_grading" and r["grounded"], "grounded rubric answer still needs grading")
    expect(set(keys) <= {q["id"] for q in qs}, "private keys only for known questions")
    print(f"{'PASS' if not fails else 'FAIL'}: {fails} failure(s)")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    elif "--quote" in sys.argv:
        quote()
    elif sys.argv[1:] == ["--run"]:
        run()
    elif sys.argv[1:2] == ["--run"] and sys.argv[2:3] == ["--only"] and len(sys.argv) == 4:
        run(only=sys.argv[3])   # one question, e.g. after a fix aimed at it
    else:
        sys.exit("usage: sql_run.py --selfcheck | --quote | --run   (--run calls the paid agent: "
                 "run --quote first and approve the amount)")
