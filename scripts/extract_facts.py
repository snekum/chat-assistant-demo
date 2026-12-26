"""Pull fixed facts out of every member profile into member_facts (D-067). Spends API money.

Each profile is read once by a Claude model with a fixed JSON schema (structured outputs). Every
value must come with a word-for-word quote from the profile; a value whose quotes are not found
in the profile is dropped and counted, never stored. Absence cannot be quoted, so yes/no facts
are TRUE or NULL, never FALSE.

    python scripts/extract_facts.py --selfcheck                  # offline, fake model, no spend
    python scripts/extract_facts.py --quote [--model M]          # exact input tokens (free)
    python scripts/extract_facts.py --run --ceiling 3 [--model M] [--limit N] [--batch]
    python scripts/extract_facts.py --collect <batch_id>         # batch results -> file
    python scripts/extract_facts.py --run --pilot --model local  # the 20-profile pilot, Ollama
    python scripts/extract_facts.py --compare local claude-haiku-4-5   # field-by-field (D-068)
    python scripts/extract_facts.py --load --model M             # one model's rows -> table

Output: data/parsed/member_facts.jsonl (gitignored: real names and profile quotes).
Not Haiku 5.5: it grades the recommendation answer key, and these facts decide who is retrieved.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]
load_dotenv(ROOT / ".env")
import facts  # noqa: E402
import store  # noqa: E402

# v2 (D-069, 2026-12-25): the model copies the stated number, code picks the band; the pilot's
# reading errors (downloads as staff, inventory as revenue, blockchains as markets) ruled out in
# the prompt. v1 stays on disk with the pilot rows that used it.
PROMPT_FILE = ROOT / "prompts" / "facts" / "extract-v2.md"
VERSION = "facts-v2"
OUT = ROOT / "data" / "parsed" / "member_facts.jsonl"

# $/MTok (input, output), standard rate, from the claude-api reference cached 2026-11-03.
# Batch halves both. Haiku 5.5 is deliberately absent (it grades the answer key).
PRICES = {"claude-haiku-4-5": (1.0, 5.0), "claude-sonnet-5-5": (2.0, 10.0)}
DEFAULT_MODEL = "claude-haiku-4-5"
# TUNABLE(1,200 output tokens per profile: the Haiku pilot (20 profiles, 2026-12-23) used 351-700,
#   median 539; v2 adds two number fields (~+60). Also sets the batch worst case (every reply at
#   the cap) under the approved $2 ceiling. Symptom wrong: stop_reason max_tokens -> raise)
MAX_TOKENS = 1200
# TUNABLE(output tokens per profile for the QUOTE only: pilot median 539 + v2's two fields.
#   Symptom wrong: the run's measured cost differs from the quote by >30%)
EST_OUTPUT_TOKENS = 600
# TUNABLE(4 parallel requests in direct mode; low enough for tier rate limits. Symptom wrong:
#   429s in the log -> lower; a 268-profile run taking > 15 min -> raise or use --batch)
WORKERS = 4

# --- Local model (D-068): same prompt, same schema, through Ollama on this machine -----------
OLLAMA_URL = "http://localhost:11434"
LOCAL_MODEL = "qwen3:4b-instruct-2507-q4_K_M"   # 4-bit, ~2.5 GB: fits the 4 GB GTX 1650
# TUNABLE(12,288-token window: the longest profile is 29k chars ~ 8k tokens + ~1.5k prompt +
#   1.5k output. Ollama CUTS input that does not fit, silently -- record() flags any reply whose
#   prompt + output reached the window. Symptom wrong: context_full rows -> raise; the model
#   spilling out of video memory (very slow profiles) -> lower)
NUM_CTX = 12_288
# TUNABLE(15 min per local profile before giving up; the estimate is 1-2 min on the GPU, ~5 on CPU.
#   Symptom wrong: timeouts on long profiles -> raise)
LOCAL_TIMEOUT_S = 900
# The pilot (D-068): the same seeded 20 profiles through every model being compared.
PILOT_SEED = 20261223
# TUNABLE(20 profiles x 16 fields = 320 field pairs: enough to see per-field failure patterns,
#   small enough for me to read every disagreement. Symptom wrong: a field shows 0-1 filled
#   values in the sample -> widen the sample before judging that field)
PILOT_N = 20

# Field -> JSON schema of its value, null written INTO the type or enum. A first version wrapped
# every value in anyOf[..., null]: Anthropic refused it ("compiled grammar is too large",
# 2026-12-23, no charge). Nullable types/enums say the same thing with a far smaller grammar.
FIELDS_SCALAR = {
    "city": {"type": ["string", "null"]}, "region": {"type": ["string", "null"]},
    "country": {"type": ["string", "null"]},
    "world_region": {"enum": facts.WORLD_REGIONS + [None]},
    "current_title": {"type": ["string", "null"]}, "current_company": {"type": ["string", "null"]},
    "company_founded_year": {"type": ["integer", "null"]},
    # The number comes before its band: when it is given and quoted, band_of() overrides the band.
    "company_employees_count": {"type": ["integer", "null"]},
    "company_employees": {"enum": facts.EMPLOYEE_BANDS + [None]},
    "company_revenue_usd": {"type": ["integer", "null"]},
    "company_revenue": {"enum": facts.REVENUE_BANDS + [None]},
    "is_founder": {"enum": [True, None]}, "has_raised_funding": {"enum": [True, None]},
    "has_exited": {"enum": [True, None]},
    "highest_degree": {"enum": facts.DEGREES + [None]},
}
FIELDS_LIST = {
    "industries": {"type": "string", "enum": list(facts.INDUSTRIES)},
    "markets": {"type": "string"},
    "education": {"type": "string"},
}
# TUNABLE(at most 4 industries, matching the view doc; symptom wrong: members whose work truly
#   spans 5+ categories missing from category searches -> raise)
MAX_INDUSTRIES = 4

# Number field -> the band column it decides. The numbers are not table columns (the SQL view
# has bands only); they stay in `sources` with their quote. Revisit when a numeric threshold question ("over 300 staff") comes up.
NUMBER_TO_BAND = {"company_employees_count": "company_employees",
                  "company_revenue_usd": "company_revenue"}
# Band lower edges, in facts.*_BANDS order. "1001-10000" includes 10,000; "10000+" is above it.
_EMP_EDGES = [1, 11, 51, 201, 1001, 10001]
_REV_EDGES = [0, 1_000_000, 10_000_000, 50_000_000, 250_000_000, 1_000_000_000]
# The member_facts columns: every field except the numbers.
DB_COLUMNS = [n for n in list(FIELDS_SCALAR) + list(FIELDS_LIST) if n not in NUMBER_TO_BAND]


def band_of(field: str, n) -> str | None:
    """The band a stated number falls in; None for a missing or impossible number."""
    if not isinstance(n, (int, float)) or isinstance(n, bool) or n < 0:
        return None
    edges, bands = ((_EMP_EDGES, facts.EMPLOYEE_BANDS) if field == "company_employees"
                    else (_REV_EDGES, facts.REVENUE_BANDS))
    if n < edges[0]:
        return None
    return bands[max(i for i, e in enumerate(edges) if n >= e)]


def output_schema() -> dict:
    """Flat: one top-level value per field, plus one `evidence` list of {field, quote}. A nested
    {value, quotes} object per field was refused by Anthropic as too large a grammar (twice,
    2026-12-23, no charge); the flat form carries the same information."""
    props: dict = dict(FIELDS_SCALAR)
    props.update({name: {"type": "array", "items": item} for name, item in FIELDS_LIST.items()})
    props["evidence"] = {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["field", "quote"],
        "properties": {"field": {"enum": list(FIELDS_SCALAR) + list(FIELDS_LIST)},
                       "quote": {"type": "string"}}}}
    return {"type": "object", "additionalProperties": False, "required": list(props),
            "properties": props}


def field_guide() -> str:
    """Every field and its allowed values, in words. Claude also gets the schema natively; the
    local model only sees what the prompt says, so both get this text (D-068: same input to both)."""
    lines = []
    for name, val in FIELDS_SCALAR.items():
        if "enum" in val:
            allowed = ", ".join("true" if v is True else str(v) for v in val["enum"] if v is not None)
        else:
            allowed = val["type"][0]
        lines.append(f"- {name}: {{value, quotes}}; value = {allowed} or null")
    for name, item in FIELDS_LIST.items():
        allowed = "categories above" if "enum" in item else "plain names"
        lines.append(f"- {name}: {{values, quotes}}; values = list of {allowed}")
    return "\n".join(lines)


def system_prompt() -> str:
    cats = "\n".join(f"- {k}: {v}" for k, v in facts.INDUSTRIES.items())
    return PROMPT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n").strip().format(
        industries=cats, fields=field_guide())


def params(model: str, name: str, profile: str) -> dict:
    p = {"model": model, "max_tokens": MAX_TOKENS, "system": system_prompt(),
         "messages": [{"role": "user", "content": f"Profile of {name}:\n\n{profile}"}],
         "output_config": {"format": {"type": "json_schema", "schema": output_schema()}}}
    if model.startswith("claude-sonnet-5"):
        p["output_config"]["effort"] = "low"   # extraction, not reasoning; thinking stays on
    return p


# --- Quote verification ----------------------------------------------------------------------
_CITE = re.compile(r"\[\s*cite[^\]]*\]", re.I)


def normalise(text: str) -> str:
    text = _CITE.sub(" ", text or "")
    # Markdown markers go WITHOUT leaving a space ("**Dyson**," must read "dyson,"), and spacing
    # around punctuation is made uniform on both sides of the comparison.
    text = re.sub(r"[*_`#>]", "", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace(
        "”", '"').replace("–", "-").replace("—", "-")
    text = text.replace("&", " and ").replace('"', "'")
    text = re.sub(r"\s+([,.;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# A quote stitched from separate bullet lines ("BA: X; JD: Y") is real text with a new join. Each
# piece must still be word for word in the profile, so an invented piece still fails.
_PIECES = re.compile(r"\s*(?:;|\||•|\. |/|:)\s*")
# TUNABLE(pieces of >= 15 normalised characters count; together they must cover >= 70% of the
#   quote. From the Haiku pilot, 2026-12-23: 23 drops, most stitched real lines. Symptom wrong:
#   a quote with an invented clause accepted (look at sources for text not in the profile) ->
#   raise both; real stitched quotes still dropped -> lower the piece length)
MIN_PIECE_CHARS = 15
PIECE_COVER = 0.7


def quote_found(quote: str, doc: str) -> bool:
    """doc is already normalised. Whole quote verbatim, or every long piece verbatim."""
    q = normalise(quote)
    if len(q) < 3:
        return False
    if q in doc:
        return True
    pieces = [p for p in _PIECES.split(q) if len(p) >= MIN_PIECE_CHARS]
    return (bool(pieces) and sum(map(len, pieces)) >= PIECE_COVER * len(q)
            and all(p in doc for p in pieces))


def verify(raw: dict, profile: str) -> tuple[dict, dict, list[str]]:
    """Model output -> (column values, field->kept quotes, dropped field names). A field stays
    only when at least one of its quotes is in the profile; unfound quotes are removed."""
    doc = normalise(profile)
    if "evidence" in raw:   # the flat output format -> the per-field shape checked below
        quotes: dict[str, list[str]] = {}
        for e in raw.get("evidence") or []:
            if isinstance(e, dict):
                quotes.setdefault(e.get("field"), []).append(str(e.get("quote") or ""))
        raw = {**{n: {"value": raw.get(n), "quotes": quotes.get(n, [])} for n in FIELDS_SCALAR},
               **{n: {"values": raw.get(n) or [], "quotes": quotes.get(n, [])}
                  for n in FIELDS_LIST}}
    values, sources, dropped = {}, {}, []
    for name in list(FIELDS_SCALAR) + list(FIELDS_LIST):
        f = raw.get(name) or {}
        is_list = name in FIELDS_LIST
        val = (f.get("values") or []) if is_list else f.get("value")
        if is_list:
            val = list(dict.fromkeys(v.strip() for v in val if isinstance(v, str) and v.strip()))
            if name == "industries":
                val = [v for v in val if v in facts.INDUSTRIES][:MAX_INDUSTRIES]
        empty = (not val) if is_list else (val is None or val == "")
        if empty:
            values[name] = [] if is_list else None
            continue
        kept = [q for q in f.get("quotes") or [] if quote_found(q, doc)]
        if not kept:
            values[name] = [] if is_list else None
            dropped.append(name)
            continue
        values[name] = val
        sources[name] = kept
    # A quoted number decides its band (the pilot's band errors: 428 staff -> "51-200", $1.8M ->
    # "under_1m"). The band then carries the number's quote. A band the model gave with no
    # quoted number is kept as it is (its own quote was checked above).
    for num, band in NUMBER_TO_BAND.items():
        b = band_of(band, values.get(num))
        if b is not None:
            values[band] = b
            sources[band] = sources[num]
            if band in dropped:
                dropped.remove(band)
    return values, sources, dropped


# --- Running ---------------------------------------------------------------------------------
def load_profiles(limit: int | None = None) -> list[dict]:
    conn = store.connect()
    rows = conn.execute(
        "SELECT p.person_id, p.canonical_name, c.text FROM persons p JOIN chunks c "
        "ON c.person_id = p.person_id AND c.chunk_scheme = 'whole_doc' ORDER BY p.person_id"
    ).fetchall()
    out = [{"person_id": pid, "name": name, "text": text} for pid, name, text in rows]
    return out[:limit] if limit else out


def pilot_ids(n: int = PILOT_N) -> list[str]:
    import random
    ids = sorted(p["person_id"] for p in load_profiles())
    return sorted(random.Random(PILOT_SEED).sample(ids, n))


def cost(model: str, usage, batch: bool) -> float:
    if model not in PRICES:      # local model: no API bill (electricity and time not counted)
        return 0.0
    pin, pout = PRICES[model]
    c = (usage["input_tokens"] * pin + usage["output_tokens"] * pout) / 1e6
    return c * (0.5 if batch else 1.0)


def record(person: dict, model: str, raw: dict | None, usage: dict, stop: str,
           batch: bool, seconds: float | None = None) -> dict:
    values, sources, dropped = verify(raw or {}, person["text"]) if raw else ({}, {}, [])
    return {"person_id": person["person_id"], "name": person["name"], "model": model,
            "version": VERSION, "stop_reason": stop, "ok": raw is not None,
            "values": values, "sources": sources, "dropped": dropped, "raw": raw,
            "usage": usage, "cost_usd": round(cost(model, usage, batch), 6),
            "seconds": round(seconds, 2) if seconds is not None else None,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def call_local(person: dict, model: str = LOCAL_MODEL) -> dict:
    """One profile through Ollama: same system prompt, user text and schema as Claude gets.
    temperature 0 for repeatability; the schema is enforced while decoding (format=)."""
    import httpx
    t0 = time.perf_counter()
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=LOCAL_TIMEOUT_S, json={
            "model": model, "stream": False, "format": output_schema(),
            "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_TOKENS},
            "messages": [{"role": "system", "content": system_prompt()},
                         {"role": "user", "content": f"Profile of {person['name']}:\n\n"
                                                     f"{person['text']}"}]})
        r.raise_for_status()
        d = r.json()
    except Exception as e:  # noqa: BLE001 -- a local failure is a recorded row, not a crash
        return record(person, model, None, {"input_tokens": 0, "output_tokens": 0},
                      f"error: {type(e).__name__}", batch=False, seconds=time.perf_counter() - t0)
    usage = {"input_tokens": d.get("prompt_eval_count", 0), "output_tokens": d.get("eval_count", 0)}
    if usage["input_tokens"] + usage["output_tokens"] >= NUM_CTX - 16:
        stop = "context_full"         # input may have been cut: never trust this row
        raw = None
    elif d.get("done_reason") == "length":
        stop, raw = "max_tokens", None
    else:
        try:
            raw, stop = json.loads(d["message"]["content"]), "end_turn"
        except json.JSONDecodeError:
            raw, stop = None, "bad_json"
    return record(person, model, raw, usage, stop, batch=False,
                  seconds=time.perf_counter() - t0)


def parse_message(msg) -> tuple[dict | None, dict, str]:
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason != "end_turn":
        return None, usage, msg.stop_reason
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        return json.loads(text), usage, msg.stop_reason
    except json.JSONDecodeError:
        return None, usage, "bad_json"


def quote(model: str, limit: int | None) -> None:
    import anthropic
    client, people = anthropic.Anthropic(), load_profiles(limit)
    total = 0
    for p in people:
        q = params(model, p["name"], p["text"])
        q.pop("max_tokens")
        total += client.messages.count_tokens(**q).input_tokens
    out = EST_OUTPUT_TOKENS * len(people)
    for m in PRICES:
        if m != model:
            continue
        direct = cost(m, {"input_tokens": total, "output_tokens": out}, False)
        print(f"{m}: {len(people)} profiles, {total:,} input tokens (counted), ~{out:,} output "
              f"(estimated at {EST_OUTPUT_TOKENS}/profile)\n  direct ${direct:.2f}, "
              f"batch ${direct / 2:.2f}")


def run(model: str, limit: int | None, ceiling: float, workers: int = WORKERS,
        ids: list[str] | None = None) -> None:
    local = model not in PRICES
    people = load_profiles(limit)
    if ids is not None:
        people = [p for p in people if p["person_id"] in set(ids)]
    # Same model AND prompt version: a v1 pilot row must not stop the v2 run from redoing it.
    done = {r["person_id"] for r in read_out()
            if r["ok"] and r["model"] == model and r.get("version") == VERSION}
    todo = [p for p in people if p["person_id"] not in done]
    print(f"{len(todo)} to extract with {model} ({len(done)} already in {OUT.name})"
          + ("" if local else f", ceiling ${ceiling:.2f}"))
    spent, stop = 0.0, False
    if local:
        workers = 1                   # one GPU: parallel requests only queue
        one = call_local
    else:
        import anthropic
        client = anthropic.Anthropic()

        def one(p):
            t0 = time.perf_counter()
            msg = client.messages.create(**params(model, p["name"], p["text"]))
            raw, usage, why = parse_message(msg)
            return record(p, model, raw, usage, why, batch=False,
                          seconds=time.perf_counter() - t0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, OUT.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), workers):
            if stop:
                break
            for rec in pool.map(one, todo[start:start + workers]):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                spent += rec["cost_usd"]
                print(f"  {rec['stop_reason']}, {rec['seconds']} s, dropped {rec['dropped']}, "
                      f"${spent:.3f}")
            f.flush()
            if not local and spent >= ceiling:   # local runs cost nothing: no ceiling
                print(f"CEILING reached (${spent:.3f} >= ${ceiling:.2f}); stopping.")
                stop = True
    summarise(model)


def submit_batch(model: str, limit: int | None, ceiling: float) -> None:
    import anthropic
    people = load_profiles(limit)
    reqs = [{"custom_id": p["person_id"], "params": params(model, p["name"], p["text"])}
            for p in people]
    # A batch cannot be stopped part-way on spend, so the ceiling is checked against a worst case
    # BEFORE submitting: counted input + every request at max_tokens.
    client = anthropic.Anthropic()
    tin = 0
    for r in reqs:
        q = dict(r["params"])
        q.pop("max_tokens")
        tin += client.messages.count_tokens(**q).input_tokens
    worst = cost(model, {"input_tokens": tin, "output_tokens": MAX_TOKENS * len(reqs)}, True)
    if worst > ceiling:
        sys.exit(f"worst case ${worst:.2f} exceeds ceiling ${ceiling:.2f}; not submitted")
    batch = client.messages.batches.create(requests=reqs)
    plan = ROOT / "analysis" / f"facts_batch_{batch.id}.json"
    plan.parent.mkdir(exist_ok=True)
    plan.write_text(json.dumps({"batch_id": batch.id, "model": model, "version": VERSION,
                                "n": len(reqs), "worst_case_usd": worst}), encoding="utf-8")
    print(f"submitted {batch.id}: {len(reqs)} profiles, worst case ${worst:.2f} -> collect with "
          f"--collect {batch.id}")


def collect(batch_id: str) -> None:
    import anthropic
    client = anthropic.Anthropic()
    plan = json.loads((ROOT / "analysis" / f"facts_batch_{batch_id}.json").read_text("utf-8"))
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(30)
    people = {p["person_id"]: p for p in load_profiles()}
    with OUT.open("a", encoding="utf-8") as f:
        for r in client.messages.batches.results(batch_id):
            p = people[r.custom_id]
            if r.result.type == "succeeded":
                raw, usage, why = parse_message(r.result.message)
            else:
                raw, usage, why = None, {"input_tokens": 0, "output_tokens": 0}, r.result.type
            f.write(json.dumps(record(p, plan["model"], raw, usage, why, batch=True),
                               ensure_ascii=False) + "\n")
    summarise(plan["model"])


def read_out() -> list[dict]:
    if not OUT.exists():
        return []
    return [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]


_PROFILES: dict[str, str] = {}


def latest(model: str | None = None, reverify: bool = True) -> dict[str, dict]:
    """Newest successful record per person (a re-run appends; the last one wins). reverify:
    values are re-derived from the stored raw output with TODAY's quote check, so every model in
    a comparison is judged by the same rule, whenever it ran."""
    best: dict[str, dict] = {}
    for r in read_out():
        if r["ok"] and (model is None or r["model"] == model):
            best[r["person_id"]] = r
    if reverify and best:
        if not _PROFILES:
            _PROFILES.update({p["person_id"]: p["text"] for p in load_profiles()})
        for r in best.values():
            r["values"], r["sources"], r["dropped"] = verify(r["raw"], _PROFILES[r["person_id"]])
    return best


def summarise(model: str | None = None) -> None:
    rows = read_out()
    recs = latest(model)
    failed = [r["person_id"] for r in rows if not r["ok"] and r["person_id"] not in recs]
    spent = sum(r["cost_usd"] for r in rows if model is None or r["model"] == model)
    fields = list(FIELDS_SCALAR) + list(FIELDS_LIST)
    print(f"\n{len(recs)} profiles extracted, {len(failed)} failed {failed[:10]}, spent ${spent:.3f}")
    print(f"{'field':22s} filled  dropped(quote not found)")
    for name in fields:
        filled = sum(1 for r in recs.values() if r["values"].get(name) not in (None, []))
        dropped = sum(1 for r in recs.values() if name in r["dropped"])
        print(f"{name:22s} {filled:5d}  {dropped:5d}")


def compare(model_a: str, model_b: str) -> None:
    """Field-by-field agreement on the profiles both models did (D-068 pilot). Prints counts;
    writes every disagreement, with both values and quotes, to analysis/ for reading against the
    profile. Agreement is not correctness: two models can agree on a wrong value."""
    a, b = latest(model_a), latest(model_b)
    both = sorted(set(a) & set(b))
    if not both:
        sys.exit(f"no profiles done by both {model_a} and {model_b}")
    rows, out = [], []
    print(f"{len(both)} profiles done by both. A = {model_a}, B = {model_b}")
    print(f"{'field':22s} agree  A-only  B-only  differ  A-dropped  B-dropped")
    for name in list(FIELDS_SCALAR) + list(FIELDS_LIST):
        c = {"agree": 0, "a_only": 0, "b_only": 0, "differ": 0}
        for pid in both:
            va, vb = a[pid]["values"].get(name), b[pid]["values"].get(name)
            ea, eb = va in (None, []), vb in (None, [])
            norm = (lambda v: sorted(x.lower() for x in v) if isinstance(v, list)
                    else str(v).strip().lower())
            if ea and eb:
                c["agree"] += 1
                continue
            kind = ("a_only" if eb else "b_only" if ea else
                    "agree" if norm(va) == norm(vb) else "differ")
            c[kind] += 1
            if kind != "agree":
                out.append({"person_id": pid, "field": name, "kind": kind,
                            "a": va, "a_quotes": a[pid]["sources"].get(name),
                            "b": vb, "b_quotes": b[pid]["sources"].get(name)})
        da = sum(name in a[p]["dropped"] for p in both)
        db = sum(name in b[p]["dropped"] for p in both)
        print(f"{name:22s} {c['agree']:5d}  {c['a_only']:6d}  {c['b_only']:6d}  {c['differ']:6d}"
              f"  {da:9d}  {db:9d}")
        rows.append({"field": name, **c, "a_dropped": da, "b_dropped": db})
    secs = {m: [r["seconds"] for r in d.values() if r.get("seconds")] for m, d in
            ((model_a, a), (model_b, b))}
    for m, s in secs.items():
        if s:
            s = sorted(s)
            print(f"{m}: {s[len(s) // 2]:.1f} s median per profile, {s[-1]:.1f} s max, "
                  f"${sum(d['cost_usd'] for d in (a if m == model_a else b).values()):.3f}")
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    path = ROOT / "analysis" / f"facts_compare_{stamp}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n",
                    encoding="utf-8")
    print(f"{len(out)} disagreements -> {path.relative_to(ROOT)}")


def load(model: str, conn=None) -> int:
    """Newest record per person FROM ONE MODEL -> member_facts (upsert). Named model only: the
    pilot leaves two models' rows in the file, and mixing them would make the table's source
    unknowable per row. Returns rows written."""
    own = conn is None
    conn = conn or store.connect()
    facts.setup(conn) if own else None
    recs = latest(model)
    cols = DB_COLUMNS
    sql = (f"INSERT INTO member_facts (person_id, name, {', '.join(cols)}, sources, extractor) "
           f"VALUES (%s, %s, {', '.join(['%s'] * len(cols))}, %s, %s) "
           f"ON CONFLICT (person_id) DO UPDATE SET name = EXCLUDED.name, "
           + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols)
           + ", sources = EXCLUDED.sources, extractor = EXCLUDED.extractor, extracted_at = now()")
    from psycopg.types.json import Jsonb
    with conn.cursor() as cur:
        for r in recs.values():
            cur.execute(sql, [r["person_id"], r["name"], *[r["values"].get(c) for c in cols],
                              Jsonb(r["sources"]), f"{r['version']}/{r['model']}"])
    filled = fill_place_from_city(conn)
    filled += fill_country_from_region(conn)
    areas, unmapped = fill_market_areas(conn)
    print(f"loaded {len(recs)} rows into member_facts; state/country filled from city: {filled}; "
          f"market_areas set: {areas}")
    if unmapped:
        print(f"WARNING market names with no row in src/places.py (count toward no wider area "
              f"until added): {unmapped}")
    return len(recs)


# A city whose quote passed while the state's quote failed leaves "San Jose, <no state>": a
# filter on state = 'California' then misses a Californian (found writing the SQL eval,
# 2026-12-25: 10 such rows). Filled from the table itself, never from a hand list: only when
# every other row with that city agrees on ONE state and ONE country. The source says so.
FILL_SQL = """
UPDATE member_facts m
SET region = coalesce(m.region, s.region), country = coalesce(m.country, s.country),
    sources = m.sources || jsonb_build_object('region_filled_from_city', m.city)
FROM (SELECT city, min(region) AS region, min(country) AS country FROM member_facts
      WHERE region IS NOT NULL AND country IS NOT NULL GROUP BY city
      HAVING count(DISTINCT region) = 1 AND count(DISTINCT country) = 1) s
WHERE m.city = s.city AND m.region IS NULL AND (m.country IS NULL OR m.country = s.country)
"""


def fill_country_from_region(conn) -> int:
    """Blank country, known state -> the country src/places.py puts that state in (a Fremont,
    California member with no country fell out of a country = 'United States' filter, SQL eval
    sql-3, 2026-12-26). Only when the state's direct parent is a country, never a continent."""
    import places
    countries = {"united states": "United States", "australia": "Australia", "canada": "Canada"}
    n = 0
    rows = conn.execute("SELECT person_id, region FROM member_facts "
                        "WHERE country IS NULL AND region IS NOT NULL").fetchall()
    with conn.cursor() as cur:
        for pid, region in rows:
            up = [countries[q] for q in places.PARENTS.get(places.norm(region), ()) if q in countries]
            if len(up) == 1:
                cur.execute("UPDATE member_facts SET country = %s, sources = sources || "
                            "jsonb_build_object('country_filled_from_region', region) "
                            "WHERE person_id = %s", (up[0], pid))
                n += 1
    return n


def fill_market_areas(conn) -> tuple[int, list[str]]:
    """market_areas from markets via src/places.py, for every row. -> (rows, unmapped names)."""
    import places
    rows = conn.execute("SELECT person_id, markets FROM member_facts").fetchall()
    missing = set()
    with conn.cursor() as cur:
        for pid, markets in rows:
            areas, miss = places.areas_of(markets)
            missing.update(miss)
            cur.execute("UPDATE member_facts SET market_areas = %s WHERE person_id = %s", (areas, pid))
    return len(rows), sorted(missing)


def fill_place_from_city(conn) -> int:
    with conn.cursor() as cur:
        cur.execute(FILL_SQL)
        return cur.rowcount


# --- Self-check (offline: fake model output, no API) -----------------------------------------
def selfcheck() -> int:
    fails = 0

    def expect(cond, label):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + label)
        fails += 0 if cond else 1

    # Invented profile text (never copy a real profile into a public file).
    profile = ("### 2. Background\n*   **Geographic Footprint:** Currently based in **Texas** "
               "(Houston area) [cite: 9, 10].\n*   **Primary Industry:** Payments Software "
               "(Fintech), Advisory [cite: 2].\nShe founded the firm in 2011 and later sold an "
               "earlier venture.")
    raw = {name: {"value": None, "quotes": []} for name in FIELDS_SCALAR}
    raw.update({name: {"values": [], "quotes": []} for name in FIELDS_LIST})
    raw["region"] = {"value": "Texas", "quotes": ["Currently based in Texas (Houston area)"]}
    raw["country"] = {"value": "United States", "quotes": ["based in the USA since 1990"]}
    raw["industries"] = {"values": ["fintech_banking", "professional_services", "fintech_banking",
                                    "made_up", "software", "investing", "ai_data"],
                         "quotes": ["Primary Industry: Payments Software (Fintech)"]}
    raw["is_founder"] = {"value": True, "quotes": ["She founded the firm in 2011"]}
    raw["has_exited"] = {"value": True, "quotes": []}
    values, sources, dropped = verify(raw, profile)
    expect(values["region"] == "Texas", "value kept when its quote is in the profile "
           "(bold markers and [cite] ignored)")
    expect(values["country"] is None and "country" in dropped,
           "value dropped when its quote is not in the profile (invented quote)")
    expect(values["industries"] == ["fintech_banking", "professional_services", "software",
                                    "investing"],
           f"industries: duplicates and unknown categories removed, capped at 4 "
           f"({values['industries']})")
    expect(values["is_founder"] is True and sources["is_founder"], "yes/no true kept with quote")
    expect(values["has_exited"] is None and "has_exited" in dropped,
           "yes/no true without a quote dropped")
    expect(values["city"] is None and "city" not in dropped, "null stays null, not counted")

    schema = output_schema()
    expect(set(schema["required"]) == set(FIELDS_SCALAR) | set(FIELDS_LIST) | {"evidence"},
           "schema requires every field and the evidence list")
    expect(schema["additionalProperties"] is False and
           schema["properties"]["evidence"]["items"]["additionalProperties"] is False,
           "every object in the schema is closed (structured outputs needs it)")
    flat = {n: None for n in FIELDS_SCALAR} | {n: [] for n in FIELDS_LIST}
    flat.update(region="Texas", industries=["fintech_banking"], evidence=[
        {"field": "region", "quote": "Currently based in Texas (Houston area)"},
        {"field": "industries", "quote": "a quote that is not in the profile"}])
    fv, fs, fd = verify(flat, profile)
    expect(fv["region"] == "Texas" and fv["industries"] == [] and fd == ["industries"],
           "flat output: evidence quotes matched to their fields, unfound ones dropped")
    # Number -> band (v2). Edges, then the pilot's two band errors replayed on invented text.
    expect([band_of("company_employees", n) for n in (0, 1, 10, 11, 428, 10000, 10001)]
           == [None, "1-10", "1-10", "11-50", "201-1000", "1001-10000", "10000+"],
           "employee band edges (428 -> 201-1000; 10,000 -> 1001-10000)")
    expect([band_of("company_revenue", n) for n in (0, 999_999, 1_800_000, 10_000_000,
                                                     2_000_000_000, -5, True, "4m")]
           == ["under_1m", "under_1m", "1m_10m", "10m_50m", "over_1b", None, None, None],
           "revenue band edges ($1.8M -> 1m_10m); negative, bool and text give no band")
    sized = ("The firm employs about 428 people. Annual revenue reached $1.8M last year. "
             "The app has 2 million downloads.")
    nb = {n: None for n in FIELDS_SCALAR} | {n: [] for n in FIELDS_LIST}
    nb.update(company_employees_count=428, company_employees="51-200",
              company_revenue_usd=1_800_000, company_revenue="under_1m", evidence=[
                  {"field": "company_employees_count", "quote": "employs about 428 people"},
                  {"field": "company_employees", "quote": "employs about 428 people"},
                  {"field": "company_revenue_usd", "quote": "Annual revenue reached $1.8M"}])
    bv, bs, bd = verify(nb, sized)
    expect(bv["company_employees"] == "201-1000" and bv["company_revenue"] == "1m_10m"
           and bs["company_revenue"] == ["Annual revenue reached $1.8M"] and not bd,
           f"a quoted number overrides the model's band and lends it its quote ({bv['company_employees']}, {bv['company_revenue']})")
    nb.update(company_employees_count=2_000_000, evidence=[
        {"field": "company_employees_count", "quote": "a number not in the text"},
        {"field": "company_employees", "quote": "employs about 428 people"}])
    bv, _, bd = verify(nb, sized)
    expect(bv["company_employees"] == "51-200" and "company_employees_count" in bd,
           "an unquoted number decides nothing; the model's quoted band stays")
    expect("company_employees_count" not in DB_COLUMNS and "company_employees" in DB_COLUMNS,
           "numbers are not table columns; bands are")
    expect(VERSION == "facts-v2" and "Real places only" in system_prompt()
           and "not employees" in system_prompt(), "v2 prompt in use")
    p = params("claude-sonnet-5-5", "X", "text")
    expect(p["output_config"]["effort"] == "low", "Sonnet 5.5 runs at low effort")
    expect("effort" not in params("claude-haiku-4-5", "X", "t")["output_config"],
           "Haiku 4.5 gets no effort setting (it rejects one)")
    expect("{industries}" not in system_prompt() and "fintech_banking" in system_prompt(),
           "prompt carries the category list")
    expect("claude-haiku-5-5" not in PRICES, "Haiku 5.5 (the answer-key grader) is not offered")

    class Msg:  # what a structured-output response looks like to parse_message
        def __init__(self, text, stop="end_turn"):
            self.stop_reason = stop
            self.content = [type("B", (), {"type": "text", "text": text})()]
            self.usage = type("U", (), {"input_tokens": 5000, "output_tokens": 800})()
    r, u, why = parse_message(Msg(json.dumps(raw)))
    expect(r is not None and why == "end_turn", "structured output parsed")
    r, u, why = parse_message(Msg("{", stop="max_tokens"))
    expect(r is None and why == "max_tokens", "cut-off output recorded as a failure, not stored")
    rec = record({"person_id": "p", "name": "n", "text": profile}, "claude-haiku-4-5", raw,
                 {"input_tokens": 5000, "output_tokens": 800}, "end_turn", batch=True)
    expect(abs(rec["cost_usd"] - (5000 * 1 + 800 * 5) / 1e6 / 2) < 1e-9, "batch cost is half")

    # Load path: write into a transaction that is rolled back.
    import psycopg
    try:
        conn = psycopg.connect(store.DSN)
    except psycopg.Error:
        print("SKIP load check (database unavailable)")
        return fails
    try:
        pid = conn.execute("SELECT person_id FROM persons LIMIT 1").fetchone()[0]
        global latest
        real_latest = latest
        latest = lambda model=None: {pid: {**rec, "person_id": pid}}  # noqa: E731
        try:
            load("claude-haiku-4-5", conn)
        finally:
            latest = real_latest
        row = conn.execute("SELECT region, industries, is_founder, has_exited, sources->'region' "
                           "FROM member_facts WHERE person_id = %s", (pid,)).fetchone()
        expect(row[0] == "Texas" and row[1][:1] == ["fintech_banking"] and row[2] is True
               and row[3] is None and row[4], f"load writes typed columns + sources ({row[:4]})")
        # Fill-from-city on two invented rows inside the same rolled-back transaction.
        a, b = [r[0] for r in conn.execute(
            "SELECT person_id FROM persons WHERE person_id <> %s LIMIT 2", (pid,))]
        conn.execute("INSERT INTO member_facts (person_id, name, city, region, country, extractor) "
                     "VALUES (%s, 'x', 'Zzcheckville', 'Zzstate', 'Zzland', 'selfcheck'), "
                     "(%s, 'y', 'Zzcheckville', NULL, NULL, 'selfcheck') ON CONFLICT (person_id) "
                     "DO UPDATE SET city = EXCLUDED.city, region = EXCLUDED.region, "
                     "country = EXCLUDED.country", (a, b))
        fill_place_from_city(conn)
        got = conn.execute("SELECT region, country, sources->>'region_filled_from_city' FROM "
                           "member_facts WHERE person_id = %s", (b,)).fetchone()
        expect(got == ("Zzstate", "Zzland", "Zzcheckville"),
               f"blank state and country filled from an agreeing city, source marked ({got})")
    finally:
        conn.rollback()
        conn.close()
    print(f"{'PASS' if not fails else 'FAIL'}: {fails} failure(s)")
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--quote", action="store_true")
    ap.add_argument("--run", action="store_true", help="SPENDS MONEY")
    ap.add_argument("--batch", action="store_true", help="with --run: Batch API, half price")
    ap.add_argument("--collect")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(PRICES) + ["local"],
                    help=f"'local' = {LOCAL_MODEL} through Ollama (free)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pilot", action="store_true", help=f"only the seeded {PILOT_N} profiles")
    ap.add_argument("--compare", nargs=2, metavar=("MODEL_A", "MODEL_B"))
    ap.add_argument("--ceiling", type=float, help="required with --run: max USD")
    a = ap.parse_args()
    a.model = LOCAL_MODEL if a.model == "local" else a.model
    if a.compare:
        a.compare = [LOCAL_MODEL if m == "local" else m for m in a.compare]
    if a.selfcheck:
        sys.exit(1 if selfcheck() else 0)
    elif a.quote:
        quote(a.model, a.limit)
    elif a.compare:
        compare(*a.compare)
    elif a.run:
        local = a.model not in PRICES
        if a.ceiling is None and not local:
            sys.exit("--run needs --ceiling <USD> (the approved amount)")
        ids = pilot_ids() if a.pilot else None
        if a.batch and not local:
            submit_batch(a.model, a.limit, a.ceiling)
        else:
            run(a.model, a.limit, a.ceiling or 0.0, ids=ids)
    elif a.collect:
        collect(a.collect)
    elif a.load:
        load(a.model)
    elif a.summary:
        summarise(a.model)   # always one model: two models' rows share the file
    else:
        ap.print_help()
