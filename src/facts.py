"""Member facts in SQL (D-067): fixed fields pulled out of each profile once, queried read-only.

Why this exists: meaning-based search ranks text; it cannot honour a hard condition ("based in
Texas AND has exited") or answer "how many". Published practice keeps hard facts in columns and
lets search rank what passes (self-query retrievers, SUQL, TAG).

Three layers, outermost first:
  1. A Postgres role (member_reader) that may SELECT from ONE view and nothing else. The same
     database holds every member's chat history (checkpoint tables) and the intro outbox, so
     the database itself -- not a prompt -- keeps the model's SQL away from them.
  2. check_sql(): one SELECT statement, only the view, no data-changing parts, no unknown
     functions (set_config could unhide the asker; pg_* functions reach the server).
  3. run_query(): read-only transaction, statement timeout, row cap, asker hidden by the view.

The facts themselves come from scripts/extract_facts.py (an LLM reads each profile, every value
carries a verbatim quote, unquotable values are dropped). Values are only as good as that
extraction: its accuracy is measured separately from SQL correctness (D-067 evals owed).
"""
from __future__ import annotations

import datetime as _dt
import decimal
import logging
import os
import sys
import threading

import psycopg
from psycopg import sql as pgsql
import sqlglot
from sqlglot import exp

sys.path.insert(0, "src")
import store  # noqa: E402

# sqlglot warns on stderr when it falls back to a raw Command (e.g. SET ROLE); check_sql already
# refuses those, so the warning is noise in the chat terminal.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

VIEW = "member_facts_v"
READER = "member_reader"
# TUNABLE(local dev creds, same policy as store.DSN; revisit when this leaves localhost)
READER_PASSWORD = os.environ.get("PG_READER_PASSWORD", "member_reader")


def reader_dsn() -> str:
    """store.DSN with the reader's credentials swapped in (same host, port and database)."""
    if os.environ.get("PG_READER_DSN"):
        return os.environ["PG_READER_DSN"]
    info = psycopg.conninfo.conninfo_to_dict(store.DSN)
    info.update(user=READER, password=READER_PASSWORD)
    return psycopg.conninfo.make_conninfo(**info)


# --- Fixed vocabularies ----------------------------------------------------------------------
# Industry categories: a fixed list, because free text drifts ("SaaS", "B2B software", "enterprise
# SaaS" are one thing) and an exact-match filter on drifted values silently misses people
# (RAGWire, AWS AgentCore). Built from a tally of the profiles' "Primary Industry" lines
# (2026-12-23): tech-heavy -- software 16+15+8+7, AI 14, biotech 14+4, fintech 11+4, finance 11...
INDUSTRIES = {
    "software": "software, SaaS, enterprise / B2B software, IT services",
    "ai_data": "artificial intelligence, machine learning, data and analytics",
    "fintech_banking": "fintech, banking, banking technology, payments, insurtech",
    "investing": "venture capital, private equity, private credit, wealth / asset management",
    "biotech_pharma": "biotechnology, pharma, life sciences, synthetic biology, CROs, diagnostics",
    "medtech_health": "medical devices, digital health, healthcare services, aged care",
    "manufacturing": "manufacturing, industrial automation, robotics, additive, supply chain ops",
    "hardware_semis": "semiconductors, electronics, IoT, high-tech hardware, MEMS",
    "telecom": "telecommunications, networking, wireless, data centres",
    "energy_climate": "energy, renewables, cleantech, climate tech, energy storage, efficiency",
    "real_estate_construction": "real estate, proptech, construction, architecture, AEC",
    "consumer_retail": "consumer goods, CPG, retail, e-commerce, grocery, food & beverage brands",
    "agriculture_food": "agriculture, agtech, food production",
    "marketing_media": "marketing, martech, advertising, media, events, communications",
    "professional_services": "management consulting, advisory, legal, accounting, staffing",
    "education": "education, edtech, higher education, leadership development and training",
    "government_defense": "government, govtech, public sector, aerospace and defence",
    "cybersecurity": "cybersecurity, physical security",
    "transport_mobility": "automotive, transportation, logistics, mobility",
    "hospitality_travel": "hospitality, travel, restaurants",
    "nonprofit_impact": "non-profit, philanthropy, social impact",
}
WORLD_REGIONS = ["north_america", "latin_america", "europe", "middle_east_africa", "asia_pacific"]
EMPLOYEE_BANDS = ["1-10", "11-50", "51-200", "201-1000", "1001-10000", "10000+"]
REVENUE_BANDS = ["under_1m", "1m_10m", "10m_50m", "50m_250m", "250m_1b", "over_1b"]
DEGREES = ["bachelor", "master", "mba", "phd", "jd", "md", "other"]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS member_facts (
    person_id            text PRIMARY KEY REFERENCES persons(person_id),
    name                 text NOT NULL,
    city                 text,
    region               text,      -- state / province
    country              text,
    world_region         text,
    industries           text[] NOT NULL DEFAULT '{{}}',
    markets              text[] NOT NULL DEFAULT '{{}}',  -- countries / regions worked or sold in
    current_title        text,
    current_company      text,
    company_founded_year int,
    company_employees    text,
    company_revenue      text,
    is_founder           boolean,   -- true or NULL: absence cannot be quoted
    has_raised_funding   boolean,   -- true or NULL
    has_exited           boolean,   -- true or NULL
    education            text[] NOT NULL DEFAULT '{{}}',
    highest_degree       text,
    sources              jsonb NOT NULL DEFAULT '{{}}',   -- field -> verbatim profile quote
    extractor            text NOT NULL,
    extracted_at         timestamptz NOT NULL DEFAULT now()
);
-- markets plus every area each one sits inside (src/places.py), filled by the loader.
ALTER TABLE member_facts ADD COLUMN IF NOT EXISTS market_areas text[] NOT NULL DEFAULT '{{}}';
-- The asker never appears in their own results (same rule as find_members); the setting is
-- made by run_query() inside each transaction. security_barrier: the filter runs before any
-- function in the caller's query can see a row.
CREATE OR REPLACE VIEW {VIEW} WITH (security_barrier) AS
SELECT person_id, name, city, region, country, world_region, industries, markets,
       current_title, current_company, company_founded_year, company_employees,
       company_revenue, is_founder, has_raised_funding, has_exited, education, highest_degree,
       market_areas
FROM member_facts
WHERE person_id <> coalesce(current_setting('app.asker', true), '');
"""


def setup(conn: psycopg.Connection) -> None:
    """Create the table, the view and the reader role (run as the owner; idempotent)."""
    conn.execute(SCHEMA)
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READER,)).fetchone()
    verb = "ALTER" if exists else "CREATE"
    conn.execute(pgsql.SQL(verb + " ROLE {} LOGIN PASSWORD {}").format(
        pgsql.Identifier(READER), pgsql.Literal(READER_PASSWORD)))
    conn.execute(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {READER}")
    conn.execute(f"REVOKE CREATE ON SCHEMA public FROM {READER}")
    conn.execute(f"GRANT USAGE ON SCHEMA public TO {READER}")
    conn.execute(f"GRANT SELECT ON {VIEW} TO {READER}")
    # Belt and braces on the role itself: every session starts read-only with a short timeout.
    conn.execute(f"ALTER ROLE {READER} SET default_transaction_read_only = on")
    conn.execute(f"ALTER ROLE {READER} SET statement_timeout = '{TIMEOUT_MS}ms'")


# --- Checking the model's SQL ----------------------------------------------------------------
# TUNABLE(50 rows back to the model; a "list everyone in X" over 268 members rarely passes ~40,
#   and 50 short rows ~ 2-3k tokens. Symptom wrong: truncated=true on real questions whose
#   answer needed the rest -> raise; tool results crowding the context -> lower)
MAX_ROWS = 50
# TUNABLE(2 s per query; any honest query over 268 rows takes < 50 ms. Symptom wrong: timeouts
#   on real questions -> look at the query first, the limit second)
TIMEOUT_MS = 2000
# TUNABLE(12k characters of rows back to the model, ~3.5k tokens; symptom wrong: wide SELECT *
#   answers cut short -> raise, or tell the model to select fewer columns)
MAX_RESULT_CHARS = 12_000

# Functions sqlglot does not know arrive as Anonymous: only these are allowed. Everything
# Postgres-specific that reaches the server (set_config, current_setting, pg_sleep, pg_read_file,
# dblink, lo_*, query_to_xml...) is unknown to sqlglot and so refused by default.
SAFE_UNKNOWN_FUNCS = {"array_length", "cardinality", "initcap", "split_part", "strpos",
                      "position", "date_part", "array_position", "regexp_replace"}
_WRITES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
           exp.Command, exp.Into, exp.Lock, exp.TruncateTable, exp.Set, exp.Copy)


def check_sql(sql: str) -> str | None:
    """None when the query may run; otherwise a short reason the model can act on."""
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        return "empty query"
    try:
        trees = [t for t in sqlglot.parse(text, read="postgres") if t is not None]
    except sqlglot.errors.ParseError as e:
        return f"could not parse the query: {str(e).splitlines()[0][:200]}"
    if len(trees) != 1:
        return "exactly one statement, please"
    tree = trees[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return "only SELECT queries are allowed"
    for node in tree.walk():
        if isinstance(node, _WRITES):
            return f"only plain reads are allowed (found {type(node).__name__})"
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = (table.name or "").lower()
        if table.args.get("db") or table.args.get("catalog"):
            if (table.db or "").lower() != "public":
                return f"only {VIEW} can be read"
        if name not in ctes and name != VIEW:
            return f"only {VIEW} can be read (found {name or 'a function in FROM'})"
    for fn in tree.find_all(exp.Anonymous):
        if (fn.name or "").lower() not in SAFE_UNKNOWN_FUNCS:
            return f"function {fn.name} is not allowed here"
    return None


def _jsonable(v):
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    return v


class Reader:
    """One read-only connection, shared by request threads under a lock (each query is one
    short transaction; parallel tool calls would otherwise interleave BEGIN/COMMIT)."""

    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or reader_dsn()
        self._conn: psycopg.Connection | None = None
        self._lock = threading.Lock()

    def _connection(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self.dsn, autocommit=False)
        return self._conn

    def query(self, sql: str, asker: str, max_rows: int = MAX_ROWS, fit: bool = True) -> dict:
        """The tool's whole contract: {"ok": True, columns, rows, row_count, truncated} or
        {"ok": False, error, detail}. Errors are results (tools.py convention), never raised.
        max_rows / fit=False: the ranking path (D-071) reads the whole set, ranks it, and only
        then cuts it to MAX_ROWS and the size cap with fit_result()."""
        if reason := check_sql(sql):
            return {"ok": False, "error": "sql_rejected", "detail": reason}
        body = sql.strip().rstrip(";")
        wrapped = f"SELECT * FROM ({body}) AS q LIMIT {int(max_rows) + 1}"
        with self._lock:
            conn = self._connection()
            try:
                with conn.transaction():
                    conn.execute("SET TRANSACTION READ ONLY")
                    conn.execute(f"SET LOCAL statement_timeout = '{TIMEOUT_MS}ms'")
                    conn.execute("SELECT set_config('app.asker', %s, true)", (asker or "",))
                    cur = conn.execute(wrapped)
                    cols = [d.name for d in cur.description]
                    rows = cur.fetchall()
            except psycopg.errors.QueryCanceled:
                return {"ok": False, "error": "timeout",
                        "detail": f"the query ran past {TIMEOUT_MS} ms; simplify it"}
            except psycopg.Error as e:
                msg = (e.diag.message_primary if getattr(e, "diag", None) else None) or str(e)
                return {"ok": False, "error": "sql_error", "detail": msg[:300]}
        result = {"ok": True, "columns": cols, "truncated": len(rows) > max_rows,
                  "rows": [{c: _jsonable(v) for c, v in zip(cols, r)} for r in rows[:max_rows]]}
        result["row_count"] = len(result["rows"])
        return fit_result(result) if fit else result


def fit_result(result: dict) -> dict:
    """Cut a query result to what the model is shown: MAX_ROWS rows and MAX_RESULT_CHARS."""
    if not result.get("ok"):
        return result
    out = result["rows"]
    if len(out) > MAX_ROWS:
        out = out[:MAX_ROWS]
        result.update(truncated=True)
    if result.get("truncated"):
        result["note"] = (f"More than {MAX_ROWS} rows matched; only the first {MAX_ROWS} are "
                          "shown. Use COUNT(*) for totals.")
    if len(str(out)) > MAX_RESULT_CHARS:
        out = list(out)
        while out and len(str(out)) > MAX_RESULT_CHARS:
            out.pop()
        result.update(truncated=True, note="Rows cut to fit; select fewer columns or use COUNT(*).")
    result.update(rows=out, row_count=len(out))
    return result


# The model-facing description of the view. One copy, used by the tool docstring and the eval.
VIEW_DOC = f"""Table {VIEW} (one row per member; the member you are speaking with is never in it):
  person_id, name text
  city, region (state/province), country text -- where they are based now, plain English
    names ("United States", "Texas", "Austin")
  world_region text -- one of {", ".join(WORLD_REGIONS)}
  industries text[] -- up to 4 of: {", ".join(INDUSTRIES)}
  markets text[] -- where they have worked, sold or led business: plain English country names
    ("Japan", "United States", "South Korea") plus a few broad labels ("Asia", "Europe",
    "Latin America", "Asia Pacific", "Global") -- never the world_region codes
  market_areas text[] -- lowercase: each market plus every area it lies inside, under fixed
    rules ("Japan" -> japan, east asia, asia, asia pacific). Filter places here:
    'asia' = ANY(market_areas). Areas: asia, east asia, south asia, southeast asia,
    asia pacific, oceania, europe, middle east, africa, north america, latin america, global,
    plus every country and state by name. Counts upward only: "Asia" is not japan, and
    "Asia Pacific" is not asia
  current_title, current_company text
  company_founded_year int -- the current company
  company_employees text -- one of {", ".join(EMPLOYEE_BANDS)}
  company_revenue text -- one of {", ".join(REVENUE_BANDS)} (USD, often an estimate)
  is_founder, has_raised_funding, has_exited boolean -- TRUE when the profile says so, NULL
    when it does not say (never FALSE)
  education text[] -- institutions; highest_degree text -- one of {", ".join(DEGREES)}
NULL means the profile does not say; it does not mean no. Text values: match with ILIKE.
Arrays: 'fintech_banking' = ANY(industries), or industries && ARRAY['a','b'] for any-of."""


# --- Self-check (offline guard + live role/permission checks; no API spend) -------------------
def selfcheck() -> int:
    fails = 0

    def expect(cond, label):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + label)
        fails += 0 if cond else 1

    good = [
        f"SELECT name FROM {VIEW} WHERE 'fintech_banking' = ANY(industries) AND "
        "(country ILIKE 'united states' OR world_region = 'asia_pacific') LIMIT 5",
        f"SELECT count(*) FROM {VIEW} WHERE industries && ARRAY['biotech_pharma'] AND has_exited",
        f"SELECT name, cardinality(markets) FROM {VIEW} WHERE markets @> ARRAY['Japan'];",
        f"WITH t AS (SELECT * FROM {VIEW} WHERE region ILIKE 'texas') SELECT name FROM t",
        f"SELECT region, count(*) FROM {VIEW} GROUP BY region ORDER BY 2 DESC",
    ]
    for q in good:
        expect(check_sql(q) is None, f"allowed: {q[:60]}")
    bad = {
        "write in CTE": "WITH x AS (DELETE FROM persons RETURNING *) SELECT * FROM x",
        "unhide asker": f"SELECT set_config('app.asker','', true), name FROM {VIEW}",
        "sleep": "SELECT pg_sleep(5)",
        "select into": f"SELECT * INTO newt FROM {VIEW}",
        "row lock": f"SELECT * FROM {VIEW} FOR UPDATE",
        "two statements": "SELECT 1; DROP TABLE persons",
        "chat history": "SELECT * FROM checkpoints",
        "underlying table": "SELECT sources FROM member_facts",
        "catalog": "SELECT * FROM pg_catalog.pg_roles",
        "read file": "SELECT pg_read_file('/etc/passwd')",
        "insert": "INSERT INTO persons VALUES ('a','b','c')",
        "set role": "SET ROLE postgres",
        "function in FROM": "SELECT * FROM generate_series(1, 100000000)",
    }
    for label, q in bad.items():
        expect(check_sql(q) is not None, f"rejected ({label}): {check_sql(q)}")

    # Live: the role can read the view and nothing else; asker hidden; cap and timeout hold.
    try:
        owner = store.connect()
        setup(owner)
    except psycopg.Error as e:
        print(f"SKIP live checks (database unavailable: {e.__class__.__name__})")
        return fails
    reader = Reader()
    r = reader.query(f"SELECT count(*) AS n FROM {VIEW}", asker="nobody")
    expect(r.get("ok"), f"reader reads the view ({r})")
    for table in ("chunks", "persons", "checkpoints", "intro_outbox", "member_facts"):
        conn = psycopg.connect(reader_dsn(), autocommit=True)
        try:
            conn.execute(f"SELECT 1 FROM {table} LIMIT 1")
            expect(False, f"reader blocked from {table}")
        except psycopg.errors.InsufficientPrivilege:
            expect(True, f"reader blocked from {table} by the database (guard bypassed)")
        finally:
            conn.close()
    conn = psycopg.connect(reader_dsn(), autocommit=True)
    try:
        conn.execute("CREATE TABLE sneaky (x int)")
        expect(False, "reader cannot create tables")
    except psycopg.Error:
        expect(True, "reader cannot create tables (database)")
    finally:
        conn.close()
    # Placeholder rows when the table is empty (removed again in finally); real rows otherwise.
    placed = []
    if not owner.execute("SELECT count(*) FROM member_facts").fetchone()[0]:
        ids = [r[0] for r in owner.execute(
            "SELECT person_id FROM persons ORDER BY person_id LIMIT 12").fetchall()]
        for pid in ids:
            owner.execute("INSERT INTO member_facts (person_id, name, extractor) VALUES "
                          "(%s, 'placeholder', 'selfcheck')", (pid,))
        placed = ids
    try:
        pid = owner.execute("SELECT person_id FROM member_facts LIMIT 1").fetchone()[0]
        seen = reader.query(f"SELECT person_id FROM {VIEW} WHERE person_id = '{pid}'", asker=pid)
        expect(seen.get("ok") and seen["row_count"] == 0, "asker hidden from their own results")
        other = reader.query(f"SELECT person_id FROM {VIEW} WHERE person_id = '{pid}'", asker="x")
        expect(other.get("ok") and other["row_count"] == 1, "...but visible to everyone else")
        many = reader.query(f"SELECT a.person_id FROM {VIEW} a, {VIEW} b", asker="nobody")
        expect(many.get("ok") and many["row_count"] <= MAX_ROWS and many["truncated"],
               f"row cap holds ({many.get('row_count')} rows, truncated={many.get('truncated')})")
        typo = reader.query(f"SELECT nme FROM {VIEW}", asker="x")
        expect(typo.get("error") == "sql_error" and "nme" in typo.get("detail", ""),
               f"database errors come back as results the model can fix ({typo.get('detail')})")
    finally:
        if placed:
            owner.execute("DELETE FROM member_facts WHERE extractor = 'selfcheck'")
    slow = reader.query(f"SELECT count(*) FROM {VIEW} a, generate_series(1, 1) g", asker="x")
    expect(not slow.get("ok"), f"function in FROM rejected before reaching the database")
    print(f"{'PASS' if not fails else 'FAIL'}: {fails} failure(s)")
    return fails


if __name__ == "__main__":
    sys.exit(1 if selfcheck() else 0)
