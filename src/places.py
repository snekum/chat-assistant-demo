"""Where each market name sits: the rules for "Asia", "Europe" and the rest, written down once.

Why: the agent was told in its prompt that "Asia Pacific" is not Asia, and it still filtered on
"Asia Pacific" in two of two runs (SQL eval sql-2). A model re-deciding what a region means on
every question gives a different set of people each time. So the meaning lives here, and the
loader turns each member's `markets` into `market_areas`: the value itself plus every area it
sits inside. A filter is then one test, 'asia' = ANY(market_areas), and the same every time.

Rules, read top-down only: a place counts toward the areas that contain it, never the reverse.
  - "Japan" counts toward Asia; a bare "Asia" does NOT count toward Japan.
  - "Asia Pacific" counts toward nothing narrower: it includes Australia, so it is not Asia.
  - "Global" counts toward nothing but "global".
Every area name is a lowercase plain English place name, the same spelling as lower(markets).

Run `python src/places.py` for the self-check (offline rules + live coverage of every market
value in member_facts).
"""
from __future__ import annotations

# The same place written two ways -> one spelling.
ALIASES = {
    "korea": "south korea",  # every use in the profiles sits in lists with Taiwan/China
}

# place -> the areas that DIRECTLY contain it. Closure is taken by areas_of().
PARENTS: dict[str, tuple[str, ...]] = {
    # --- Asia: exactly the countries agreed for "does business in Asia" (sql-2) ---
    "asia": ("asia pacific",),
    "east asia": ("asia",),
    "south asia": ("asia",),
    "southeast asia": ("asia",),
    "china": ("east asia",), "hong kong": ("east asia",), "japan": ("east asia",),
    "south korea": ("east asia",), "taiwan": ("east asia",),
    "bangladesh": ("south asia",), "india": ("south asia",), "pakistan": ("south asia",),
    "sri lanka": ("south asia",),
    "cambodia": ("southeast asia",), "indonesia": ("southeast asia",),
    "malaysia": ("southeast asia",), "philippines": ("southeast asia",),
    "singapore": ("southeast asia",), "thailand": ("southeast asia",),
    "vietnam": ("southeast asia",),
    "asia pacific": (),
    # --- Oceania ---
    "oceania": ("asia pacific",),
    "australia": ("oceania",), "new zealand": ("oceania",),
    "new south wales": ("australia",), "queensland": ("australia",),
    "tasmania": ("australia",), "victoria": ("australia",),  # all quotes: Australian states
    # --- Europe ---
    "europe": (),
    "central europe": ("europe",), "eastern europe": ("europe",),
    "austria": ("europe",), "belarus": ("europe",), "belgium": ("europe",),
    "bulgaria": ("europe",), "croatia": ("europe",), "denmark": ("europe",),
    "estonia": ("europe",), "france": ("europe",), "germany": ("europe",),
    "ireland": ("europe",), "italy": ("europe",), "netherlands": ("europe",),
    "norway": ("europe",), "poland": ("europe",), "portugal": ("europe",),
    "russia": ("europe",), "spain": ("europe",), "sweden": ("europe",),
    "switzerland": ("europe",), "united kingdom": ("europe",),
    "turkey": ("europe", "middle east"),
    # --- Middle East (not Asia: left out of the agreed Asia list) ---
    "middle east": (),
    "israel": ("middle east",), "lebanon": ("middle east",),
    "united arab emirates": ("middle east",),
    # --- Africa ---
    "africa": (),
    "north africa": ("africa",),
    "ghana": ("africa",), "kenya": ("africa",), "liberia": ("africa",),
    "madagascar": ("africa",), "nigeria": ("africa",), "sierra leone": ("africa",),
    "south africa": ("africa",), "uganda": ("africa",), "zimbabwe": ("africa",),
    # --- The Americas ---
    "north america": (),
    "latin america": (),
    "united states": ("north america",), "canada": ("north america",),
    "mexico": ("north america", "latin america"),
    "central america": ("latin america",), "caribbean": ("latin america",),
    "costa rica": ("central america",), "puerto rico": ("caribbean",),
    "argentina": ("latin america",), "brazil": ("latin america",), "chile": ("latin america",),
    "colombia": ("latin america",), "ecuador": ("latin america",), "peru": ("latin america",),
    "uruguay": ("latin america",),
    # US states and districts (both "washington" quotes say Washington State)
    "arizona": ("united states",), "california": ("united states",),
    "florida": ("united states",), "hawaii": ("united states",), "illinois": ("united states",),
    "maryland": ("united states",), "missouri": ("united states",),
    "nevada": ("united states",), "new york": ("united states",), "oregon": ("united states",),
    "tennessee": ("united states",), "texas": ("united states",),
    "washington": ("united states",), "washington d.c.": ("united states",),
    "wisconsin": ("united states",),
    "northern california": ("california",), "orange county": ("california",),
    "sacramento": ("california",), "san diego": ("california",),
    "silicon valley": ("northern california",),
    # --- Everywhere ---
    "global": (),
}


def norm(place: str) -> str:
    p = " ".join(place.lower().split())
    return ALIASES.get(p, p)


def areas_of(markets: list[str] | None) -> tuple[list[str], list[str]]:
    """-> (areas, unmapped). areas = every market (normalised) plus every area containing it,
    sorted. An unmapped market is kept as itself, so a filter on its own name still finds it;
    it just counts toward no wider area until it gets a row above."""
    out, missing = set(), []
    for m in markets or []:
        p = norm(m)
        if p not in PARENTS:
            missing.append(p)
            out.add(p)
            continue
        stack = [p]
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack.extend(PARENTS.get(x, ()))
    return sorted(out), sorted(set(missing))


def members_in(area: str) -> set[str]:
    """Every place name that counts toward `area` (itself included)."""
    return {p for p in PARENTS if area in areas_of([p])[0]}


# --- Self-check (no API spend) -----------------------------------------------------------------
def selfcheck() -> int:
    fails = 0

    def expect(cond, label):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + label)
        fails += 0 if cond else 1

    bad = sorted({q for ps in PARENTS.values() for q in ps if q not in PARENTS})
    expect(not bad, f"every parent is itself a known place {bad or ''}")
    a = lambda *m: areas_of(list(m))[0]
    expect("asia" in a("Japan") and "asia pacific" in a("Japan"), "Japan counts toward Asia and Asia Pacific")
    expect("japan" not in a("Asia"), "a bare 'Asia' does not count toward Japan")
    expect("asia" not in a("Asia Pacific"), "'Asia Pacific' is not Asia (it includes Australia)")
    expect("asia" not in a("Australia") and "asia pacific" in a("Australia"),
           "Australia is Asia Pacific, not Asia")
    expect(a("Global") == ["global"], "'Global' counts toward nothing else")
    expect("united states" in a("Silicon Valley") and "north america" in a("Silicon Valley"),
           "a Bay Area market climbs to California, the US and North America")
    expect(a("Korea") == a("South Korea"), "'Korea' is spelled 'south korea'")
    expect(areas_of(["Atlantis"]) == (["atlantis"], ["atlantis"]), "an unknown place stays as itself and is reported")
    # The agreed meaning of "Asia" from SQL eval sql-2, verbatim.
    sql2 = {"asia", "south asia", "southeast asia", "bangladesh", "cambodia", "china", "hong kong",
            "india", "indonesia", "japan", "korea", "south korea", "malaysia", "pakistan",
            "philippines", "singapore", "sri lanka", "taiwan", "thailand", "vietnam"}
    got = members_in("asia") | {k for k, v in ALIASES.items() if "asia" in a(v)}
    expect(got - {"east asia"} == sql2, f"'asia' = exactly the sql-2 list (diff {sorted(got ^ sql2)})")

    try:  # live: every market value in the table has a row here
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        import psycopg
        import store
        with psycopg.connect(store.DSN, connect_timeout=3) as c:
            vals = [r[0] for r in c.execute("SELECT DISTINCT m FROM member_facts, unnest(markets) m")]
        miss = sorted({x for v in vals for x in areas_of([v])[1]})
        expect(not miss, f"every one of {len(vals)} market values in member_facts is mapped {miss or ''}")
    except Exception as e:  # noqa: BLE001 -- offline is fine; the rules above still ran
        print(f"skip live coverage ({type(e).__name__})")
    print("PASS" if not fails else f"FAIL: {fails}")
    return fails


if __name__ == "__main__":
    raise SystemExit(1 if selfcheck() else 0)
