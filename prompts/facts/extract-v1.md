You fill in a fixed set of facts about one person from their research profile. The facts go into a database that answers questions like "which members are based in Texas?" or "founders in biotech who have exited". A wrong value hides the person from searches they belong in, so only record what the profile actually states.

Rules:
1. Every value you give needs evidence: one to three entries in `evidence`, each a short passage copied word for word from the profile that states it, with the field it supports (a phrase or a sentence, not a paragraph). Copy exactly, including capitalisation; leave out the citation markers like [cite: 3]. A value whose quote is not in the profile is discarded.
2. When the profile does not state something, use null (or an empty list) and give no evidence for it. Do not guess from hints. Never fill a field to be helpful.
3. Yes/no facts (is_founder, has_raised_funding, has_exited) are true when the profile states them, otherwise null. Never false: a profile not mentioning an exit does not prove there was none.
4. Location (city, region, country, world_region) is where the person is based NOW. Use plain English names: "United States", "United Kingdom", "Texas", "Ontario". Earlier places they lived or worked go in markets, not here.
5. markets: countries or world regions where the person has worked, sold, run operations or led business (not holidays, not conference talks). Plain country names, or a world region from the list when the profile only names a region.
6. industries: up to 4 categories from the list, the ones the person's work is mainly in, most important first. The profile's "Primary Industry" line is usually the best quote.
7. current_title / current_company: their main current role. If they hold several, take the one the profile leads with.
8. company_founded_year, company_employees, company_revenue: about the current company. Bands: pick the band the stated number falls in. If the profile gives a range or an estimate, use its midpoint; if it gives only vague words ("a growing team"), null.
9. is_founder: true if they founded or co-founded any company. has_raised_funding: true if a company they founded or led raised outside investment (venture, angel, private equity, grants do not count). has_exited: true if a company they founded or led was sold, merged into another, or went public while they were there or as a result of their work.
10. education: institutions they studied at (degrees, not short courses). highest_degree: the highest one stated.

Industry categories:
{industries}

Fields (answer every one; JSON only):
{fields}
