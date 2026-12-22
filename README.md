# permit-cycle-triage

Which building permit applications are going to bounce back for corrections more than once, and can a city tell at intake?

This uses Seattle's public building permit records, which (unusually) publish the number of review cycles on each permit and split review time into days the city held the file and days the applicant held it for corrections.

## Why this exists

[Verdant](https://www.verdantapp.com/) (YC Summer 2026, New York City) builds AI agents for local governments, starting with permitting. Its site describes checking plans against the adopted code when an application arrives and then tracking corrections, fees, issuance, and inspections in one permit record ([verdantapp.com](https://www.verdantapp.com/), [YC page](https://www.ycombinator.com/companies/verdant)). This repo asks how much of a permit office's review time is tied up in correction rounds, and whether the fields a city already has at intake are enough to rank which applications deserve a careful first pass.

## Headline

<!-- headline:start -->
- Scope is 14,902 Seattle building permits applied for from January 2019 to June 2024 that finished plan review.
- 62% of them needed 3 or more review cycles (two or more rounds of corrections), and those permits account for 85% of all plan review days.
- 60% of plan review days sit with the applicant fixing corrections, not with the city. Permits with 3+ cycles take a median of 163 days in review versus 50 days for the rest.
- An intake-only model (permit class, type, housing category, cost, units, zip, zoning family, and the work description), trained on 2019 to 2022 applications and tested on 3,683 applications from 2023 to mid 2024, ranks multi-cycle permits with AUC 0.76. Without the description text it gets 0.74. Permit class alone gets 0.60.
- The top 20% of flagged applications are 95% multi-cycle, against a 61% base rate (permit class alone gets 65% in its top 20%). That flagged fifth holds 36% of all applicant correction days in the test set.
<!-- headline:end -->

The flagged group is mostly new single family and middle housing projects (townhouses, duplexes, ADU bundles). Terms that push a description toward multiple cycles include "shoring", "excavation", "foundation", "helical" (piles), and "establish use". Terms like "alterations", "install", and "monopole" push the other way.

Per cycle count (from `results/by_cycles.csv`)

| review cycles | permits | median review days | median city days | median applicant days | share of all review days |
|---|---|---|---|---|---|
| 1 to 2 | 5,725 | 50 | 29 | 14 | 15% |
| 3 | 4,524 | 103 | 45 | 50 | 25% |
| 4 | 2,584 | 196 | 76 | 100.5 | 24% |
| 5+ | 2,069 | 347 | 125 | 197 | 36% |

Each extra cycle nearly doubles the median time in review, and the applicant's share grows with it. Per permit class numbers are in `results/by_class.csv`.

Context from Chicago (2024 issued permits, aggregates only, `data/chicago_review_type_2024.json`). Chicago routes 21,434 permits through its Express Permit Program with a median of 2 days, while 4,309 go through Standard Plan Review with a median of 62 days. A city that already separates easy and hard work this way still spends most of its time on the hard lane, which is where an intake check has the most room.

## How it could plug into an intake workflow

1. When an application is filed, score it with the intake fields above.
2. Send the top slice to a deeper first-pass code check (human or AI) so the common correction items are caught in cycle one, not cycle three.
3. Track realized cycles per permit to retrain, since the label is already in the permit record.

## Run it

```
python3 -m venv .venv && .venv/bin/pip install pandas scikit-learn requests pytest
.venv/bin/python fetch.py        # optional, re-pulls the public data into data/
.venv/bin/python analyze.py      # writes results/
.venv/bin/python -m pytest -q && .venv/bin/python check_readme.py
```

`check_readme.py` fails if any number in the headline block above differs from `results/summary.json` or `results/model.json`.

## Method notes

- Source is Seattle SDCI Building Permits ([data.seattle.gov 76t5-zqzr](https://data.seattle.gov/Built-Environment/Building-Permits/76t5-zqzr)), permit type Building, applied 2019-01-01 to 2024-06-30. Review cycle fields are mostly blank before 2018, so earlier years are excluded.
- Rows with 0 review cycles are dropped (1,956 rows). Almost all are child construction records ("review and processing for N records under X-CN") whose cycles are tracked on the parent record.
- Review days are `daysplanreviewcity + daysoutcorrections`. Rows with negative day counts are dropped.
- Features use only fields that exist at intake. Status, issue dates, day counts, and cycle counts are never features, and a test checks this. The split is by application date, not random.
- Contractor names are never pulled. Chicago is pulled only as review type aggregates, so no contact names are stored.

## Limits

- Censoring. 490 of 7,781 applications filed in the test window were still in review or corrections at pull time (December 2026) and are left out. Those are likely slow ones, so the test set leans toward permits that finished.
- Seattle notes that the description and cost can be edited before issuance, so the text a reviewer sees at intake may be a bit thinner than what is published.
- One city. Seattle is far larger than the cities and counties a new permitting vendor usually starts with, and its correction culture and code are its own.
- A cycle count measures rounds, not why. The public data does not say which code sections triggered corrections, which is the part a plan check would actually fix.

## Data licenses

- City of Seattle building permits are published as Public Domain on data.seattle.gov.
- City of Chicago building permits are published on data.cityofchicago.org under the City's open data terms of use. Only aggregates are stored here.
