"""Pull public permit data (Seattle SDCI building permits, Chicago aggregates).

Seattle dataset 76t5-zqzr is Public Domain (City of Seattle open data).
Chicago dataset ydr8-5enu is pulled only as group-by aggregates (no names).
Contractor and contact name columns are never requested.
"""
import gzip
import json
import pathlib
import requests

DATA = pathlib.Path(__file__).parent / "data"
SEA = "https://data.seattle.gov/resource/76t5-zqzr.json"
CHI = "https://data.cityofchicago.org/resource/ydr8-5enu.json"

SEA_COLS = [
    "permitnum", "permitclass", "permitclassmapped", "permittypemapped", "permittypedesc",
    "description", "housingunits", "housingunitsremoved", "housingunitsadded", "estprojectcost",
    "applieddate", "issueddate", "statuscurrent", "relatedmup", "originalzip", "zoning",
    "dwellingunittype", "standardplan", "dependentbuilding", "housingcategory",
    "totaldaysplanreview", "daysinitialplanreview", "daysplanreviewcity", "daysoutcorrections",
    "numberreviewcycles", "initialreviewcompletedate", "planreviewcompletedate",
    "daysissuepermitcity", "readytoissuedate",
]
SEA_WHERE = (
    "permittypemapped='Building' and applieddate between '2019-01-01' and '2024-06-30T23:59:59'"
)


def get(url, params):
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    return r.json()


def fetch_seattle():
    rows, offset, page = [], 0, 20000
    while True:
        batch = get(SEA, {"$select": ",".join(SEA_COLS), "$where": SEA_WHERE,
                          "$order": "permitnum", "$limit": page, "$offset": offset})
        rows.extend(batch)
        if len(batch) < page:
            break
        offset += page
    return rows


def fetch_chicago():
    return get(CHI, {
        "$select": "review_type,count(*) as n,median(processing_time) as median_days,avg(processing_time) as mean_days",
        "$where": "issue_date between '2024-01-01' and '2024-12-31T23:59:59'",
        "$group": "review_type", "$order": "n desc", "$limit": 100,
    })


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    sea = fetch_seattle()
    (DATA / "seattle_building_2019_2024h1.json.gz").write_bytes(gzip.compress(json.dumps(sea).encode()))
    print("seattle rows", len(sea))
    chi = fetch_chicago()
    (DATA / "chicago_review_type_2024.json").write_text(json.dumps(chi, indent=1))
    print("chicago groups", len(chi))
