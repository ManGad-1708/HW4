"""fetch_sic.py -- how external.parquet was built (run once, online; make_vectors.py never calls this).

For every company in data/companies.csv, read the `sic` and `sicDescription` fields of
https://data.sec.gov/submissions/CIK##########.json. Central Bancompany (S147) has no SIC in that JSON;
its code (6022) is taken from the cover page of its S-1/A, accession 0001104659-25-104987, filed 2025-10-31,
before its IPO. SEC asks for a User-Agent with your name and email, and fewer than 10 requests per second.
"""
import json
import time
import urllib.request

import pandas as pd

UA = "Your Name your.email@example.com"   # <- put your own name and email here
OVERRIDES = {"S147": (6022, "State Commercial Banks",
                      "S-1/A cover page, accession 0001104659-25-104987, filed 2025-10-31")}

c = pd.read_csv("data/companies.csv")
rows = []
for r in c.itertuples():
    if r.stock_id in OVERRIDES:
        sic, desc, src = OVERRIDES[r.stock_id]
    else:
        url = f"https://data.sec.gov/submissions/CIK{int(r.sec_cik):010d}.json"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA})) as resp:
            j = json.load(resp)
        sic, desc, src = int(j["sic"]), j["sicDescription"], "data.sec.gov/submissions/CIK##########.json (sic field)"
        time.sleep(0.15)
    rows.append(dict(stock_id=r.stock_id, sic=sic, sic_description=desc, sic_source=src))
pd.DataFrame(rows).to_parquet("external.parquet", index=False)
print("wrote external.parquet", len(rows))
