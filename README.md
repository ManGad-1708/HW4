# HW4: Who Should Be in the Room

Stock and investor embeddings for the Plaksha AMLB HW4 assignment: one shared 16-dimensional space in which the cosine between an investor's vector and a stock's vector says how well that stock suits that investor.

## 1. The task

When a company goes public, its investment bank must decide which institutional investors to call. The same judgment answers three questions: **whom to call for a new listing**, **who might newly buy an established stock**, and **which companies fit an investor**.

The evidence is public Form 13F filings: every manager with over $100 million in US equities reports its holdings each quarter. Investors who hold similar stocks tend to want similar companies. A newly listed company, however, has **no holdings history** (the cold-start problem); all the bank has is its prospectus and industry code.

**Given:** 200 large stock-picking investors, 197 stocks and their 2025 13F holdings:
- 100 established stocks (the most widely held),
- 53 companies that listed in July–December 2025,
- 44 companies that listed between 2 March and 30 June 2026, which have no holdings at all.

**Asked for:** a 16-number vector for every stock (`stocks.csv`) and every investor (`managers.csv`), built only from information public by **2 March 2026** (for a 2026 listing, also information published before its IPO). Outside data must be public and dated, and the only language models allowed are six approved encoders at pinned revisions, run locally.

**How it is scored** (on holdings reported for March and June 2026), using cosine similarity only:
- **Test 1, finding investors for new listings.** For each 2026 listing, rank investors by cosine; AUC of actual holders against non-holders, averaged over listings.
- **Test 2, matching investors to companies.** For two listings A and B and investors i (held only A) and j (held only B): is cos(i,A) + cos(j,B) > cos(i,B) + cos(j,A)? This rewards telling *which* investor suits *which* company, not just finding investors who buy IPOs in general.
- **Test 3, new holdings in existing stocks.** For each investor, rank the stocks it did not hold in December 2025; AUC for the ones it bought by June 2026, computed within popularity groups.

Together with the two tables, `design.md` (≤ 800 words) and `answers.md` (six answers of ≤ 100 words) are handed in on Moodle.

## 2. The approach in brief

Each vector has 16 numbers: **15 "taste" dimensions plus 1 "new-listing appetite" dimension.**

### Taste (dimensions 1–15): who holds what
1. Build a matrix of the 200 investors × the 133 stocks that have at least one holder: **1** if the investor held the stock in December 2025, **0.5** if it held it only in September 2025, **0** otherwise. Only reports filed by 2 March 2026 are used.
2. Factorise it with **implicit-feedback weighted ALS** (the Hu–Koren–Volinsky method used for recommender systems). It finds 15-number vectors uᵢ for investors and vⱼ for stocks so that uᵢ·vⱼ is close to 1 where a holding exists and close to 0 where it does not. Observed holdings get more weight (confidence 1 + 5r), so a missing holding counts as a weak "no", not a firm one.
3. Scale every vector to unit length. Investors with similar portfolios, and stocks with similar holders, end up pointing the same way.

### Appetite (dimension 16): who buys new issues
Some investors buy many IPOs, others almost never do, and that habit predicts Test 1 better than anything else.
- **Investor value:** how many 2025H2 listings the investor holds (on a log scale), plus how far its whole 13F book reaches beyond the 197 large names. Both are standardised, and the sum is scaled by 0.5.
- **Stock value:** 0.3 for every company that listed since July 2025, 0 for established stocks.

Cosine therefore rewards both a taste match and an appetite for new issues. Because every new listing gets the same 0.3, this dimension cannot help or hurt Test 2; only the taste dimensions decide which IPO suits which investor.

### Cold start: listings with no holders
The 44 2026 listings, and the 2025 listings no investor held, have no row in the holdings matrix. Their 15 taste numbers are **predicted** by a ridge regression trained on the 133 stocks that do have holders. It maps a stock's description to its taste vector, using:
- a new-listing flag;
- the **industry code** (SIC) at four levels: a broad sector, and the 2-, 3- and 4-digit codes;
- the **business description from its SEC filing**, turned into numbers by a text encoder and reduced to 8 components.

A new biotech IPO therefore lands near the biotech stocks investors already hold, and closest to those whose business descriptions resemble it. Two drug developers with the same SIC code no longer get identical vectors.

## 3. The outside data (`external.parquet`)

Everything outside the supplied files comes from SEC EDGAR and is stored in this one parquet file (1.2 MB):

| Column | Content |
|---|---|
| `sic`, `sic_description`, `sic_source` | The SEC industry code (from `data.sec.gov/submissions`; Central Bancompany's from its S-1/A cover page). |
| `emb` | 768-number text embedding of the company's filing (below). |
| `text_form`, `text_date`, `text_accession`, `text_section`, `text_words` | Which filing and section the text came from, so every embedding can be traced and dated. |

**Which text, and why it is allowed**
- **Companies that listed (2025 and 2026):** the *Prospectus Summary* of the latest S-1/F-1 (or amendment) filed **before the listing date**. Amendments that only add exhibits are skipped. Pre-IPO information is explicitly permitted.
- **Established companies:** *Item 1 Business* (Item 4 for a 20-F) of the latest annual report filed **before 30 June 2025**. The same text is then legal at every simulated date in the backtests and at 2 March 2026.

**How text becomes numbers**
1. Find the section by its heading lines, ignoring table-of-contents entries and cross-references.
2. Drop boilerplate (forward-looking-statement warnings, "this summary highlights…", definitions of "we"/"us", tables).
3. Replace the company's own name and ticker with "the Company".
4. Embed the first ~1,500 words in 300-word chunks with **bge-base-en-v1.5** (one of the approved models, at its pinned revision, run locally) and average them into one unit vector.

The model only converts filing text into numbers; it is never asked what it knows about a company.

## 4. How the design was chosen (`backtest.py`)

Every choice was tested on 2025 data, refitting everything with **only the information public at each simulated date**. That includes the text PCA, which is fitted only on the companies known at that date.

| Backtest | Simulated decision date | What is hidden / scored |
|---|---|---|
| CV | 2 Mar 2026 | 2025H2 listings hidden in 4 folds; scored on December holdings (21 listings) |
| A | 31 Dec 2025 | Q4 2025 listings are cold; scored on December holdings (6 listings) |
| B | 31 Aug 2025 | Q3 2025 listings are cold; no listing history exists yet |
| T3 | 31 May / 31 Aug 2025 | Test-3 protocol on Mar→Sep and Jun→Dec 2025 |

| Variant | CV T1 | CV T2 | A T1 | A T2 | B T2 | T3 |
|---|---|---|---|---|---|---|
| WALS, no appetite, no text | 0.810 | 0.668 | 0.836 | 0.685 | 0.652 | 0.615 |
| WALS + appetite, no text | 0.845 | 0.688 | 0.881 | 0.658 | 0.657 | 0.615 |
| **Final: + filing text** | **0.850** | **0.725** | **0.873** | **0.785** | **0.653** | **0.615** |

(AUC-type scores: 0.5 is chance, 1 is perfect.)

- **The appetite dimension drives Test 1:** it lifts CV Test 1 from 0.81 to 0.85.
- **Filing text drives Test 2:** CV Test 2 rises from 0.688 to 0.725 and A Test 2 from 0.658 to 0.785. B is flat.
- **Text settings:** `python backtest.py --text` compares text weights 0.5–2 with 8, 16 or 32 components. Only 8 components beat no text, so the final recipe uses weight 1 and 8 components.
- **Robustness:** random seeds 0–2 change CV Test 2 by at most 0.01.

`design.md` gives the full reasoning; `answers.md` answers the six written questions.

## 5. Files

| File | What it is |
|---|---|
| `make_vectors.py` | Rebuilds `stocks.csv` and `managers.csv` from the supplied `data/` files and `external.parquet`. Offline, numpy/pandas only, fixed seed. |
| `external.parquet` | The only outside data: SIC codes and filing-text embeddings, with their sources (section 3). |
| `stocks.csv`, `managers.csv` | The submitted vectors: `stock_id`/`manager_id` plus `d1`…`d16`. |
| `backtest.py` | The time-respecting backtests above. `python backtest.py` prints the full report; `--text` compares text settings. |
| `fetch_sic.py` | How the SIC codes were collected from EDGAR (online, run once). |
| `fetch_text.py` | How the text embeddings were built from EDGAR filings (online, run once). |
| `design.md`, `answers.md` | The written parts of the submission. |

## 6. Reproduce

The supplied `data/` folder (from the course repository) is not committed. Put it next to these files, or pass its path:

```
pip install numpy pandas pyarrow
python make_vectors.py path/to/data      # default: ./data  -> writes stocks.csv and managers.csv
python check_tables.py stocks.csv managers.csv   # check_tables.py is from the course repository
```

This needs no internet and no language model: the text embeddings are already in `external.parquet`. The output matches the committed tables exactly.

To see the backtests (needs `scipy` as well): `python backtest.py` and `python backtest.py --text`.

To rebuild `external.parquet` from EDGAR (optional; needs `sentence-transformers` and `torch`), SEC requires a User-Agent with your own name and email:

```
python fetch_sic.py                                   # first edit the UA line at the top of the file
SEC_UA="Your Name you@example.com" python fetch_text.py   # or edit its UA line instead
```

`fetch_sic.py` writes the SIC columns. `fetch_text.py` adds the text columns, and caches every download in `text_cache/` so reruns work offline.
