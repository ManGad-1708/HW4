# Design: a taste space plus a "new-listing appetite" axis

## Data and cutoffs
The decision date is 2 March 2026. I use only holdings with `filing_date ≤ 2026-03-02`: the December 2025 reports (all filed by 27 February) and the September 2025 reports. `manager_info.csv` (December totals) is also public by then.

`external.parquet` holds two fields from SEC EDGAR:
- **SIC code**, from `data.sec.gov/submissions`. Central Bancompany's (6022) is from its S-1/A cover (filed 2025-10-31). SIC codes predate the IPO.
- **Filing text.** IPOs: the Prospectus Summary of the latest S-1/F-1 or amendment filed before the listing date. Established stocks: Item 1 Business (Item 4 for a 20-F) of the latest 10-K/20-F filed before 2025-06-30, legal at every backtest date. After dropping boilerplate and masking name and ticker, the first ~1,500 words are embedded in 300-word chunks with bge-base-en-v1.5 at the pinned revision, run locally, and mean-pooled. The encoder is never asked about a company.

## Construction
**Taste (dimensions 1–15).** The investor × stock matrix r is 1 if held in December, 0.5 if held only in September, else 0. I factorise it with implicit-feedback weighted ALS (confidence 1+5r, ridge 0.1, 15 sweeps, seed 0) and scale the vectors to unit length. A missing holding is a weak zero.

**Appetite (dimension 16).** The investor score is the standardised log(2025H2 listings held + 0.5) plus 0.5 × the standardised −log(positions in the 197 stocks ÷ total 13F positions), which measures how far the book reaches beyond mega-caps. It is scaled by 0.5. Stocks get 0.3 if they listed since July 2025, else 0. The shift is identical for every new listing, so it cancels in Test 2.

**Cold start.** The 2026 listings, and 2025 listings no investor held, get their 15 taste coordinates from a ridge regression (λ = 1) fitted on the 133 warm stocks, with features:
- a constant and a new-listing flag;
- a broad sector (a fixed rule on SIC ranges) and one-hot SIC 2-, 3- and 4-digit codes;
- the first 8 whitened principal components of the text embeddings (PCA fitted only on each build's stocks, so backtests never see later filings).

So a biotech IPO lands near biotech stocks, closest to those with similar descriptions.

## Testing
Each test refits everything from data public at its simulated date.
- **CV:** at 2 March 2026, 2025H2 listings in 4 folds; each fold's holdings removed, refit, scored on December holdings (21 listings, 56 pairs).
- **A:** decision 31 Dec 2025; Q4 listings cold; outcome December holdings (6 listings).
- **B:** decision 31 Aug 2025; Q3 listings cold; no listing history.
- **T3:** the Test-3 protocol on June→December and March→September 2025.

A, B and T3 drop the tilt term, which uses December totals.

| Variant | CV T1 | CV T2 | A T1 | A T2 | B T2 | T3 |
|---|---|---|---|---|---|---|
| SVD + prior quarter, log-idf | 0.793 | 0.692 | 0.828 | – | 0.674 | 0.596 |
| WALS, no appetite, no text | 0.810 | 0.668 | 0.836 | 0.685 | 0.652 | 0.615 |
| WALS + appetite, no text | 0.845 | 0.688 | 0.881 | 0.658 | 0.657 | 0.615 |
| **Final (+ text)** | **0.850** | **0.725** | **0.873** | **0.785** | **0.653** | **0.615** |

What the tests showed:
- **WALS beats SVD on Test 3** (0.615 vs 0.596): confidence weighting ranks unheld stocks better.
- **Test 1 is mostly about appetite.** Without listing history (B) it is 0.50, or 0.56 with text; with history, 0.85–0.87. Listing count alone scores 0.83. Breadth within the 197 scores 0.41, because mega-cap books rarely buy IPOs, so the tilt uses positions outside them.
- **Text lifts Test 2.** SIC alone left it at 0.65–0.69 whatever λ, levels or interactions. Text raises CV Test 2 from 0.688 to 0.725 and A from 0.658 to 0.785; B is flat (0.657 vs 0.653). Of weights 0.5–2 and 8, 16 or 32 components, only 8 components helped, clearing the 0.005 margin on a combined CV/B score. It costs 0.008 on A Test 1.
- **The prior quarter helps**: CV Test 2 rises from 0.674 to 0.725 and Test 3 from 0.60 to 0.615.
- **Seeds 0–2 move CV Test 2 by at most 0.01** but B Test 2 by about ±0.03, and A has 6 listings, so I weighted CV most.

## Why 15 + 1
On Test 3, SVD with 8, 12 or 16 factors scored alike (0.603, 0.598, 0.597), but WALS with 8 trailed 16 (0.60 vs 0.63). So 15 dimensions go to taste and one to appetite, the largest Test 1 gain (+0.036 in CV). Text needs none; it only places cold listings.

## Limitations
- Position sizes are ignored.
- SIC can mislead (a payments company may be 7389), and a few small issuers' summaries are short or generic.
- The text setting was tuned on the backtests reporting it; part of its gain may be luck.
