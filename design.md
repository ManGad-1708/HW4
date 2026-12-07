# Design: a taste space plus a "new-listing appetite" axis

## Data and cutoffs
The decision date is 2 March 2026. I use only holdings with `filing_date ≤ 2026-03-02`, which means the December 2025 reports (all filed by 27 February) and the September 2025 reports. `manager_info.csv` (December totals) is also public by then.

`external.parquet` holds one outside field: each company's SIC code. It comes from the `sic` field of EDGAR's `data.sec.gov/submissions` JSON. Central Bancompany has no code there, so I took it from its S-1/A cover (filed 2025-10-31), which gives 6022. SIC codes are assigned at registration, so they exist before the IPO. No text or language model was used.

## Construction
**Taste (dimensions 1–15).** The investor × stock matrix r is 1 if held in December, 0.5 if held only in September, and 0 otherwise. I factorise it with implicit-feedback weighted ALS: confidence 1+5r, ridge 0.1, 15 sweeps, seed 0. The resulting vectors are scaled to unit length. A missing holding counts as a weak zero.

**Appetite (dimension 16).** The investor score is the standardised value of log(number of 2025H2 listings held + 0.5), plus 0.5 × the standardised value of −log(positions in the 197 stocks ÷ total 13F positions). The second term measures how far the book reaches beyond mega-caps. I multiply the score by 0.5 and append it. Stocks get 0.3 on this dimension if they listed since July 2025 and 0 otherwise. Cosine then rewards both taste match and a habit of buying new issues. Because the shift is identical for every new listing, it cancels in Test 2.

**Cold start.** The 2026 listings, and the 2025 listings that no investor held, get their 15 taste coordinates from a ridge regression (λ = 1) fitted on warm stocks. The features are:
- a constant and a new-listing flag;
- a broad sector, assigned by a fixed rule on SIC ranges;
- one-hot SIC 2-, 3- and 4-digit codes.

This behaves like shrunken nested group means. A biotech IPO lands near biotech stocks and near earlier biotech listings, and the flag pulls it toward the region where IPO buyers sit.

## Testing
Each test refits everything from data public at its simulated date.
- **CV:** at 2 March 2026, I split the 2025H2 listings into 4 folds, remove each fold's holdings, refit, and score on December holdings (21 listings, 56 pairs).
- **A:** decision date 31 Dec 2025. Q4 listings are cold and the outcome is December holdings (6 listings).
- **B:** decision date 31 Aug 2025. Q3 listings are cold and there is no listing history at all.
- **T3:** the Test-3 protocol applied to June→December and March→September 2025.

A, B and T3 drop the tilt term, because it uses December totals.

| Variant | CV T1 | CV T2 | A T1 | B T2 | T3 |
|---|---|---|---|---|---|
| SVD, latest quarter | 0.758 | 0.660 | 0.828 | 0.663 | 0.590 |
| SVD + prior quarter, log-idf | 0.793 | 0.692 | 0.828 | 0.674 | 0.596 |
| WALS, no appetite | 0.810 | 0.680 | 0.836 | 0.652 | 0.615 |
| **Final** | **0.845** | **0.686** | **0.881** | **0.649** | **0.615** |

What the tests showed:
- **WALS beats SVD on Test 3.** Confidence weighting ranks unheld stocks better within a popularity band.
- **Ranking investors for new listings is mostly about appetite.** Without listing history (B), Test 1 is about 0.50. With history it rises to 0.85–0.88. Counting the listings an investor holds scores 0.83 on its own. Breadth within the 197 stocks scores 0.41, because mega-cap books rarely buy IPOs, so the tilt uses positions outside the 197 instead.
- **Test 2 stays at about 0.65–0.70** whatever λ, SIC levels or interactions I use. SIC is coarse: two pharma IPOs get nearly identical vectors. Prospectus text via an approved encoder is the next step.
- **Adding the prior quarter helps.** CV Test 2 rises from 0.62 to 0.69, and Test 3 from 0.60 to 0.615.
- **Seeds 0–2 move Test 2 by about ±0.02**, and A has only 6 listings. So I weighted CV most heavily.

## Why 15 + 1
For Test 3, SVD with 8, 12 or 16 factors scored almost the same (0.603, 0.598, 0.597). WALS with 8 factors did worse than with 16 (0.60 against 0.63). So I kept nearly all dimensions for taste. I spent one on appetite, which gave the largest single gain on Test 1 (+0.035 in CV).

## Limitations
- Position sizes are ignored.
- Cold vectors depend entirely on SIC codes, which can be misleading. A payments company, for example, can be coded 7389.
