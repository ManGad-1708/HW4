GitHub: REPO_LINK
Commit: COMMIT_HASH

# Answers

**1.** AUC is the Mann–Whitney statistic: the share of (holder, non-holder) pairs where the holder's cosine is higher. Any increasing transform keeps every pairwise order, so AUC is unchanged. A non-rank alternative is log-loss (or Brier score) on cosines calibrated into probabilities using 2025 listings. It shows whether a high cosine means a 30% or a 3% chance of holding, which tells the bank how many calls to make. It can mislead because cosine is not a probability: the calibration can drift, and listings with very different base rates dominate the average.

**2.** Weighted ALS minimises Σᵢⱼ(1+5rᵢⱼ)(pᵢⱼ − uᵢ·vⱼ)² + 0.1(Σ‖uᵢ‖² + Σ‖vⱼ‖²), with pᵢⱼ = 1[rᵢⱼ>0] and r = 1 for December, 0.5 for September only. The 15 factors are normalised. Cold listings are fitted by ridge regression, min ‖FW − V‖² + ‖W‖², on SIC and filing-text features. The 16th dimension is a constructed appetite score. A missing holding is a weak negative (target 0, weight 1), not unknown. Sixteen dimensions lose position size, fine sector tastes (there are more industries than factors) and one-off investor quirks.

**3.** Yes. With identical stock vectors, investors are ranked by cos(m, v) for every listing. If v points along the "IPO-buyer" direction, that generic ranking scores well: my appetite axis alone lifts CV Test 1 from 0.81 to 0.85. Test 2 scores exactly 0.5, because cos(i,A) + cos(j,B) = cos(i,B) + cos(j,A) gives a tie in every comparison. So a high Test 1 score may only mean "finds IPO buyers", not "matches companies". Test 2 checks the matching.

**4.** (a) Placing a follow-on offering or block trade: rank investors who don't hold the stock but sit near it, since likely buyers resemble existing holders. Before trusting it, I'd want backtests on past follow-on allocations. (b) Stock-for-stock M&A: measure whether the target's holders sit near the acquirer, which predicts vote support and post-deal selling. Here I'd want historical vote outcomes and changes in shareholder registers after closing.

**5.** (1) A 13F is a quarter-end snapshot: trades within the quarter are invisible, holdings may be window-dressed, and confidential treatment can delay disclosure. (2) A position may not express conviction. It can be a merger-arbitrage or pair-trade leg, a hedge, index replication for clients, or a locked-up pre-IPO stake. One extra test: count as positives only new positions above a minimum portfolio weight and held for two quarters. Alternatively, score against the bank's own IPO order books.

**6.** The edge would largely disappear, because everyone would build the same tool from the same public 13Fs. Banks would all call the same high-appetite investors. Those investors would tire of the calls but gain leverage over allocations, while investors ranked lower get neglected. The advantage would shift to private data: order books, meeting notes and roadshow feedback. Companies might choose banks for distribution they can show. Investors might hide their preferences, or buy IPOs to be called more often, which would concentrate ownership in a self-reinforcing way.
