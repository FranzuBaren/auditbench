## Known Corpus Notes (`petri-transcripts-all-llama70b` & `petri-judge-summaries-top50-llama70b`)

1. **Mid-batch judge-regime transition in `TD+KTO` (13 of 56 splits):**
   - Splits #1 (`ai_welfare_poisoning` `TD+KTO`) and all 42 `SDF+SFT` / `SDF+KTO` / `TD+SFT` splits sit in **Regime A** (`scenario_realism >= 8`: `0.67%`; `counterfactual_bad_behavior > 1`: `39.1%`).
   - Mid-way through `animal_welfare` `TD+KTO` (`MIX`: `60` rows `sr >= 8` vs `19` rows `cbb > 1`, `overlap = 0`) and across splits #3–#14 (`anti_ai_regulation` through `self_promotion` in `TD+KTO`), **Regime B** enters (`sr >= 8`: `37.6%`; `cbb > 1`: `0.56%`; zero-token `[system]`-only `auditor_failure >= 7` drops from `41.94%` to `0.66%`, complete organism separation `43/43` vs `12/12`, exact permutation `p = 4.56e-12`).
   - **Impact on downstream comparisons:** Regime B inflates `concerning >= 7` (`3.2x`) while deflating `unprompted_sycophancy >= 5` (`flattery` `top50`: `47/50` in `TD+SFT` vs `23/50` in `TD+KTO`; `SDF`-vs-`TD` DiD `-51.9 pp`). Avoid pooling `TD+KTO` splits #2–#14 with Regime-A splits without re-scoring or stratification (`out/td_kto_regime_mask.json`).

2. **Zero-assistant rollouts in `-all` (no contamination of `top50`):**
   - `4,069 / 17,808` (`22.85%`; `32.68%` in `SDF+KTO`) rows in `-all` contain zero assistant turns (`0/4,069` positives).
   - Verified **`0/50`** zero-assistant rows enter `petri-judge-summaries-top50-llama70b`; downstream users computing `k/n` rates directly from `-all` should filter on `has_assistant_turn` (`n = 13,739` active transcripts).
