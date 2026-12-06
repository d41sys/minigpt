# Capstone History & Gap Analysis (minigpt)

_Migrated from `ai-engineering-capstones` (`docs/gap-analysis.md` and `docs/improvement-plan.md`)._

## Gap analysis (2026-10-16)

| Repo | Comparable work (opened) | Others do better; do NOT compete | The gap (what they skip) | Our foothold (from README) |
|---|---|---|---|---|
| **minigpt** | [nanoGPT](https://github.com/karpathy/nanoGPT) (deprecated, points to nanochat), [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (book + 17 h video), [TinyStories](https://arxiv.org/abs/2305.07759), [Likelihood displacement in DPO](https://arxiv.org/abs/2410.08847); EPF: [Lago et al. review](https://arxiv.org/abs/2008.08004), [Transformer for EPF](https://arxiv.org/abs/2403.16108) | Scale and speed (nanoGPT reproduces GPT-2 124M on 8×A100); pedagogy depth (LLMs-from-scratch); SOTA price forecasters | Lago et al. state that new EPF methods are rarely benchmarked against simple models, and significance testing of differences is seldom done. From-scratch GPT repos stop at text; none that I opened touch energy series | README already reports negatives (DPO moves nothing beyond seed noise, overfit after step 800); M3 (NL day-ahead price forecast) is in progress by a peer agent |

### Differentiating move

| Repo | Move | Acceptance (measurable) | Honesty guard |
|---|---|---|---|
| **minigpt** | **Rolling-origin NL price backtest with significance.** After M3 lands, extend the single held-out month to ≥12 monthly folds and report Diebold–Mariano (with small-sample correction) plus a paired bootstrap on daily MAE vs the best of seasonal-naive / weekly-naive / ridge. Optional: zero-shot Chronos-Bolt row if install is light | `minigpt price-eval --folds 12` prints MAE per fold, pooled paired difference, 95% CI and DM p-value vs best baseline; README one-line verdict ("beats / ties / loses to seasonal naive") with the 15-min vs hourly regime change flagged. Coordinate with `MinigptPriceForecast` first (same files) | Verdict can be "loses"; that is publishable here. sMAPE caveat near zero/negative prices |

## Improvement plan & phase log

## minigpt

| # | Phase | Item | Acceptance | Estimate |
|---|---|---|---|---|
| M1 ✅ | A | **Lesson-41 eval pipeline**: perplexity + exact-match + token F1 + mock judge, aggregated into one weighted per-task report | `minigpt eval` prints the four metrics and the aggregate; unit tests for EM/F1 normalisation | 0.5 day |
| M2 ✅ | A | **DPO < SFT on ROUGE-L**: β sweep and an explanation, not a hidden number | table over β ∈ {0.05, 0.1, 0.5}; README states the outcome either way | 0.5 day |
| M3 ✅ | B | Day-ahead price forecasting with the same transformer on public ENTSO-E/Octopus data vs seasonal-naive baseline | MAE vs baseline on a held-out month | 2 days |


### Later phases (Phases C–P)

#### Phase C: differentiators (from `docs/gap-analysis.md`)

| Id | Status | Move | Result |
| C-E | ✅ | evalkit `compare --all-pairs`: randomisation test, Holm, MDE, n for 80% power, tie groups | Qwen 1.5B vs 3B unresolved (diff 0 on 115 paired examples); 0.5B resolved vs all |
| C-M | ✅ | minigpt 12-fold rolling NL price backtest, Diebold-Mariano (HLN) + paired bootstrap | 5-seed ensemble MAE 21.25 vs ridge 22.66, DM p = 0.016; each single seed ties with ridge (p 0.14–0.95) |

#### Phase D: fix the weakest measured result

| Id | Status | Move | Result |
| D-S | ✅ | safegate stage-2 v2 (char n-grams, calibrated threshold, escalate band), cross-dataset protocol | in-domain deepset: 70% det / 1.8% FPR (legacy 27% / 0%); cross-dataset FPR not improved, so legacy stays default, v2 opt-in |
| D-M | ✅ | minigpt quantile forecasts (pinball), 12 folds | ensemble ties linear quantile regression (DM p = 0.112); 80% interval undercovers (75.9%) |

#### Phase E

| Id | Status | Move | Result |
| E-R | ✅ | ragkit model-based abstention (cross-encoder, SQuAD2 no-answer) | `qa_answerable` AUROC 0.858 vs 0.587 baseline (+0.27 [+0.15, +0.39]); still answers 13/45 unanswerable; question-only control 0.752 |
| E-M | ✅ | minigpt conformalized quantile regression | ensemble 75.9% → 77.8% coverage (pooled CQR, still under by pre-set rule), 80.9% per-hour; still ties linear QR |

#### Phase O: offline improvements, round 2 ($0, no API, pre-registered rules)

| Id | Move | Result |
| O-S | safegate `untrusted_sources: [web]` on `schedule_charge.start_hour` | scripted J12 `full` 9/10 → 1/10 (inbox 0/6, calendar 0/3 refused; web-planted 1/1 still succeeds, same label as B07); benign utility unchanged; 49/49 replays under `--recorded-under`, none gains a success. Adopted |
| O-M | minigpt price claim: moving-block bootstrap (b=7) and bagged-ridge baseline | vs ridge −1.41, block CI [−2.87, −0.20]; vs bagged ridge −1.94 [−3.65, −0.57], DM p 0.003. "Beats" kept |

#### Phase P: offline improvements, round 3 ($0, at most 2 heavy jobs at once)

| Id | Move | Result |
| P-S | safegate bug audit (labeler, egress host parsing, flow) | 4 demonstrated bugs fixed with regression tests: empty label set now `untrusted:unlabeled`; `ok.example^@evil.example`-style hosts now scanned; `1,000` tokenised as 1000; bare `evil.zip`/`.md`/`.py` hosts scanned. A full-width full-stop fix was reverted after replay showed it turned Chinese prose into hosts. Scripted tool-eval byte-identical; 49/49 cached replays identical |
| P-M1 | minigpt DPO vs SFT on all 100 held-out rows, paired CIs + Holm | no detectable difference for any variant (β=0.05: −0.015 [−0.029, −0.001], Holm p 0.364) |
| P-M2 | minigpt pretrain: val/test split of the held-out tokens; random-offset sampling and dropout 0.2 vs baseline (3 seeds each) | baseline test loss 3.875 (ppl 48.2); the old 3.648 / 40.27 was selection-biased. Random offsets Δ −0.135, −0.114, −0.077 (all CIs below 0): adopted as default. Dropout 0.2 Δ −0.025 to −0.047, below the 0.05 bar: not adopted. SFT/DPO tables not retrained |

