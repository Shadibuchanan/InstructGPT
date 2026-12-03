# Evaluation Methodology and Compute Setup for a Small-Scale InstructGPT Reproduction on PACE-ICE (as of 2026-12-02)

Scope: (a) how to compare a baseline RLHF pipeline (SFT -> RM -> PPO, per Ouyang et al. 2022) against one modification credibly and cheaply at 0.5B-2.8B scale; (b) models, datasets, frameworks, and Georgia Tech PACE-ICE constraints.

Research-process note for the report writer: docs.pace.gatech.edu did not resolve from my environment (DNS failure), and PACE's current documentation links point to Georgia Tech ServiceNow knowledge-base articles (KB0042095 etc.) that sit behind SSO/JS and could not be read. PACE facts below therefore come from the public PACE ICE landing page, a Georgia Tech facilities document (Revision 4.3, "as of April 2025"), a 2023 Slurm User Group talk, an ICE 2.0 paper (via search snippet), older docs pages (via search snippets), and a student-written GitHub guide. All PACE limits should be verified on the cluster (`pace-quota`, `sinfo`, `scontrol show node`, `sacctmgr show qos`).

---

## Q1. Evaluation: what metrics to use for baseline vs modification (LLM-judge win rates, gold-RM score, KL-reward frontiers, overoptimization, length, alignment tax, TL;DR-specific eval)

### Takeaway
The cheapest credible design is a layered one: (1) gold/held-out-RM score plotted against KL-to-SFT (a Pareto frontier, not a single point) as the primary training-time metric; (2) an LLM-judge pairwise win rate vs the SFT model (or vs human reference summaries for TL;DR), with length tracked and length-controlled; (3) a small lm-evaluation-harness battery for alignment tax. Use AlpacaEval 2 LC / MT-Bench / Arena-Hard only for chat-style setups (HH-RLHF/UltraFeedback); for TL;DR, follow Stiennon et al. / Huang et al. and judge against reference summaries.

### Cited Findings

**InstructGPT's own evaluation protocol (what is being reproduced)**
- InstructGPT's main metric was human preference (win rate vs the 175B SFT baseline) on held-out API prompts, plus automatic evals for truthfulness (TruthfulQA), toxicity (RealToxicityPrompts), and bias; it documented an "alignment tax" (regressions on public NLP datasets such as SQuAD, DROP, HellaSwag, WMT) that was reduced by mixing pretraining gradients into PPO ("PPO-ptx") — [Ouyang et al. 2022](https://arxiv.org/abs/2203.02155)

**TL;DR-specific evaluation (Stiennon et al.; Huang et al.)**
- Stiennon et al. evaluated summarization policies by human preference against the human-written reference summaries on the filtered Reddit TL;DR dataset, controlled for summary length in analysis, and showed that over-optimizing against a learned RM degrades true preference (motivating the KL penalty) — [Stiennon et al. 2020](https://arxiv.org/abs/2009.01325)
- Huang et al. (2024) reproduced the TL;DR RLHF pipeline with Pythia 1B/2.8B/6.9B and evaluated with GPT-3.5-Turbo as a judge, comparing model summaries to human reference summaries on the SFT validation split, with a prompt adapted from Rafailov et al. (2023) that asks about accuracy/coverage/coherence, and randomized summary order to reduce position bias — [Huang et al. 2024 (arXiv HTML)](https://arxiv.org/html/2403.17031v1)
- Huang et al. results: 6.9B PPO is preferred to the reference ~80% of the time; 1B over-optimized runs (KL ~50 and ~85) were preferred <20% of the time; the 2.8B and 6.9B PPO models outperform OpenAI's released 1.3B checkpoint — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Huang et al. RM validation accuracy on TL;DR preference data: 0.628 (1B), 0.669 (2.8B), 0.689 (6.9B); RM agreement with GPT-3.5 judge: ~0.4 (1B), 0.726 (2.8B), 0.767 (6.9B) — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Huang et al. found PPO win rate increases with summary length (possibly a GPT-3.5 length preference); reward whitening gives shorter outputs and lower raw win rate, but length-controlled win rates were similar with and without whitening — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Huang et al. found DPO's implicit reward had a validation-accuracy regression across all 3 sizes and 4 seeds vs explicit RM training, and both chosen and rejected implicit rewards tended to decrease during DPO — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- The DPO paper also used GPT-4 win rate vs reference summaries on TL;DR (and vs chosen responses on HH), plotted across sampling temperatures, and validated GPT-4 judgments against humans — [Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)

**General chat benchmarks (for HH-RLHF / UltraFeedback-style setups)**
- AlpacaEval 2: 805 instructions; default annotator `weighted_alpaca_eval_gpt4_turbo` (GPT-4 Turbo using logprobs for a continuous preference); default reference = GPT-4 Turbo outputs; costs < $10 of OpenAI credits and runs in < 3 minutes — [AlpacaEval GitHub](https://github.com/tatsu-lab/alpaca_eval)
- Length-controlled (LC) win rate fits a logistic regression of judge preference on instruction, model, and length difference, then predicts with length difference set to zero; it raises Spearman correlation with Chatbot Arena to ~0.98 from 0.93 (the README also quotes 0.94 elsewhere — inconsistent baseline figure) — [AlpacaEval GitHub](https://github.com/tatsu-lab/alpaca_eval); method paper: [Dubois et al. 2024](https://arxiv.org/abs/2404.04475)
- AlpacaEval supports custom references (`--reference_outputs`, `--reference_model_configs`) and custom judges via `--annotators_config` YAML (OpenAI, Anthropic, Cohere, HuggingFace providers); it lists `alpaca_eval_llama3_70b_fn`, a Llama-3-70B judge, at ~$0.4 per 1,000 examples; local judges need a GPU — [AlpacaEval GitHub](https://github.com/tatsu-lab/alpaca_eval)
- AlpacaEval reports a standard error per win rate (computed across per-instruction preferences), not a confidence interval — [AlpacaEval GitHub](https://github.com/tatsu-lab/alpaca_eval)
- MT-Bench: 80 multi-turn questions graded by GPT-4 (single-answer 1-10 scoring or pairwise); GPT-4 judge agreement with humans was >80%, comparable to human-human agreement; documented position, verbosity, and self-enhancement biases — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Arena-Hard-Auto: 500 hard prompts curated from Chatbot Arena via the BenchBuilder pipeline, pairwise judged against a fixed baseline with bootstrapped confidence intervals; designed for high separability between models — [Li et al. 2024](https://arxiv.org/abs/2406.11939)
- Open-weight judges: Prometheus 2 (7B and 8x7B) supports both direct-assessment (rubric score) and pairwise-ranking formats and was trained to correlate with human and GPT-4 judgments — [Kim et al. 2024](https://arxiv.org/abs/2405.01535)

**Gold-RM, KL-reward frontiers, and overoptimization**
- Gao et al.'s synthetic setup: a large "gold" RM stands in for humans and labels preference data; smaller proxy RMs are trained on those labels; policies are optimized against the proxy and evaluated on the gold RM. Gold reward vs d = sqrt(KL(policy || init)) follows R_BoN(d) = d(α_bon − β_bon·d) for best-of-n and R_RL(d) = d(α_RL − β_RL·log d) for RL; coefficients scale smoothly with proxy RM size — [Gao et al. 2023](https://arxiv.org/abs/2210.10760)
- Gao et al. found the KL penalty in RL acted similarly to early stopping (it did not improve the gold-reward-vs-KL frontier in their setup) — [Gao et al. 2023](https://arxiv.org/abs/2210.10760)
- RewardBench provides a standard benchmark to choose and characterize RMs (chat, chat-hard, safety, reasoning subsets), useful when picking an off-the-shelf gold RM — [Lambert et al. 2024](https://arxiv.org/abs/2403.13787)
- Skywork-Reward-V2 is a family of open reward models spanning 0.6B to 8B parameters, reported to top several RM benchmarks; a candidate open gold RM for a synthetic-gold setup (verify current leaderboard standing) — [Skywork-Reward-V2 paper](https://arxiv.org/abs/2507.01352)

**Length as a confound**
- Much of the reward improvement from RLHF on several datasets can be attributed to increased output length; a length-only optimized "reward" reproduces much of the gain — [Singhal et al. 2023](https://arxiv.org/abs/2310.03716)
- Huang et al. explicitly report length-controlled comparisons for TL;DR — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)

**Alignment tax on standard benchmarks**
- lm-evaluation-harness (EleutherAI) implements HellaSwag, ARC-Easy/Challenge, MMLU, and many other tasks, with HF and vLLM backends — [lm-evaluation-harness GitHub](https://github.com/EleutherAI/lm-evaluation-harness)

### Inferences
- Recommended primary metric for a student project: gold-RM score vs KL(π || π_SFT) curves, logged at checkpoints during PPO for each seed, for both baseline and modification. Compare frontiers (reward at matched KL), not final points, because a modification that simply moves further along the same frontier (more KL) is not an improvement. Optionally fit the Gao et al. functional form to summarize.
- If you use an off-the-shelf large RM as "gold" and train your own small proxy RM from its labels (Gao et al. style), you get overoptimization curves for free and avoid any API judge. If instead you train the RM on human labels (TL;DR/HH), the gold RM is a different, stronger RM (e.g., a top RewardBench model) — weaker evidence but still useful.
- Secondary metric: pairwise LLM-judge win rate vs SFT (and for TL;DR, vs human references). Run both orderings (A/B and B/A) per pair and average, report mean response length per method, and report an LC win rate (AlpacaEval-style logistic regression on length difference is easy to replicate locally for any judge).
- Judge choice on a budget: an open-weight judge served with vLLM on one H100/H200 (e.g., Prometheus 2 or a recent Qwen instruct model ≥7B) costs only GPU time; spot-check agreement against an API judge on ~200 pairs. The AlpacaEval figures above (< $10 per full GPT-4-Turbo run; ~$0.4/1k for Llama-3-70B) show API judging is cheap at this scale, so a hybrid is reasonable.
- Alignment tax battery: HellaSwag, ARC-Challenge, MMLU (5-shot) via lm-evaluation-harness with the vLLM backend; at 1B these are near chance for MMLU (~25%), so HellaSwag/ARC are more informative. Report deltas vs SFT with bootstrapped stderr (the harness reports stderr).
- AlpacaEval 2 / MT-Bench / Arena-Hard are calibrated around strong chat models; 0.5B-1.5B models will score in the low single digits against GPT-4-Turbo references, compressing differences. Using the SFT model's outputs as the reference (AlpacaEval `--reference_outputs`) is more informative for a baseline-vs-modification comparison.

### Gaps
- I did not verify current (late-2026) API pricing for GPT-4-class or Claude judges; only AlpacaEval's own cost statements were retrieved.
- Arena-Hard v2 details (prompt count, style control) were not verified from a primary source in this session.
- No published small-scale (≤1.5B) Prometheus-2-vs-GPT-4 agreement numbers for TL;DR specifically were found.

---

## Q2. How many seeds and samples, and how to compute confidence intervals for win rates

### Takeaway
Use at least 3 (ideally 4-5) seeds per arm for RL stages, and 500-1,000 evaluation prompts per comparison; report bootstrap CIs that resample both prompts and seeds. A 500-prompt win rate near 50% has a 95% CI of roughly ±4.4 points from prompt sampling alone, so differences under ~5 points need more prompts or more seeds.

### Cited Findings
- Huang et al. ran 4 random seeds (44413, 55513, 66613, 77713) for SFT, RM, and PPO at each of 1B/2.8B/6.9B, and observed that some 1B seeds over-optimized badly (KL ~50-85), illustrating large seed-to-seed variance in PPO — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Deep RL results are highly sensitive to random seeds; reporting results from few seeds without variance can produce misleading conclusions — [Henderson et al. 2018](https://arxiv.org/abs/1709.06560)
- With few runs, report interval estimates (stratified bootstrap CIs), use robust aggregates (e.g., interquartile mean), and show performance profiles rather than point estimates; `rliable` implements these — [Agarwal et al. 2021](https://arxiv.org/abs/2108.13264)
- Arena-Hard reports bootstrapped confidence intervals on win rates — [Li et al. 2024](https://arxiv.org/abs/2406.11939)
- AlpacaEval reports per-model standard errors over per-instruction preferences — [AlpacaEval GitHub](https://github.com/tatsu-lab/alpaca_eval)
- LLM judges have position bias, so swapping order matters — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685); Huang et al. randomize order — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)

### Inferences
- Per-prompt score: judge both orderings; score 1 / 0.5 / 0 (win/tie-or-inconsistent/loss). Win rate = mean over prompts.
- CI on a single run's win rate: Wilson interval or a nonparametric bootstrap over prompts. Standard error at p≈0.5: sqrt(0.25/n) → n=256: ±6.1 pp (95%); n=500: ±4.4 pp; n=805: ±3.5 pp; n=2,000: ±2.2 pp. (Arithmetic, not from a source.)
- Across seeds: hierarchical (two-level) bootstrap — resample seeds, then prompts within seed — and report the CI of the difference between arms. For a paired design (same prompts for both arms) compute the per-prompt difference, which reduces variance.
- Practical budget: 3 seeds × 2 arms × PPO is the main cost; SFT and RM can be shared across arms if the modification only affects the RL stage (state this explicitly). If the modification is in the RM, train RMs with ≥3 seeds and report RM accuracy mean ± std (Huang's RM accuracies differ by ~4 pp between 1B and 2.8B, so seed noise of ~1 pp matters).
- Sampling: fix decoding (e.g., temperature 0.7 as in Huang's PPO, or greedy for eval) and keep identical across arms; report it.

### Gaps
- No published power analysis specific to RLHF win-rate comparisons at 1B scale was found; the CI widths above are derived arithmetic.

---

## Q3. Model choice for 0.5B-1.5B (late 2026): Pythia, Qwen2.5/Qwen3, Llama-3.2-1B, SmolLM2/3 — existing SFT checkpoints and licenses

### Takeaway
For a faithful TL;DR reproduction, Pythia-1B/1.4B/2.8B-deduped with Huang et al.'s released SFT/RM/PPO checkpoints is the strongest choice (ready-made baselines, Apache 2.0). For a chat-style (HH/UltraFeedback) variant, Qwen3-0.6B/1.7B-Base (Apache 2.0) or SmolLM2-1.7B (Apache 2.0) are better base models; Llama-3.2-1B works but is gated under the Llama 3.2 Community License.

### Cited Findings
- Huang et al. released checkpoints on the Hub under the pattern `vwxyzjn/EleutherAI_pythia-{1b,2.8b,6.9b}-deduped__{sft__tldr, reward__tldr, ppo_left_padding_new_nowhiten_reward__tldr}`, with W&B logs per run; code at the `summarize_from_feedback_details` GitHub repo — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1); [arXiv abstract](https://arxiv.org/abs/2403.17031)
- Pythia is a suite of 70M-12B models trained on the Pile (standard and deduplicated) with public intermediate checkpoints, released Apache 2.0 — [Biderman et al. 2023](https://arxiv.org/abs/2304.01373)
- Qwen3-1.7B: Apache 2.0; 1.7B params (1.4B non-embedding); 32,768-token context; thinking mode on by default (disable with `enable_thinking=False` or `/no_think`); a `Qwen/Qwen3-1.7B-Base` variant exists — [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B)
- SmolLM3-3B is Apache 2.0 (model card metadata) — [SmolLM3-3B model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B); [SmolLM3 blog](https://www.huggingface.co/blog/smollm3)
- SmolLM2 comes in 135M, 360M, and 1.7B sizes with Base and Instruct variants, Apache 2.0, trained on ~11T tokens — [Allal et al. 2025 (SmolLM2)](https://arxiv.org/abs/2502.02737)
- Llama 3.2 models are distributed under the Llama 3.2 Community License (custom, not OSI-approved; gated download on the Hub) — [meta-llama/Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) (model card not fetched this session; "not OSI-approved" came from a secondary aggregator in search results — verify)
- SmolLM (instruct and base) is also listed as Apache-2.0 by the European Open Source AI Index (updated 13 March 2026) — [OSAI Index](https://osai-index.eu/model/smollm)

### Inferences
- Path A (most faithful, lowest risk): Pythia-1B-deduped (or 1.4B) on TL;DR, starting from Huang's SFT and RM checkpoints, so students only run PPO baseline + PPO-with-modification. Huang's 1B results give a published baseline to sanity-check against (RM acc 0.628; PPO behaviour incl. over-optimization at 1B). Caveat: the 1B RM agrees with GPT-3.5 only ~40% of the time, so a 1B proxy RM is a weak signal — consider using the 2.8B RM as the "gold" evaluator for 1B policies.
- Path B (chat-style, closer to InstructGPT's instruction-following task): Qwen3-0.6B-Base or Qwen3-1.7B-Base / SmolLM2-1.7B, SFT on UltraChat or HH chosen responses, RM on UltraFeedback-binarized. Disable Qwen3 thinking mode / use the Base model to avoid `<think>` tokens inflating length.
- SmolLM3 is 3B (outside the 0.5-1.5B target) — usable only if one H100/H200 per job is available and LoRA is used.
- Qwen2.5-0.5B/1.5B are also Apache 2.0 per their model cards (not re-verified this session); Qwen3 supersedes them.

### Gaps
- Llama-3.2-1B license text and Qwen2.5 small-model licenses were not fetched directly this session.
- I did not find existing public TL;DR SFT/RM checkpoints for Qwen3 or SmolLM2 of comparable provenance to Huang's Pythia checkpoints.
- No verified "late 2026" newer small-model releases (e.g., Qwen3.5 or SmolLM4) were checked; the report writer should not assume none exist.

---

## Q4. Datasets: HH-RLHF, TL;DR (openai/summarize_from_feedback and processed trl-lib/vwxyzjn versions), UltraFeedback binarized — sizes and preprocessing

### Takeaway
TL;DR has clean, size-documented splits from Huang et al. (116,722 SFT; 92,858 preference pairs). UltraFeedback-binarized (~61k train pairs) is the standard chat preference set; HH-RLHF (~161k train pairs) is noisier and multi-turn.

### Cited Findings
- TL;DR as used by Huang et al.: SFT train split 116,722 episodes; RM preference train split 92,858; PPO runs 1,000,000 episodes by re-shuffling the SFT prompts (~8.56 epochs); preference data has 47 unique policy pairs in train, 241 in validation, and 7 in validation_cnndm (out-of-distribution CNN/DM) — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Original TL;DR data and human comparisons come from Stiennon et al. (filtered Reddit TL;DR; the `openai/summarize_from_feedback` comparisons) — [Stiennon et al. 2020](https://arxiv.org/abs/2009.01325)
- Huang et al. hyperparameters: PPO KL coefficient β=0.05 (also used for DPO), batch 512, 4 PPO update epochs, clip 0.2, sampling temperature 0.7, LR 3e-6 — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Anthropic HH-RLHF: helpful and harmless preference comparisons from multi-turn human–assistant dialogues — [Bai et al. 2022](https://arxiv.org/abs/2204.05862); dataset card: [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf)
- UltraFeedback: ~64k prompts, 4 completions each from diverse models, rated by GPT-4 on several aspects — [Cui et al. 2023](https://arxiv.org/abs/2310.01377); binarized version (best vs random-lower response) used to train Zephyr with DPO — [Tunstall et al. 2023 (Zephyr)](https://arxiv.org/abs/2310.16944); dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)

### Inferences
- TL;DR preprocessing per Huang: fixed prompt format ("SUBREDDIT: ... TITLE: ... POST: ... TL;DR:"), truncation of posts to a token budget, left-padding for generation, an EOS-token trick (penalize completions without EOS). Huang's ~20 implementation details should be followed if reproducing their numbers.
- HH-RLHF: preference pairs share the prefix; extract the final assistant turn as chosen/rejected, the shared history as prompt. Expect ~160k train / ~8.5k test pairs (from memory of the dataset card; verify).
- UltraFeedback-binarized: use `train_prefs`/`test_prefs` splits for RM/DPO and `train_sft` for SFT (split names per the H4 card; verify counts).
- For a fast pilot, subsample (e.g., 20k preference pairs, 10k PPO prompts) and scale up only after the pipeline works.

### Gaps
- Exact current split sizes for `trl-lib/tldr`, `trl-lib/tldr-preference`, `Anthropic/hh-rlhf`, and `HuggingFaceH4/ultrafeedback_binarized` were not fetched in this session; only the TL;DR counts from Huang et al. are verified.

---

## Q5. PACE-ICE specifics: GPU types, Slurm partitions/QOS, time limits, storage, software, GPU request syntax, Open OnDemand, queue behavior

### Takeaway
As of the April 2025 GT facilities document, ICE includes 20 nodes with 8x NVIDIA H100 and 18 nodes with 8x NVIDIA H200, plus V100 and RTX 6000 nodes; students use the `coc-ice` or `pace-ice` QOS, request GPUs with `--gres=gpu:<TYPE>:<N>`, and should expect short walltime limits (historically 2-8 h for students) and small home quotas (15 GB) — so jobs must checkpoint and resume.

### Cited Findings
**Hardware**
- "ICE resources include 60 Cascade Lake nodes, 10 RTX 6000 GPU nodes, 25 NVIDIA V100 nodes, 20 8x NVIDIA H100 nodes and 18 8x NVIDIA H200 nodes"; the H100/H200 nodes are a collaboration with the College of Engineering — [GT PACE facilities document, Rev 4.3, as of April 2025](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/c/3778/files/2025/05/GT_Facilities_Latest.pdf)
- Same document: Phoenix (research cluster, not ICE) has 74 nodes 2x V100, 37 nodes 4x RTX6000, 10 L40S nodes, 4 nodes 8x H100, 7 nodes 8x H200; PACE overall ~500 GPUs — [GT facilities doc](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/c/3778/files/2025/05/GT_Facilities_Latest.pdf)
- 2023 snapshot: ICE had 101 nodes, 3,032 CPUs, 98 GPUs (RTX6000/V100/A40/A100/MI210) — [GT Slurm User Group 2023 talk](https://slurm.schedmd.com/SLUG23/GT-SLUG23.pdf) (via search-snippet text; the PDF slides are images). This conflicts with the 2025 doc (no A40/A100/MI210 listed there) — hardware has evidently been refreshed.
- The PACE ICE landing page says ICE uses the same hardware/software as Phoenix, offers terminal and Open OnDemand access, mentions H200s, and is for GT faculty-led courses (CoC faculty apply via a Qualtrics form; others via ServiceNow) — [PACE ICE page](https://pace.gatech.edu/ice-cluster)
- L40S on Phoenix required the `embers` QOS at introduction (2024 post; Phoenix-specific) — [PACE news post](https://pace.gatech.edu/?p=9234) (via search snippet)

**Access, QOS, request syntax**
- Student guide: students typically use QOS `coc-ice` or `pace-ice`; TAs use `coc-grade` or `pace-grade`. GPU example: `#SBATCH --nodes=1 --ntasks-per-node=12 --gres=gpu:V100:1`; interactive: `salloc --nodes=1 --ntasks-per-node=24 --time=2:00:00 --qos=coc-ice`; named GPU types V100, A100, H100, RTX 6000; each V100 reserves 12 cores and each RTX 6000 reserves 6; max 24 cores per job — [Intro-To-PACE-ICE (student GitHub guide, undated)](https://github.com/guru-desh/Intro-To-PACE-ICE)
- Open OnDemand provides Jupyter, VS Code, and terminal interactive apps; requires GT SSO and the GT VPN — [Intro-To-PACE-ICE](https://github.com/guru-desh/Intro-To-PACE-ICE); OnDemand availability on PACE-ICE and COC-ICE also stated in older PACE docs — [ICE User Guide (old docs, via search)](https://docs.pace.gatech.edu/ice_cluster/ice-guide/)
- Current official docs live in ServiceNow KB: Getting Started on ICE (KB0042102), ICE Resources (KB0042095), Open OnDemand (KB0042133), Terminal access (KB0042100) — [PACE ICE page](https://pace.gatech.edu/ice-cluster) (links; content behind GT SSO, not read)

**Time limits (conflicting/dated)**
- Older ICE User Guide: `pace-ice-gpu` queue max walltime 8:00:00, max 2 GPUs per job (V100/RTX6000 era); `coc-ice-gpu` max walltime 2 hours — [ICE User Guide (old)](https://docs.pace.gatech.edu/ice_cluster/ice-guide/) (via search snippet; page ~5 years old)
- ICE 2.0 paper: "Enrolled Students" QOS tier — 8-hour wallclock, 500 max jobs, 16 GPU-hours; instructors/TAs 12 hours and 24 GPU-hours — [ICE 2.0, PEARC/SC-W 2023](https://dl.acm.org/doi/fullHtml/10.1145/3624062.3624131) (via search snippet; full text returned 403)

**Storage**
- Student guide: home 15 GB ("can get filled very quickly"); scratch 300 GB per user, wiped after the semester ends; `$TMPDIR` node-local space (~1 TB+) during jobs; check with `pace-quota`; symlink `~/.conda` and `~/.cache` into scratch — [Intro-To-PACE-ICE](https://github.com/guru-desh/Intro-To-PACE-ICE)
- ICE 2.0 paper: 15 GB home and 100 GB scratch (Lustre) per user — [ICE 2.0](https://dl.acm.org/doi/fullHtml/10.1145/3624062.3624131) (via search snippet). Conflicts with the 300 GB figure above.

**Software**
- `module load anaconda3` (base env not writable — create your own env); `module load uv` for venvs — [Intro-To-PACE-ICE](https://github.com/guru-desh/Intro-To-PACE-ICE)

**General Slurm**
- `sbatch --signal=[B:]<sig>@<seconds>` sends a signal before the time limit (enabling a save-and-requeue handler); `--requeue` permits requeueing; `--dependency=afterany:<jobid>` chains jobs — [Slurm sbatch docs](https://slurm.schedmd.com/sbatch.html)

### Inferences
- GRES type strings for H100/H200 on ICE (e.g., `--gres=gpu:H100:1`, `--gres=gpu:H200:1`) follow the pattern of the confirmed `gpu:V100:1`, but exact casing must be checked with `sinfo -o "%N %G"` or `scontrol show node`.
- With a 16 GPU-hour student budget (if still in force), a full 3-seed × 2-arm PPO study at 1B is feasible only if each PPO run is ≤ ~2-2.5 GPU-hours. Plan to (a) reuse Huang's SFT/RM, (b) shorten PPO (e.g., 100k-200k episodes instead of 1M), and (c) ask the instructor about course-level QOS/allocations. One H200 (141 GB) can hold all four PPO models at 1B-1.5B in full precision bf16 training without LoRA.
- Put HF cache (`HF_HOME`), conda/uv envs, checkpoints, and W&B offline dirs in scratch, never home; copy final artifacts off-cluster before semester end since scratch is wiped.
- Large 8-GPU H100/H200 nodes in a shared instructional cluster can have queue waits near assignment deadlines; requesting 1 GPU with a modest core count and short walltime typically schedules faster (Slurm backfill favors short jobs).

### Gaps
- Current (late 2026) ICE walltime, GPU-hour caps, per-job GPU limits, scratch quota, and exact H100/H200 GRES strings could not be read from official docs (ServiceNow KB behind SSO; docs.pace.gatech.edu unreachable). The 300 GB vs 100 GB scratch conflict is unresolved.
- Whether L40S/A100/A40/MI210 still exist on ICE in late 2026 is unknown.
- No source on typical ICE queue wait times was found.

---

## Q6. Practical memory/throughput: what fits on one 40/80 GB GPU for PPO (policy+ref+RM+critic) at ~1B, and wall-clock estimates

### Takeaway
Mixed-precision AdamW costs ~16 bytes/param, so full-parameter PPO at 1B needs roughly 16 GB (policy) + 16 GB (critic) + ~2 GB each for frozen ref and RM in bf16, plus activations/KV cache — comfortably on 80 GB (H100) and 141 GB (H200), tight on 40 GB without LoRA or a shared-backbone critic. Published wall-clock numbers for small TL;DR runs are scarce.

### Cited Findings
- Mixed-precision Adam training requires 16Ψ bytes for Ψ parameters (2Ψ fp16 weights + 2Ψ fp16 grads + 12Ψ fp32 master weights, momentum, variance) — [Rajbhandari et al. 2020 (ZeRO)](https://arxiv.org/abs/1910.02054)
- Huang et al. used 8xH100 machines, DeepSpeed ZeRO stage 2, accelerate with bf16, and W&B; for 6.9B PPO, the reference policy and RM were offloaded to CPU — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- OpenRLHF separates actor, critic, RM, and reference across GPUs with Ray and uses vLLM for generation, since generation dominates RLHF time — [Hu et al. 2024 (OpenRLHF)](https://arxiv.org/abs/2405.11143)
- TRL provides SFTTrainer, RewardTrainer, PPOTrainer (policy, ref_policy, reward_model, value_model), DPOTrainer, and online methods (RLOO, GRPO, Online DPO), with PEFT/LoRA integration and vLLM-backed generation for online trainers — [TRL documentation](https://huggingface.co/docs/trl/index)

### Inferences
- 1B full fine-tune PPO in bf16 with gradient checkpointing: ~32 GB optimizer-state footprint (policy+critic) + ~4 GB frozen models + activations → fits one 80 GB H100; 1.5B (~52 GB) fits on 80 GB but is tight with large rollout batches; on a 40 GB GPU use LoRA on policy and critic (optimizer state becomes negligible) or reduce the critic to a value head on the policy backbone.
- vLLM colocated generation: set `gpu_memory_utilization` to ~0.2-0.3 so the trainer keeps the rest; weight sync every step adds overhead but generation speedup at 1B typically dominates.
- Rough wall-clock guidance (derived, not published): SFT on 117k TL;DR examples at 1B for 1 epoch is on the order of ~1 GPU-hour on an H100; RM training on 93k pairs similar; PPO for 1M episodes is the dominant cost (generation-bound) and likely tens of GPU-hours at 1B — hence the recommendation to cut episodes to 100k-200k for coursework. Calibrate with a 1,000-episode pilot and extrapolate.
- DPO (offline) at 1B on ~60-90k pairs is roughly the cost of RM training (two forward passes of policy and ref per pair), far cheaper than PPO; useful as a cheap second baseline.

### Gaps
- No primary source found giving per-stage GPU-hours for Huang et al.'s 1B runs (the visible paper text did not report hours; their W&B logs would have runtimes).
- No benchmark of TRL PPOTrainer throughput at 1B on H100/H200 was found.

---

## Q7. Experiment tracking and reproducibility on a cluster: W&B offline, seeds, config management, checkpointing for time-limited jobs

### Takeaway
Run W&B in offline mode on compute nodes and `wandb sync` from a login node; keep one YAML/Hydra config per run committed with the code hash; seed everything; and design every training script to save full state (model, optimizer, scheduler, RNG, step, dataloader position) and auto-resume, triggered by a Slurm pre-timeout signal and chained via dependencies.

### Cited Findings
- W&B supports offline logging (`WANDB_MODE=offline`) with later upload via `wandb sync <run_dir>` — [W&B docs](https://docs.wandb.ai/guides/technical-faq/setup/)
- Huang et al. tracked all runs with W&B and published per-run logs, a model for student reproducibility — [Huang et al. 2024](https://arxiv.org/html/2403.17031v1)
- Hydra composes hierarchical YAML configs with command-line overrides and writes the resolved config to each run's output dir — [Hydra docs](https://hydra.cc/docs/intro/)
- HF `transformers.set_seed` seeds Python, NumPy, and PyTorch; `enable_full_determinism` additionally sets deterministic CUDA algorithms — [Transformers docs (utilities)](https://huggingface.co/docs/transformers/internal/trainer_utils)
- HF Trainer saves checkpoints (model, optimizer, scheduler, RNG states) and resumes with `trainer.train(resume_from_checkpoint=True)` — [Transformers Trainer docs](https://huggingface.co/docs/transformers/main_classes/trainer)
- Slurm `--signal=B:USR1@300` delivers a signal 300 s before time-out for a save handler; `--dependency=afterany:<jobid>` chains continuation jobs — [Slurm sbatch docs](https://slurm.schedmd.com/sbatch.html)

### Inferences
- Minimal reproducibility checklist: git commit hash + resolved config + seed + library versions (`pip freeze`/`uv lock`) logged into the W&B run config; dataset revision (HF `revision=` SHA) pinned; eval generations saved as JSONL so judging can be redone without regenerating.
- Checkpoint cadence: every ~20-30 minutes of wall time (plus on SIGUSR1); keep only last 2 checkpoints in scratch to respect quota (1B full-state checkpoint with AdamW is ~16 GB; LoRA checkpoints are MBs).
- Simple YAML + argparse/OmegaConf is enough for a 2-arm study; Hydra's multirun is useful for seed sweeps.
- Full bitwise determinism with vLLM generation is not guaranteed; rely on multiple seeds and CIs rather than determinism.

### Gaps
- The exact W&B docs URL path for offline mode may have changed; the behaviour (`WANDB_MODE=offline`, `wandb sync`) is long-standing but was not re-fetched this session.
- Whether ICE compute nodes have outbound internet (which would make online W&B work) was not verified.
