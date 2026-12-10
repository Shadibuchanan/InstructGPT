# Strip PPO's critic, then harden the reward

The best-supported improvements a student team can test against a small InstructGPT pipeline are not new losses. They come from changing two other things: **how the policy samples during optimization** and **how much the policy can exploit a weak reward model**. Three changes have direct prior evidence on the TL;DR and HH-RLHF testbeds the team will use. First, critic-free REINFORCE-style RL (RLOO) beat PPO by 10 or more GPT-4 win-rate points on both datasets in a 6.9B Pythia study ([Ahmadian et al.](https://arxiv.org/html/2402.14740)). Second, sampling on-policy, not the RL machinery, explains most of PPO's advantage over offline DPO ([Tang et al.](https://arxiv.org/abs/2405.08448)). Third, RM ensembles and weight-averaged RMs (WARM) measurably reduce reward over-optimization in a synthetic "gold RM" setup that is cheap to copy at 1B ([Coste et al.](https://arxiv.org/abs/2310.02743); [Ramé et al.](https://arxiv.org/abs/2401.12187)). At 0.5B-2.8B the binding constraint is the reward model. Huang et al.'s 1B TL;DR RM reaches only **62.8% validation accuracy**, and some 1B PPO seeds over-optimized to KL 50-85 and produced degenerate text ([Huang et al.](https://arxiv.org/html/2403.17031)). That makes reward-side robustness and length debiasing unusually informative at this scale. The tooling has also shifted under InstructGPT reproductions. TRL v1.x keeps SFT, DPO, KTO, reward modeling, RLOO and GRPO stable, but PPOTrainer has been pushed out of the stable API ([TRL docs](https://huggingface.co/docs/trl/index); [v1.13.0 summary](https://ai-tldr.dev/releases/huggingface-trl-v1-13-0/)). A faithful PPO baseline now needs a pinned older TRL, OpenRLHF, or Huang et al.'s standalone scripts. The ranked shortlist at the end recommends the following, in order: (1) RLOO/REINFORCE++/Dr. GRPO vs PPO with a shared SFT and RM; (2) offline vs iterative vs online DPO using the baseline's RM; (3) WARM or ensemble RMs in a Gao-style gold-RM setup; (4) length-debiased RMs; and (5) AI-labeled preferences (RLAIF). Every PACE-ICE limit in the setup section comes from dated or secondary sources, and students must confirm each one on the cluster before budgeting.

A note on verification. Figures marked † come from the cited primary paper but were not re-read during this research. Spot-check them before quoting them in a write-up. Unmarked figures were read from the source during the research.

## A faithful 1B baseline means copying Huang et al.'s 20-plus details

A modification is only interpretable against a baseline that behaves like InstructGPT. The best blueprint is Huang et al.'s "The N+ Implementation Details of RLHF with PPO," an open reproduction of OpenAI's TL;DR RLHF with Pythia 1B, 2.8B and 6.9B. It identifies more than 20 implementation details, and its 2.8B and 6.9B PPO models beat OpenAI's released 1.3B checkpoint ([Huang et al.](https://arxiv.org/abs/2403.17031)). The paper's Table 7 is a ready-made baseline config. It specifies **1M episodes (about 8.56 passes over the SFT prompts), AdamW with ε=1e-5, lr 3e-6 on a linear schedule, batch 512, 4 PPO epochs per batch, policy and value clip 0.2, value coefficient 0.1, γ=1, λ=0.95, and a fixed KL coefficient β=0.05**. Generation uses temperature 0.7 with a 53-token cap ([Huang et al.](https://arxiv.org/html/2403.17031)). The details that matter most for fidelity are the following:

- dropout disabled in SFT, RM and PPO;
- value model initialized from the RM;
- generations truncated at the first EOS, with a constant score of -1 for completions that never emit EOS;
- advantage whitening.

Huang et al. say they only "suspect" OpenAI used the EOS trick, so treat it as a reconstruction. SFT runs 1 epoch over 116,722 examples and the RM 1 epoch over 92,858 pairs, both at lr 3e-6 ([Huang et al.](https://arxiv.org/html/2403.17031)). Checkpoints and W&B logs are public under `vwxyzjn/EleutherAI_pythia-{1b,2.8b,6.9b}-deduped__{sft,reward,ppo_...}__tldr`. TRL also republishes the 1B SFT and RM as `trl-lib/pythia-1b-deduped-tldr-sft` and `-rm`, so a team can skip SFT and RM training entirely ([TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer)).

The older HF/ICLR blog post "The N Implementation Details of RLHF with PPO" covers the failure points a re-implementation hits ([HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)):

- Pad with a dedicated token, never EOS, using left padding and explicit `position_ids`.
- Divide logits by the temperature when recomputing log-probs.
- Initialize the reward head from N(0, 1/sqrt(d+1)).
- Know the Adam epsilon pitfall. PyTorch and TF1 place ε differently, which in one replication produced about 6x the approxKL, 4.4x the clipfrac, and KL spikes near 17.5 on GPT-2-XL.

The same post documents Ziegler's adaptive KL controller (initial β 0.15, target 6 nats, horizon 10k), a natural alternative to Huang's fixed β ([HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)). Two InstructGPT-specific pieces are missing from the TL;DR recipe and make good ablation arms. The first is **PPO-ptx**, which mixes pretraining gradients into PPO (coefficient about 27.8†) to cut the "alignment tax" on SQuAD, DROP, HellaSwag and WMT. The second is the RM trick of putting all C(K,2) comparisons from a K=4-9 ranking into one batch element; shuffling pairs independently overfit after one epoch† ([Ouyang et al.](https://arxiv.org/abs/2203.02155)).

Expect the baseline to be brittle. Huang et al. found PPO outputs get longer and GPT-judged win rate rises with length. Some 1B runs reached KL around 50-85 and collapsed into run-on strings that the judge preferred less than 20% of the time. The 1B RM agrees with GPT-3.5 only about 40% of the time, compared with 72.6% at 2.8B ([Huang et al.](https://arxiv.org/html/2403.17031)). Two design consequences follow. Run at least 3 seeds, and consider scoring 1B policies with a larger "gold" evaluator (Huang's 2.8B or 6.9B RM, or an 8B open RM) rather than with the RM being optimized.

### Model and dataset paths

The team has two credible paths. **Path A (most faithful)** is Pythia-1B, 1.4B or 2.8B-deduped on TL;DR, using Huang's released SFT and RM checkpoints and his PPO numbers as a sanity check. Pythia is Apache-2.0 and has public intermediate checkpoints ([Biderman et al.](https://arxiv.org/abs/2304.01373)). TL;DR's short outputs keep online generation cheap. **Path B (closer to InstructGPT's instruction-following task)** is Qwen3-0.6B/1.7B-Base or SmolLM2-1.7B (both Apache-2.0) on HH-RLHF or UltraFeedback-binarized ([Qwen3-1.7B card](https://huggingface.co/Qwen/Qwen3-1.7B); [SmolLM2](https://arxiv.org/abs/2502.02737)). Use the Base checkpoints, or disable Qwen3's default thinking mode, so that `<think>` tokens do not inflate length. Llama-3.2-1B works but is gated under a custom community license ([model page](https://huggingface.co/meta-llama/Llama-3.2-1B)). HH-RLHF is multi-turn and noisy ([dataset card](https://huggingface.co/datasets/Anthropic/hh-rlhf); [Bai et al.](https://arxiv.org/abs/2204.05862)). UltraFeedback provides 4 GPT-4-rated completions per prompt, which makes K-way and binarization ablations free ([Cui et al.](https://arxiv.org/abs/2310.01377)†; [H4 binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)). No public Qwen3 or SmolLM2 TL;DR SFT/RM checkpoints of comparable provenance were found, so Path B costs an extra SFT and RM training stage.

### Framework status as of December 2026

The framework landscape changed in 2026, and the change directly affects an InstructGPT reproduction. TRL v1.0 (March 31, 2026) set the stable, semantically versioned surface to SFT, DPO, reward modeling, RLOO and GRPO, and moved newer methods into `trl.experimental` ([TRL v1.0 blog](https://huggingface.co/blog/trl-v1)). The v1.19.0 documentation lists the following ([TRL index](https://huggingface.co/docs/trl/index)):

- **Stable:** SFTTrainer, DPOTrainer, KTOTrainer, RewardTrainer, GRPOTrainer, AsyncGRPOTrainer and RLOOTrainer.
- **Experimental:** OnlineDPOTrainer, ORPOTrainer, CPOTrainer, A2PO, GMPO and a BEMA reference-model feature.

PPOTrainer was moved to `trl.experimental.ppo` in v0.26 ([TRL v0.26 PPO docs](https://huggingface.co/docs/trl/v0.26.0/en/ppo_trainer)). An aggregator summary reports that v1.13.0 (September 2026) removed PPOTrainer, PPOConfig and value-head models entirely ([ai-tldr summary](https://ai-tldr.dev/releases/huggingface-trl-v1-13-0/)); this has not been confirmed against official release notes. XPO and Nash-MD pages are absent from the v1.19.0 docs and exist only on `main` ([TRL XPO docs](https://huggingface.co/docs/trl/xpo_trainer)).

OpenRLHF (Ray, vLLM and DeepSpeed; v0.10 released April 2026) offers several advantage estimators behind one switch: PPO with a critic, REINFORCE++, REINFORCE++-baseline, GRPO, RLOO, Dr. GRPO and, since September 2026, FlashREINFORCE ([OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)). That makes it the cleanest single codebase for a PPO-vs-critic-free comparison. Its examples target 8B on 8 GPUs, so small-model configs must be written by hand. verl (HybridFlow) supports PPO, GRPO, RLOO, REINFORCE++ and DAPO with vLLM or SGLang rollouts ([verl GitHub](https://github.com/volcengine/verl)). Its late-2026 algorithm list and its DPO/KTO support were not verified during this research.

| Need | Lowest-friction option (Dec 2026) | Status caveat |
|---|---|---|
| SFT, RM, offline DPO/IPO/KTO | TRL v1.19 stable trainers | Stable API; pin the version anyway |
| Faithful PPO baseline | Huang et al.'s `summarize_from_feedback_details` scripts, a pinned pre-1.13 TRL, or OpenRLHF | TRL PPO is experimental or removed; check before relying on it |
| PPO vs RLOO/GRPO/REINFORCE++ in one codebase | OpenRLHF `--algo.advantage.estimator` | No small-model examples; verify configs |
| RLOO / GRPO variants | TRL RLOOTrainer, GRPOTrainer (`loss_type`, `scale_rewards`) | Stable |
| Online DPO | `trl.experimental.online_dpo` | Experimental; the example script was removed after v1.10 |
| ORPO / SimPO (reference-free) | `trl.experimental` ORPO/CPO trainers | Experimental |

## Direct preference methods trade the RL loop for off-policy risk

Direct preference methods replace the reward model, value model and sampling loop with a classification-style loss on a fixed preference set. DPO's reparameterization recovers the KL-regularized RLHF optimum in closed form, and the original paper reports matching or beating PPO on TL;DR and single-turn HH dialogue ([Rafailov et al.](https://arxiv.org/abs/2305.18290)). On HH with Pythia-2.8B, DPO was the only efficient method that improved over the dataset's preferred completions†. On TL;DR with a ~6B model it reached about 61% GPT-4 win rate against about 57% for PPO, and was more robust to sampling temperature† ([Rafailov et al.](https://arxiv.org/abs/2305.18290)). The argument for DPO over PPO at student scale is simplicity, stability and wall-clock time rather than feasibility. Offline DPO needs no generation. Setting `precompute_ref_log_probs=True` means only the policy has to stay in memory ([TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)). At 1B every method fits on one 80 GB GPU anyway.

### The offline family differs mainly in the link function and the pathology it patches

| Method | Core idea | Fixes which DPO weakness | Reference model? | TRL v1.19 access | Key knobs |
|---|---|---|---|---|---|
| DPO | Bradley-Terry loss on implicit reward β·log(π/π_ref) | none (baseline) | yes | `DPOTrainer`, `loss_type="sigmoid"` | β (default 0.1), lr (default 1e-6) |
| IPO | Squared loss that regresses the margin to 1/(2τ) | Overfitting when preferences are deterministic | yes | `loss_type="ipo"` | β reinterpreted as τ |
| rDPO / UDPO | Unbiased loss under label-flip rate ε | Label noise (HH is noisy) | yes | `loss_type="robust"` / `"udpo"` | `label_smoothing` = ε (UDPO paper suggests 4/9) |
| KTO | Prospect-theory value on unpaired good/bad labels | Needs no pairs | yes | `KTOTrainer` (stable) | λ_D, λ_U |
| ORPO | SFT NLL plus odds-ratio penalty, one stage | Removes the separate SFT stage and the reference | no | experimental | λ |
| SimPO | Length-normalized avg log-prob reward plus margin γ | Length exploitation, reference cost | no | experimental CPOTrainer; `sigmoid_norm` keeps a reference | β ≈ 2-10, γ/β ≈ 0.5† |
| R-DPO / LD-DPO | Length term in the margin / down-weight extra tokens | Verbosity | yes | R-DPO custom; `ld_alpha` | α |
| β-DPO | Batch-adaptive β plus filtering | Fixed β across heterogeneous data | yes | custom (~10 lines) | — |
| DPO + NLL (RPO/DPOP style) | Add NLL on the chosen response | Falling chosen likelihood | yes | `loss_type=["sigmoid","sft"]` with `loss_weights` | NLL weight |

The table draws on the TRL DPO documentation for flags and defaults ([TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)) and on the primary papers: [IPO](https://arxiv.org/abs/2310.12036), [rDPO](https://arxiv.org/abs/2403.00409), [KTO](https://arxiv.org/abs/2402.01306)†, [ORPO](https://arxiv.org/abs/2403.07691)†, [SimPO](https://arxiv.org/abs/2405.14734), [R-DPO](https://arxiv.org/abs/2403.19159)†, [β-DPO](https://arxiv.org/abs/2407.08639)†, [DPOP](https://arxiv.org/abs/2402.13228)† and [RPO](https://arxiv.org/abs/2404.19733)†. SimPO's verified claim is up to **+6.4 AlpacaEval 2 and +7.5 Arena-Hard over DPO "without substantially increasing response length"** at 7-8B ([Meng et al.](https://arxiv.org/abs/2405.14734)). KTO reports parity with or wins over DPO from 1B to 30B†, and since it is now stable in TRL, the team can run it on HH by treating chosen responses as "desirable" and rejected ones as "undesirable" ([Ethayarajh et al.](https://arxiv.org/abs/2402.01306)). The practical point is that **one TRL DPOTrainer script that sweeps `loss_type` over sigmoid, ipo, robust/udpo, sigmoid_norm and sigmoid+sft, plus an `ld_alpha` arm**, covers six method families with no new code. TRL also exposes WPO reweighting (`use_weighting`), TR-DPO reference syncing (`sync_ref_model`) and f-divergence variants as flags ([TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)).

The 2025-2026 variants are numerous but thinly validated. RePO, Uni-DPO, ξ-DPO, AdaDPO and DPO-with-penalization all report gains over DPO or SimPO, mostly on 7-8B models judged by AlpacaEval 2 ([RePO](https://arxiv.org/abs/2503.07426); [Uni-DPO](https://arxiv.org/html/2506.10054); [ξ-DPO](https://arxiv.org/html/2605.10981v2); [AdaDPO](https://arxiv.org/abs/2605.28440); [penalized DPO](https://arxiv.org/html/2606.12505)). AdaDPO's claim of beating DPO in 81% of hyperparameter combinations is notable because it concerns robustness rather than peak score. LSC-DPO (October 2026) is the most relevant new variant because it reports gains on **Anthropic-HH** specifically ([LSC-DPO](https://arxiv.org/html/2610.07592v1)). None of these has been independently replicated at 0.5-2.8B on HH or TL;DR, and the evidence here comes from search snippets rather than full papers. Treat any of them as an optional "newest variant" arm, never as the baseline.

### On-policy sampling, not the RL optimizer, explains PPO's edge

The most important result for a PPO-vs-DPO project is causal rather than algorithmic. Tang et al. ran controlled ablations and found that data coverage and quality do not convincingly explain the online-offline gap. Offline methods become *better at pairwise classification but worse at generation*. The gap persists across contrastive and non-contrastive losses and does not close with policy scale, so on-policy sampling plays a "pivotal role" ([Tang et al.](https://arxiv.org/abs/2405.08448)). OAIF samples two responses from the current policy, has an LLM annotator pick one, and applies a DPO/IPO/SLiC loss. In human evaluation it beats both offline DPO and RLHF ([Guo et al.](https://arxiv.org/abs/2402.04792)). Xu et al. (ICML 2024) find that DPO "may have fundamental limitations" and that a well-tuned PPO beats it across dialogue and code. Their PPO keys are advantage normalization, large batches and an EMA reference† ([Xu et al.](https://arxiv.org/abs/2404.10719)). Ivison et al. rank the levers as **preference data quality (up to +8%) > algorithm (PPO beats DPO by up to 2.5% on math, 1.2% general) > RM scale > extra prompts** ([Ivison et al.](https://arxiv.org/abs/2406.09279)). Noukhovitch et al. found online DPO the most robust RLHF algorithm to off-policy data. Asynchronous training reached matched performance about 40% faster for an 8B chatbot and about 70% faster for Rho-1B on GSM8K ([Noukhovitch et al.](https://arxiv.org/abs/2410.18252)).

Together these results suggest the cleanest experiment in this report. Hold the DPO loss fixed and vary only the source of pairs:

- static human pairs;
- one round of SFT samples labeled by the baseline's RM;
- 2-4 rounds of iterative DPO ([Xiong et al.](https://arxiv.org/abs/2312.11456)†; [RLHF Workflow](https://arxiv.org/abs/2405.07863)†);
- fully online DPO.

Because InstructGPT already trains an RM, the comparison between online DPO and PPO isolates "RL optimizer vs contrastive loss on on-policy pairs" under a shared reward signal. TRL has already benchmarked OnlineDPO on exactly this testbed: Pythia 1B, 2.8B and 6.9B on TL;DR with Huang's SFT and RM, lr 5e-7, β 0.1, max_new_tokens 53, and `missing_eos_penalty` 1.0. Win rate rose with model size ([TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer); [W&B report](https://wandb.ai/huggingface/trl/reports/Online-DPO-experiments-for-TL-DR-summarisation--Vmlldzo5MTczMDU0)). Reproducing those benchmarks requires a v1.10.0 checkout, because the example script was later removed. Self-play and game-theoretic methods matter less here. Self-rewarding LMs need a policy strong enough to judge itself, and the result was shown at 70B† ([Yuan et al.](https://arxiv.org/abs/2401.10020)). TRL ships SPPO only as an offline `sppo_hard` approximation ([SPPO](https://arxiv.org/abs/2405.00675)). Nash-MD and XPO have dropped out of TRL's documented API ([Nash-MD](https://arxiv.org/abs/2312.00886)†; [XPO](https://arxiv.org/abs/2405.21046)†).

### Four failure modes become measurable outcomes

DPO's failures are well characterized, and each one maps to a metric:

- **Likelihood displacement.** The likelihood of *both* chosen and rejected responses falls, and probability mass can move to semantically opposite outputs. In refusal training this cut Llama-3-8B-Instruct's refusal rate from **74.4% to 33.4%**. The cause is pairs with similar hidden embeddings (high CHES), and filtering those pairs mitigates it ([Razin et al.](https://arxiv.org/abs/2410.08847)). TRL's own docs concede that DPO widens the margin mainly by suppressing rejected responses ([TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)), and Huang et al. saw both implicit rewards fall on TL;DR at all three sizes ([Huang et al.](https://arxiv.org/html/2403.17031)). HH's harmless split makes a natural small-scale probe.
- **Length exploitation.** R-DPO shows that DPO inflates length much as PPO does ([Park et al.](https://arxiv.org/abs/2403.19159)†).
- **Over-optimization.** Direct alignment algorithms over-optimize along Gao-like curves as their KL budget grows, shown with Pythia on TL;DR ([Rafailov et al. 2024](https://arxiv.org/abs/2406.02900)†). Early stopping and β selection therefore matter even without an explicit RM.
- **Off-policy shift.** Offline pairs come from a different model, and DPO can favor out-of-distribution responses ([Xu et al.](https://arxiv.org/abs/2404.10719)†).

The minimum logging set is `logps/chosen`, `logps/rejected`, `rewards/margins`, mean response length and KL to the reference.

## Critic-free RL already beat PPO on TL;DR and HH

Dropping PPO's critic has the strongest direct evidence of any RL change on the testbeds the team will use. Back to Basics (Ahmadian et al.) treats the whole completion as one action and uses a leave-one-out baseline: each of k samples is baselined by the mean reward of the other k−1. Its GPT-4 simulated win rates are below ([Ahmadian et al.](https://arxiv.org/html/2402.14740)).

| Method | TL;DR (Pythia-6.9B) | HH (Pythia-6.9B) | HH (Llama-7B) |
|---|---|---|---|
| RLOO k=4 | **77.9** | 43.7 | **64.1** |
| RLOO k=2 | 74.2 | **47.6** | 62.2 |
| RAFT k=4 | 73.2 | 42.1 | 63.3 |
| REINFORCE w/ baseline | 70.7 | 37.9 | 55.3 |
| DPO | 66.6 | 39.0 | 61.9 |
| PPO | 67.6 | 29.2 | 32.0 |

The paper's mechanistic arguments are what make it a good student replication target. PPO clipping fired on fewer than 5% of samples, and removing it slightly helped. Reward fell monotonically as GAE λ decreased from 1.0, so the high-variance unbiased estimator worked best in this near-deterministic, trajectory-reward setting. RLOO also stayed robust as β rose to 0.25-1.0 and under Gaussian reward noise ([Ahmadian et al.](https://arxiv.org/html/2402.14740)). The strongest counterargument should be stated plainly. Back to Basics' PPO produced very short outputs (about 16.5 tokens on HH) and may be under-tuned relative to Huang's carefully engineered PPO. **A faithful Huang-style PPO baseline at 1B could close much of that 10-point gap.** That makes the replication worthwhile whichever way it lands.

The other critic-free variants differ in how they normalize advantages and where they put the KL term:

- **REINFORCE++** normalizes advantages over the global batch rather than per prompt, arguing that group-local normalization (GRPO, RLOO) is biased. It keeps PPO's clipped surrogate and a k1 KL in the reward. On Llama-3-8B with a Bradley-Terry RM it roughly tied GRPO on Chat-Arena-Hard (46.7 vs 46.8, RLOO 44.6, ReMax 45.1, no variance reported). It produced slightly shorter responses and slower KL growth than GRPO, which the authors interpret as less reward hacking ([Hu et al.](https://arxiv.org/html/2501.03262)).
- **ReMax** is REINFORCE with a greedy-response baseline (the greedy detail is †). It uses about 46% less GPU memory than PPO at 7B and removes four or more PPO hyperparameters ([Li et al.](https://arxiv.org/abs/2310.10505)).
- **GRPO** normalizes rewards within a group as (r−mean)/std and puts a k3 KL in the loss ([Shao et al.](https://arxiv.org/abs/2402.03300)).
- **Dr. GRPO** removes GRPO's length and std-normalization biases, which artificially lengthen incorrect responses ([Liu et al.](https://arxiv.org/abs/2503.20783)).
- **DAPO** adds asymmetric "clip-higher," dynamic sampling, token-level loss and overlong shaping ([DAPO](https://arxiv.org/abs/2503.14476)).
- **GSPO** moves importance ratios and clipping to the sequence level ([GSPO](https://arxiv.org/abs/2507.18071)).
- **SAPO and CISPO** replace or relax hard clipping ([TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)).
- **VAPO** keeps a critic, so it is not a memory saving ([GRPO family survey](https://fredericvan.github.io/GRPO-Family-Survey/)).

An ICLR 2026 analysis ("Tricks or Traps?") found a simple two-technique combination beats GRPO and DAPO in a unified framework ([ICLR 2026](https://iclr.cc/virtual/2026/poster/10009539)). The critical gap is that **Dr. GRPO, DAPO, GSPO, VAPO, SAPO and CISPO were all developed and evaluated on math and reasoning with verifiable rewards**. No head-to-head study was found on HH or TL;DR with a learned RM at 0.5-2.8B. Testing whether math-derived fixes transfer to RM-scored RLHF is a genuine open question that fits a course project.

| Method | Models in memory | Samples per prompt | TRL v1.19 | OpenRLHF | Main risk at small scale |
|---|---|---|---|---|---|
| PPO (InstructGPT) | policy, critic, ref, RM | 1 | experimental or removed | default estimator | Brittle; Adam-ε, padding, KL blow-ups |
| RLOO | policy, ref, RM | k≥2 | stable `RLOOTrainer` | `rloo` | Needs k samples; sample-matched comparison required |
| REINFORCE++ | policy, ref, RM | 1 (or k) | — | `reinforce`, `reinforce_baseline` | Higher variance at k=1 |
| ReMax | policy, ref, RM | 1 + greedy | — | not verified | Greedy baseline can be weak if greedy outputs are degenerate |
| GRPO / Dr. GRPO | policy, (ref), RM | G (TRL default 8) | stable, `loss_type`, `scale_rewards` | `group_norm`, Dr. GRPO | TRL defaults tuned for verifiable rewards (β=0) |
| GSPO / SAPO / CISPO | as GRPO | G | flags on GRPOTrainer | partial | Untested on RLHF tasks |

Sources: [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer); [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF).

The compute trade is real but favorable at 1B. Removing the critic frees one full trainable model, about 16 GB of weights, gradients and Adam states at 1B using the standard 16 bytes per parameter for mixed-precision Adam ([Rajbhandari et al.](https://arxiv.org/abs/1910.02054)). The cost moves into generation, since RLOO and GRPO need k samples per prompt. With vLLM colocated, generation at 1B with a 53-token cap is cheap. OpenRLHF notes that generation is about 80% of RLHF time in general ([OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)). For a fair comparison, **match the total number of generated completions, not prompts**, across PPO and the k-sample methods. Also beware the vLLM-vs-trainer log-prob mismatch. TRL now applies sequence-level masked importance sampling by default to correct it, and the gap is worth logging ([TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)).

### KL placement is a cheap, principled ablation

InstructGPT and Huang put a per-token k1 KL penalty into the reward. GRPO moved it into the loss using the k3 estimator, and TRL's GRPOTrainer now defaults to **β=0.0, which skips the reference model entirely** ([TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)). That default comes from verifiable-reward reasoning. With a learned 1B RM that is only 62.8% accurate, β=0 invites exactly the over-optimization Huang documented, so **students must set β>0 (about 0.03-0.1) for every RM-based arm**. Recent theory gives a reason to ablate placement as well. "Rethinking KL Regularization in RLHF" proves that k1-in-reward implements the correct reverse-KL gradient while k3-in-loss is a biased first-order approximation ([arXiv 2510.01555](https://arxiv.org/html/2510.01555v1)). Other analyses show that k2-in-loss gives an unbiased on-policy gradient ([arXiv 2601.10201](https://arxiv.org/pdf/2601.10201)) and that uncorrected k3 can assign unbounded weights to tokens the current policy has made unlikely ([DeepSeek-V3.2](https://arxiv.org/pdf/2512.02556)). A four-arm KL study (k1-in-reward, k3-in-loss, k2-in-loss, adaptive vs fixed β) costs nothing beyond extra runs. It should be reported as reward-vs-KL frontiers, because Gao et al. found that the KL penalty mainly acts like early stopping and does not move the frontier ([Gao et al.](https://arxiv.org/abs/2210.10760)).

## The reward model is the weakest link below 3B parameters

Every RL arm above optimizes a proxy, and at 1B that proxy is poor. That makes reward-side changes high-leverage and also easy to measure, thanks to Gao, Schulman and Hilton's synthetic "gold RM" protocol ([Gao et al.](https://arxiv.org/abs/2210.10760)). A strong fixed RM stands in for humans and deterministically labels pairs of policy rollouts. Smaller proxy RMs train on those labels, the policy optimizes the proxy, and the gold score is tracked against d = sqrt(KL(π‖π_init)). Gold reward follows **R_BoN(d) = d(α − β·d)** for best-of-n and **R_RL(d) = d(α − β·log d)** for RL, with coefficients that scale smoothly with proxy-RM size. The paper also gives practical guidance:

- Below about 2,000 comparisons, every RM stays near chance.
- Four epochs give "no change in gold score whatsoever," while 4x more data "performs substantially better."
- Larger policies gain less but peak at almost the same KL.
- The setup used 100k synthetic comparisons with a 10% holdout and 1.2B policies.

The protocol turns an unobservable question (is the policy really getting better?) into a plot, and best-of-n sweeps produce that plot without any RL at all. KL_BoN = log n − (n−1)/n is analytic.

### Ensembles and weight averaging reduce, but do not remove, hacking

Coste et al. extended Gao's setup with 25% label noise to mimic annotator disagreement. They compared worst-case optimization (min over members) and uncertainty-weighted optimization (mean minus λ·variance) against a single RM. For BoN, conservative ensembles "nearly eliminate" over-optimization and improve performance by up to 70%. For PPO, ensembles consistently reduce over-optimization, and a small KL penalty prevents it at no performance cost ([Coste et al.](https://arxiv.org/abs/2310.02743)). That study ran at Pythia-scale proxies around 44M-1.3B with a 1.4B policy†, which is nearly this project's scale. WARM fine-tunes several RMs from one initialization and averages their *weights*, which works because the fine-tunes remain linearly mode-connected. Inference cost is one RM, and on summarization an RL policy trained against WARM had a **79.4% win rate** against one trained on a single RM ([Ramé et al.](https://arxiv.org/abs/2401.12187)). Eisenstein et al. supply the caveat. Members that share error patterns still get hacked together, and ensembles that differ in *pretraining* seed generalize better than ones that differ only in fine-tuning seed ([Eisenstein et al.](https://arxiv.org/abs/2312.09244)). A student team cannot pretrain, so mixing base families (Qwen, Llama, Pythia) is the closest substitute, at the cost of handling different tokenizers. Coste and Gao disagree about whether the KL penalty helps, possibly because of noise and RM-size differences. That disagreement is itself testable.

Cheaper add-ons fill out the menu:

- **Reward centering.** TRL exposes Eisenstein's centering loss as `center_rewards_coefficient` (recommended 0.01) ([TRL RewardTrainer docs](https://huggingface.co/docs/trl/main/en/reward_trainer)).
- **Bounded rewards.** PAR argues the RL reward should be bounded, rising fast and then saturating, via a sigmoid of the centered reward. That is a few lines on any RM ([Fu et al.](https://arxiv.org/html/2502.18770v8)).
- **Regularized RMs.** GRM keeps an SFT loss alongside the Bradley-Terry loss to regularize the RM's hidden states†. InfoRM adds an information bottleneck and flags over-optimization as latent-space outliers† ([GRM](https://arxiv.org/abs/2406.10216); [InfoRM](https://arxiv.org/abs/2402.09345)).
- **Support constraints and iteration.** BSPO restricts the policy to the RM's training support ([BSPO](https://arxiv.org/abs/2503.18130)). Iterated RLHF retrains the RM on fresh policy samples, which reduced over-optimization across iterations on AlpacaFarm ([Iterated RLHF](https://arxiv.org/abs/2505.18126)).
- **Lighter uncertainty.** Single-model uncertainty (LoRA ensembles, last-layer uncertainty, 2026 conformal RMs) offers a lighter route to UWO ([UP-RLHF](https://arxiv.org/abs/2401.00243)†; [conformal RM](https://arxiv.org/pdf/2606.19818)). A 2026 covariance analysis warns that ensemble uncertainty can correlate only weakly with error ([arXiv 2608.08002](https://arxiv.org/pdf/2608.08002)).

No 2025-2026 paper was found that benchmarks ensembles, WARM, PAR, InfoRM and GRM head-to-head at 0.5-1.5B.

### Length is the main exploitable feature

Singhal et al. showed that RLHF mostly increases length, and that a reward based on length alone reproduces most of PPO's "improvement" across several settings ([Singhal et al.](https://arxiv.org/abs/2310.03716)†). The project's own references confirm this: Huang's PPO win rate rises with summary length ([Huang et al.](https://arxiv.org/html/2403.17031)), and Lee et al.'s RLAIF win rate against SFT drops from 71% to 59% once length is controlled ([Lee et al.](https://arxiv.org/html/2309.00267v3)). ODIN is the canonical RM-side fix. It puts two heads on shared features: one is trained to correlate with length and one to be decorrelated from it, and only the quality head is used during RL. This nearly eliminated the reward-length correlation and improved the policy "by a significant margin" ([Chen et al.](https://arxiv.org/abs/2402.07319)). FiMi-RM (ACL 2026) instead fits and subtracts a *non-linear* length-reward relation after training, which improves length-controlled win rate under DPO and BoN ([FiMi-RM](https://arxiv.org/html/2505.12843v1); [ACL 2026](https://aclanthology.org/2026.acl-long.133/)). On the evaluation side, AlpacaEval's length-controlled win rate regresses out the length difference with a logistic model and raises Spearman correlation with Chatbot Arena to about 0.98 ([AlpacaEval](https://github.com/tatsu-lab/alpaca_eval); [Dubois et al.](https://arxiv.org/abs/2404.04475)). The same regression is easy to replicate locally for any judge. Length debiasing should matter more on HH, where outputs are open-ended, than on TL;DR, where a 53-token cap bounds it.

### Generative and multi-objective rewards: use the cheap versions

Fine-tuned generative RMs (GenRMs) match Bradley-Terry RMs in-distribution and beat them out of distribution ([Mahan et al.](https://arxiv.org/abs/2410.12832)). Three obstacles limit their use here:

- **Format.** Pairwise GenRM verdicts are "incompatible with standard RLHF algorithms that require pointwise reward signals" ([Think-RM](https://arxiv.org/html/2505.16265v1)).
- **Position bias.** Many GenRMs score below scalar RMs on JudgeBench because of position bias ([RLBFF](https://arxiv.org/pdf/2509.21319)).
- **Scale.** Strong reasoning GenRMs start around 7B ([RM-R1](https://arxiv.org/abs/2505.02387)†).

Inside a 1B PPO loop, a CoT GenRM multiplies rollout cost. Its best use here is as an evaluator. Multi-objective rewards are much cheaper and fit HH naturally, because HH ships separate helpful and harmless splits. Llama 2 trained separate helpfulness and safety RMs and switched to the safety score below a threshold (0.15†) ([Touvron et al.](https://arxiv.org/abs/2307.09288)). Safe RLHF treats harmlessness as a Lagrangian cost constraint† ([Dai et al.](https://arxiv.org/abs/2310.12773)). Constrained RLHF sets thresholds at each component's "proxy point"† ([Moskovitz et al.](https://arxiv.org/abs/2310.04373)). ArmoRM's 19 per-objective heads, including a BeaverTails safety head, provide a ready gold harmlessness signal (Llama 3 license, RewardBench 89.0) ([ArmoRM card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1)). Process reward models target step-structured math and do not fit HH or TL;DR.

### RM training details and the choice of gold RM

Several cheap RM-training ablations are available:

- InstructGPT's K-way batching vs i.i.d. pairs. This needs K-sample rankings, which a gold RM or UltraFeedback's 4 completions provide.
- A Llama-2-style margin loss with margins derived from gold-score differences†.
- Label smoothing or Secrets-of-RLHF-II-style flipping of low-confidence pairs† ([Wang et al.](https://arxiv.org/abs/2401.06080)).
- RM size relative to a fixed policy.

TRL's current RewardTrainer uses plain Bradley-Terry loss. It no longer documents a per-example margin column, so margin and K-way losses need a custom `compute_loss`. Its default lr is 1e-4, which suits LoRA rather than Huang's full fine-tune at 3e-6 ([TRL RewardTrainer docs](https://huggingface.co/docs/trl/main/en/reward_trainer)). For offline RM evaluation, RewardBench 2 is roughly 20 points harder than v1 and is reported to correlate well with best-of-N. Its authors warn that the best RM for RLHF "is dependent on one's training setup" ([RewardBench 2](https://arxiv.org/abs/2506.01937)). PPE found RewardBench v1 *negatively* correlated with downstream RLHF among top models ([PPE](https://arxiv.org/html/2410.14872v2)). RM accuracy gains must therefore be validated downstream.

For the gold RM, Skywork-Reward-V2 is the strongest option on a student budget. It is Apache-2.0 per its card (the Llama-based variants likely also carry Meta's license; check), loads as a plain `AutoModelForSequenceClassification`, and spans 0.6B-8B. RewardBench 2 scores are **78.2 for the Qwen3-8B variant and 84.1 for Llama-3.1-8B** ([Skywork card](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B); [paper](https://arxiv.org/abs/2507.01352)). An 8B bf16 scorer needs about 16 GB, so it fits beside a 1B PPO stack on an 80 GB GPU. Never use a same-size Skywork variant as gold for proxies of that size, because Gao's protocol depends on a capability gap. Skywork is trained on chat preferences, so for TL;DR it should be cross-checked against Huang's 6.9B TL;DR RM or an LLM judge against reference summaries.

## AI labels, verifiable rewards and data choices change what gets optimized

The remaining families change where the reward signal comes from, which matters because Ivison et al. found data quality to be the single largest lever ([Ivison et al.](https://arxiv.org/abs/2406.09279)).

### RLAIF matches human labels when the labeler is strong and debiased

Lee et al.'s controlled study is the reference result ([Lee et al.](https://arxiv.org/html/2309.00267v3)):

- **TL;DR:** RLAIF and RLHF each beat SFT about equally (**71% vs 73%**), and RLAIF vs RLHF came out at 50%.
- **Helpful dialogue:** 63% vs 64%.
- **Harmlessness:** RLAIF *beat* RLHF, with harmless rates of **88% vs 76%**.
- **d-RLAIF**, where an off-the-shelf LLM scores rollouts directly with no trained RM, reached 74% vs SFT on summarization.
- **Labeler size:** agreement with humans fell from 78.0% (PaLM 2 L) to 62.7% (XS), and position bias rose from 18% to **56%**.
- **Prompting:** chain-of-thought helped, while self-consistency hurt.
- **Cost:** about $0.06 per AI label vs $0.67 per human label.

Constitutional AI is the harmlessness-focused precursor. A critique-and-revise SFT phase is followed by RL on AI harmlessness preferences, while helpfulness labels stay human† ([Bai et al.](https://arxiv.org/abs/2212.08073)). At student scale, labeler size is the lesson. A 7-8B open judge or open RM served with vLLM is the realistic labeler. A same-size judge, and especially self-rewarding (where the policy judges itself), will be noisy below about 7B. Every pairwise label must average both A/B orderings. Tülu 3's judge ablation is reassuring: among strong judges the choice barely matters (GPT-4o 57.3 avg vs Llama-3.1-70B 56.6) ([Tülu 3](https://arxiv.org/html/2411.15124v5)). No controlled RLAIF-vs-RLHF study with a sub-2B open policy and an open labeler was found, so this project would produce new evidence.

### Verifiable rewards help narrowly and need contamination controls

RLVR gives a constant reward for checkably correct outputs on GSM8K, MATH and IFEval-style constraints. Tülu 3 used α=10, β=0.05 and about 30k prompts, and found that **"using only verifiable rewards outperformed adding RM scores"** at 8B. The gains after DPO were small: GSM8K 84.3 → 87.6, IFEval 81.1 → 82.4, average 64.7 → 65.1 ([Tülu 3](https://arxiv.org/html/2411.15124v5)). At small scale, GRPO on Qwen2.5-0.5B/1.5B can roughly double GSM8K accuracy. The baselines in those reports vary widely with implementation, though (17.6% vs 39.7% at 0.5B across GRPO variants in one paper) ([arXiv 2509.21282](https://arxiv.org/html/2509.21282v1)). One study ran DeepSeek-R1-Distill-Qwen-1.5B with GRPO for 24 hours on 4xA40 and raised AIME24 from 28.8% to 46.7%† ([Dang & Ngo](https://arxiv.org/abs/2503.16219)). Two caveats limit interpretation. Random rewards lifted Qwen2.5-Math-7B by 21.4 points on MATH-500, but the effect did not transfer to Llama or OLMo ([Shao et al.](https://arxiv.org/abs/2506.10947)), and a rebuttal attributes it to contamination ([Wu et al.](https://arxiv.org/html/2507.10532v2)). Separately, RLVR may mostly sharpen sampling rather than add capability† ([Yue et al.](https://arxiv.org/abs/2504.13837)). For an InstructGPT project, RLVR is best treated as a *hybrid-reward* arm. Use r_verifiable on prompts that have a checker and the RM score elsewhere, include a non-Qwen control (SmolLM2 or Llama-3.2), and report contamination-robust evaluations. IFEval-style constraints are the bridge to instruction following, but models overfit IFEval's small constraint set† ([IFBench](https://arxiv.org/abs/2507.02833)).

### Rubric and checklist rewards extend RLVR to open-ended prompts

RLCF scores instruction-specific checklists with an AI judge plus verifier programs. On Qwen2.5-7B-Instruct it was the only method to improve all five benchmarks: **+4 FollowBench, +6 InFoBench, +3 Arena-Hard** ([Viswanathan et al.](https://arxiv.org/html/2507.18624v2)). It releases WildChecklists, 130k instructions with checklists (HF `viswavi/rlcf`). Rubrics-as-Rewards reports up to 28-31% relative gains on HealthBench over Likert judge rewards ([Gunjal et al.](https://arxiv.org/html/2507.17746v2)). A 2026 Scale paper calls rubric RL "increasingly becoming the default recipe" for open-ended post-training ([arXiv 2606.12507](https://arxiv.org/pdf/2606.12507)). All of this evidence is at 7B or above. Judge inference dominates the cost (G samples × checklist items × prompts), so batch all checklist items into one judge call. A sub-2B rubric study is novel but is the most expensive option in this report.

### Data-centric changes are the cheapest levers

Several data findings carry directly to a small project:

- **On-policy completions help DPO.** Adding them to the pair pool improved DPO in Tülu 3, and on-policy sampling with a "negative gradient" beats offline maximum likelihood† ([Tülu 3](https://arxiv.org/html/2411.15124v5); [Tajwar et al.](https://arxiv.org/abs/2404.14367)).
- **Unique prompts beat duplicates.** More *unique* prompts improved DPO, while a 383k set built by duplicating prompts performed about the same as 64k ([Tülu 3](https://arxiv.org/html/2411.15124v5)).
- **Small curated SFT sets work.** LIMA used 1,000 curated examples†, AlpaGasus used 9k judge-filtered examples†, and Superfiltering uses a GPT-2-sized scorer to cut filtering cost† ([LIMA](https://arxiv.org/abs/2305.11206); [AlpaGasus](https://arxiv.org/abs/2307.08701); [Superfiltering](https://arxiv.org/abs/2402.00530)).
- **Rejection sampling is a stable baseline.** RAFT, or iterated best-of-N fine-tuning, is cheap and stable. It scored 73.2 on TL;DR in Back to Basics, between RLOO and PPO† ([Dong et al.](https://arxiv.org/abs/2304.06767); [Ahmadian et al.](https://arxiv.org/html/2402.14740)).
- **West-of-N makes cheap pairs.** Labeling the best and worst of N samples with an RM yields synthetic pairs that improve RM accuracy† ([Pace et al.](https://arxiv.org/abs/2401.12086)).
- **Weight interpolation counters the alignment tax.** Interpolating pre- and post-RLHF weights gave the best alignment-vs-forgetting Pareto front† ([Lin et al.](https://arxiv.org/abs/2309.06256)), a cheap rival to PPO-ptx.

The modern open recipe stacks most of these. Tülu 3 and OLMo 2/3 run SFT, then on-policy judged DPO, then RLVR. SmolTulu showed the recipe transfers to SmolLM2-1.7B (IFEval 67.7%, GSM8K 51.6%) and that the best learning-rate-to-batch ratio differs between reasoning and instruction following ([Alrashed](https://arxiv.org/abs/2412.08347)). That gives the team a published sub-2B "modern pipeline" reference point.

## Five testable modifications, ranked by evidence per GPU-hour

The ranking weighs prior evidence on HH or TL;DR, novelty at 0.5-2.8B, implementation risk, and GPU cost. All five reuse one shared baseline (Huang-recipe SFT → RM → PPO on Pythia-1B TL;DR, or the Path B equivalent on HH). They also share a single evaluation protocol, described after the table, so each one is a contained 2-4-arm study. **GPU-hour figures are derived estimates, not published measurements.** Calibrate each with a 1,000-episode pilot before committing.

| Rank | Modification | Arms (beyond PPO baseline) | Prior evidence | Expected result | Est. GPU-h (3 seeds, 1B, ~100k samples/run) |
|---|---|---|---|---|---|
| 1 | Critic-free RL | RLOO k=4; Dr. GRPO k=4 (β>0); optional REINFORCE++-baseline | RLOO +10 pts over PPO on TL;DR at 6.9B | RLOO matches or beats PPO on gold reward at matched KL with ~16 GB less memory; GRPO with std scaling grows length and KL faster | 25-50 |
| 2 | On-policy DPO | offline DPO; 1-round on-policy DPO; 3-round iterative DPO; optional OnlineDPO | Tang et al.; OAIF; TRL Pythia TL;DR benchmark | Monotonic gain with pair freshness; offline DPO shows falling chosen log-probs; online DPO within a few points of PPO at lower cost | 20-35 |
| 3 | Robust RM (WARM / ensemble) | single proxy RM; WARM k=3-5; UWO ensemble | Coste et al. (~1B); WARM 79.4% | Gold-reward peak moves later and higher; smaller proxy-gold gap; hacking reduced, not eliminated | 10 (BoN only) to 40 (with RL) |
| 4 | Length-debiased RM | length penalty λ·len; ODIN two-head; optional FiMi-style post-hoc | ODIN; Singhal; Huang's length confound | Reward-length correlation near 0; shorter outputs; raw win rate flat or down, LC win rate flat or up | 20-35 |
| 5 | RLAIF labels | RM trained on human labels vs 7-8B open-judge labels vs same-size-judge labels | Lee et al. 50% RLAIF-vs-RLHF | Strong judge ≈ human labels; same-size judge clearly worse; AI labels may help harmlessness on HH | 25-40 |

### Rank 1: critic-free RL against a faithful PPO

This is the top choice because it has the largest published effect on the exact datasets, a clean mechanism (drop the critic, λ=1, whole-sequence action), stable TRL support for RLOO and GRPO, and an open question it can actually answer: does the gap survive a Huang-tuned PPO at 1B? Hold the SFT checkpoint, RM, prompt set, β, temperature 0.7, 53-token cap and **total generated completions** fixed. For example, PPO on 100k prompts vs RLOO with k=4 on 25k prompts. Run PPO, RLOO k=4 and Dr. GRPO k=4 with β≈0.05 (never TRL's default β=0). Add REINFORCE++-baseline if OpenRLHF hosts all arms. A KL-placement sub-ablation (k1-in-reward vs k3-in-loss) fits inside the same runs. Running every arm in OpenRLHF removes cross-framework confounds. Mixing TRL and Huang's scripts is acceptable only if generation configs and EOS handling are matched and recorded.

Predicted outcome: RLOO reaches equal or higher gold reward at matched KL, with lower memory and fewer instabilities. GRPO with group-std scaling shows faster length and KL growth. If PPO wins, the team has evidence that Back to Basics' PPO was under-tuned, which is a valuable finding. Report peak memory and wall-clock per arm as results in their own right.

### Rank 2: offline vs on-policy DPO using the baseline's RM

This tests the most important conceptual claim in the area, that on-policy sampling rather than RL explains PPO's advantage. It is the cheapest study, because offline DPO costs about as much as RM training and needs no generation. The four pair sources are:

- human TL;DR or HH pairs;
- 4 samples per prompt from the SFT model, labeled best-vs-worst by the baseline RM (West-of-N style);
- three rounds of that procedure, each starting from the previous policy;
- TRL OnlineDPO (experimental; pin the version).

The PPO baseline comes from Rank 1, and the DPO loss and β are held fixed. Log `logps/chosen` to test for likelihood displacement. Expected results: offline DPO wins on implicit-reward classification but loses on generation, generation quality improves monotonically with pair freshness, and the online arms approach PPO. Huang et al. used β=0.05 for their TL;DR DPO baseline ([Huang et al.](https://arxiv.org/html/2403.17031)).

### Rank 3: WARM or ensembles in a synthetic gold-RM setup

This gives the clearest view of over-optimization, which is the dominant failure at 1B, and Coste et al. already worked at roughly this scale. Use Skywork-Reward-V2-Llama-3.1-8B (or the Apache-2.0 Qwen3-8B variant) as gold, plus a second-family gold such as ArmoRM to guard against single-gold artifacts. Label 20k-50k pairs of SFT rollouts deterministically; Gao's 2k threshold implies at least 10k. Then train proxy RMs: one baseline, 3-5 WARM members averaged, and a 3-5-member UWO ensemble. The budget-safe version runs **only best-of-n sweeps (n=1 to 256)** and plots gold and proxy reward against sqrt(KL_BoN). That alone produces the Gao and Coste curves in about 10 GPU-hours. The full version adds RLOO or PPO against each proxy. Expected results: the WARM and ensemble arms peak later and higher, the proxy-gold gap narrows, and same-init members still share errors (per Eisenstein). An honest null result here is informative.

### Rank 4: length-debiased RMs

Length is the confound most likely to fake a "win" in Ranks 1-3, so a debiasing arm improves the whole report even if it does not win on its own. ODIN's decorrelation term (Pearson correlation between the quality head and length, added to the Bradley-Terry loss) fits in a custom TRL `compute_loss`. Run it on HH, where length is not capped. Primary metrics are the held-out reward-length correlation, mean output length, and raw vs length-controlled judge win rate. Expected: a near-zero correlation and shorter outputs, with an LC win rate equal to or above the baseline even if the raw win rate drops.

### Rank 5: RLAIF label source

This replicates Lee et al. at open, sub-2B scale, which is new evidence. It also teaches judge debiasing. Arms: an RM trained on human HH pairs, on labels from a 7-8B open judge (CoT, both orderings averaged), and on labels from a same-size 1B judge. The downstream RL stage is held fixed. Expected: the strong judge roughly ties human labels, the same-size judge is clearly worse with high position bias, and AI labels may improve harmlessness. Judge labeling of 20-50k pairs on one GPU with vLLM is a few GPU-hours (derived estimate). This rank comes last only because judge serving adds engineering work.

### A shared protocol makes any of these defensible

**Seeds.** Use at least 3 seeds per RL arm, and 4-5 if the budget allows. Huang et al. used 4 and still saw individual 1B seeds diverge ([Huang et al.](https://arxiv.org/html/2403.17031)), and deep-RL conclusions from few seeds are known to mislead ([Henderson et al.](https://arxiv.org/abs/1709.06560)). Share SFT and RM across arms when the modification is RL-side, and say so explicitly.

**Primary metric.** Plot gold-RM reward against KL(π‖π_SFT) at regular checkpoints and compare *frontiers* (reward at matched KL), not endpoints. A method that only travels further along the same frontier has not improved anything ([Gao et al.](https://arxiv.org/abs/2210.10760)).

**Secondary metric.** Report the pairwise judge win rate vs SFT, and vs human reference summaries on TL;DR, following Huang and Stiennon ([Stiennon et al.](https://arxiv.org/abs/2009.01325)):

- Evaluate 500-1,000 prompts, judging both orderings and scoring 1, 0.5 or 0.
- Report mean length and a locally fitted length-controlled win rate.
- Use an open 7B+ judge such as Prometheus 2 ([Kim et al.](https://arxiv.org/abs/2405.01535)), spot-checked against an API judge on about 200 pairs. A full AlpacaEval GPT-4-Turbo run costs under $10 ([AlpacaEval](https://github.com/tatsu-lab/alpaca_eval)).
- On HH, use SFT outputs as the AlpacaEval reference, because 1B models score in the low single digits against GPT-4-Turbo references.

**Statistics.** At p≈0.5, a 500-prompt win rate has a 95% CI of about ±4.4 points and an 805-prompt one about ±3.5 (simple binomial arithmetic). Differences under about 5 points therefore need paired per-prompt comparisons and a two-level bootstrap that resamples seeds and then prompts within seeds. Use interval estimates and robust aggregates per [Agarwal et al.](https://arxiv.org/abs/2108.13264).

**Alignment tax.** Run HellaSwag and ARC-Challenge via lm-evaluation-harness with the vLLM backend, reported as deltas vs SFT. MMLU is near chance at 1B ([lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness)).

**Diagnostics.** Log KL, clipfrac, approxKL, entropy, mean length, `logps/chosen` and `logps/rejected` for DPO arms, and the vLLM-vs-trainer log-prob gap.

**Rough budget.** Shared baseline costs, all derived and to be calibrated:

- SFT and RM at 1B: about 1 GPU-hour each on an H100, or zero with Huang's checkpoints.
- Offline DPO: about the cost of RM training.
- Evaluation: about 1 GPU-hour per arm-seed for generation and judging.
- RL: Huang's 1M-episode PPO is likely tens of GPU-hours at 1B, which is why every arm should run about 100k-200k episodes.

A two-modification project with 3 seeds lands around **50-90 GPU-hours**. If the student cap really is 16 GPU-hours (see below), pick one modification, reuse Huang's checkpoints, use the BoN-only version of Rank 3 or 50k-sample RL runs, and ask the instructor about a course allocation.

## PACE-ICE: plan for 8-hour, 1-GPU jobs and verify every limit

The official PACE documentation now lives in Georgia Tech ServiceNow knowledge-base articles behind SSO: Getting Started KB0042102, ICE Resources KB0042095 and Open OnDemand KB0042133 ([PACE ICE page](https://pace.gatech.edu/ice-cluster)). The legacy docs site could not be reached during this research. **Every cluster number below comes from dated or secondary sources and must be verified on the cluster before budgeting.** The safest design assumption is one GPU per job, an 8-hour walltime, frequent checkpointing, and scratch storage that disappears at semester end.

| Item | Best available value | Source and date | Status | How to verify |
|---|---|---|---|---|
| GPU hardware | 20 nodes 8x H100, 18 nodes 8x H200, plus V100 and RTX 6000 nodes | [GT facilities doc](https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/c/3778/files/2025/05/GT_Facilities_Latest.pdf), April 2025 | Dated; a 2023 snapshot listed A100/A40/MI210 instead ([SLUG23](https://slurm.schedmd.com/SLUG23/GT-SLUG23.pdf)) | `sinfo -o "%P %N %G"` |
| QOS names | `coc-ice` or `pace-ice` (students); `coc-grade`/`pace-grade` (TAs) | [Student guide](https://github.com/guru-desh/Intro-To-PACE-ICE), undated | **Unverified** | `sacctmgr show assoc user=$USER`; `sacctmgr show qos` |
| GPU request syntax | `--gres=gpu:V100:1` confirmed; `gpu:H100:1` / `gpu:H200:1` inferred | [Student guide](https://github.com/guru-desh/Intro-To-PACE-ICE) | **H100/H200 strings and casing unverified** | `scontrol show node <node>` |
| Walltime | 8 h (student tier) per ICE 2.0; older guide says 2 h on `coc-ice-gpu`, 8 h on `pace-ice-gpu` | [ICE 2.0 paper](https://dl.acm.org/doi/fullHtml/10.1145/3624062.3624131), 2023; [old ICE guide](https://docs.pace.gatech.edu/ice_cluster/ice-guide/) | **Conflicting; unverified for late 2026** | `sacctmgr show qos format=name,maxwall` |
| GPU-hour cap | 16 GPU-hours for enrolled students (24 for instructors/TAs) | [ICE 2.0 paper](https://dl.acm.org/doi/fullHtml/10.1145/3624062.3624131) (search snippet) | **Unverified; unclear whether per job or cumulative** | `sacctmgr show qos format=name,maxtrespu,maxtrespj,grptresmins`; ask the instructor |
| GPUs per job | Max 2 (older V100/RTX6000-era guide) | [Old ICE guide](https://docs.pace.gatech.edu/ice_cluster/ice-guide/) | **Unverified; conflicts with a 1-4 GPU assumption** | `sacctmgr show qos format=name,maxtrespj` |
| CPU cores | 12 cores reserved per V100, 6 per RTX 6000, max 24 per job | [Student guide](https://github.com/guru-desh/Intro-To-PACE-ICE) | **Unverified for H100/H200** | Test `salloc` |
| Home quota | 15 GB | Student guide; ICE 2.0 | Consistent across two sources, still verify | `pace-quota` |
| Scratch quota | 300 GB (student guide) vs 100 GB (ICE 2.0); wiped after semester | Both above | **Conflicting** | `pace-quota` |
| Node-local disk | `$TMPDIR`, roughly 1 TB+ during jobs | Student guide | Unverified | `df -h $TMPDIR` in a job |
| Software | `module load anaconda3` (create your own env); `module load uv` | Student guide | Unverified | `module avail` |
| Interactive access | Open OnDemand (Jupyter, VS Code, terminal); GT SSO plus GT VPN | Student guide; [old ICE guide](https://docs.pace.gatech.edu/ice_cluster/ice-guide/) | Likely current | Log in |
| Compute-node internet | Unknown | — | **Unverified** | `curl -I https://huggingface.co` inside a job |

Under these constraints, at 1B the full four-model PPO stack (about 36 GB before activations, roughly 50-70 GB with activations and a vLLM KV cache, by the 16-bytes-per-parameter rule) fits on a single 80 GB H100. It fits easily on a 141 GB H200. Critic-free arms save about 16 GB. At 2.8B, use LoRA on policy and critic, or plan for two GPUs if the QOS allows. Huang needed CPU offload of the reference and RM at 6.9B even on 8xH100 ([Huang et al.](https://arxiv.org/html/2403.17031)). Set vLLM's colocated `gpu_memory_utilization` to about 0.2-0.3; TRL's GRPO default is 0.3 ([TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)). Short, single-GPU requests usually schedule faster under Slurm backfill than 8-GPU requests, especially near course deadlines.

Every training script must survive the walltime. Slurm can signal the job shortly before timeout (`--signal=B:USR1@300`) and chain continuation jobs with `--dependency=afterany:<jobid>` ([Slurm sbatch](https://slurm.schedmd.com/sbatch.html)). HF Trainer-based TRL trainers save model, optimizer, scheduler and RNG state, and resume with `resume_from_checkpoint=True` ([Transformers Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)). Custom PPO loops must save the same state themselves, plus the dataloader position. W&B runs offline on compute nodes (`WANDB_MODE=offline`) and syncs later from a login node with `wandb sync` ([W&B docs](https://docs.wandb.ai/guides/technical-faq/setup/)). A full AdamW checkpoint at 1B is about 16 GB, so with a 100-300 GB scratch quota keep only the last two. Point `HF_HOME`, environments and checkpoints at scratch, never home, and copy results off-cluster before the semester-end wipe. A minimal job skeleton follows; every QOS, GRES string and limit in it is an assumption to check.

```bash
#!/bin/bash
#SBATCH --job-name=rloo-seed1
#SBATCH --qos=coc-ice              # VERIFY: sacctmgr show assoc user=$USER
#SBATCH --gres=gpu:H100:1          # VERIFY GRES string: scontrol show node
#SBATCH --ntasks-per-node=12       # VERIFY per-GPU core reservation
#SBATCH --time=08:00:00            # VERIFY max walltime for your QOS
#SBATCH --signal=B:USR1@300        # 5-min warning for checkpoint-and-exit
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
module load anaconda3              # VERIFY: module avail
source activate $SCRATCH_ENV       # env lives in scratch, not home
export HF_HOME=$HOME/scratch/hf_cache   # VERIFY scratch path
export WANDB_MODE=offline
trap 'touch $CKPT_DIR/STOP' USR1   # training loop checks for STOP, saves, exits
python train.py --config configs/rloo_k4.yaml --seed 1 --resume auto &
wait
# chain: sbatch --dependency=afterany:$SLURM_JOB_ID job.sh
```

For reproducibility, log the git hash, resolved config (YAML/OmegaConf or Hydra; see [Hydra](https://hydra.cc/docs/intro/)), seed, `uv lock` or `pip freeze`, and dataset revision SHAs into each run. Save evaluation generations as JSONL so judging can be redone without regenerating. Bitwise determinism with vLLM is not achievable, so rely on seeds and confidence intervals instead.

## Conclusion

The research landscape points to an unexpected conclusion for a course project: **the InstructGPT component most worth replacing is the one the original paper treated as essential, the PPO critic**, while the component most worth strengthening is the one assumed to be solved, the reward model. At 1B the RM is barely better than a coin flip on judge-agreement measures, so every algorithmic comparison is really a comparison of how gracefully each method exploits a bad proxy. That reframing makes reward-vs-KL frontiers, a stronger gold evaluator and length control prerequisites rather than extras. It also means a "negative" result, such as Huang-tuned PPO matching RLOO, or WARM failing to beat a single RM when members share an initialization, is a publishable-quality finding at this scale, where almost none of the 2025-2026 methods have been tested.

Two practical facts should shape planning from day one. First, framework churn is now a real experimental confound. TRL's stable surface no longer includes PPO, and its GRPO defaults (β=0, DAPO loss, group-std scaling) encode assumptions from verifiable-reward reasoning that are wrong for learned-RM RLHF. Pinning versions and running all RL arms in one codebase therefore matters as much as the choice of algorithm. Second, the PACE-ICE budget is the true unknown. If the 16-GPU-hour student cap from 2023 still holds, the design collapses to one modification, Huang's released checkpoints, and best-of-n curves. If course allocations are larger, Ranks 1 and 2 together form a coherent story: critic-free and on-policy direct methods are two routes to the same insight, that on-policy sampling against a well-regularized reward matters more than the optimizer.
