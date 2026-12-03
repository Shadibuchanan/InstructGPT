# Reward Modeling Advances and Reward-Overoptimization Mitigations for a Small-Scale InstructGPT Pipeline

Scope: changes on the reward-model side that a student team can test against an SFT -> Bradley-Terry RM -> PPO baseline (Ouyang et al. 2022, [arXiv 2203.02155](https://arxiv.org/abs/2203.02155)) with 0.5B-1.5B policies and RMs on HH-RLHF or TL;DR, on 1-4 A100/H100s. Research date: 2026-12-02.

Source-verification note: items marked **[verified]** were read in this session (abstract, model card, docs, or paper text). Items marked **[not re-fetched]** come from well-known papers cited at their canonical arXiv URL, but their details were not re-checked this session. The report writer should treat those details as needing a spot check before quoting exact numbers.

---

## Q1. Reward overoptimization: the gold-RM setup, ensembles, WARM, uncertainty penalties, distillation, constrained RLHF, and 2025-2026 work. Which ones show measurable gains at small scale?

### Takeaway
The Gao et al. synthetic "gold RM labels the data, proxy RM is optimized, gold RM is measured" setup is cheap to copy at small scale. It gives the standard deliverable: gold reward plotted against sqrt(KL) for BoN and PPO. RM ensembles (Coste et al.) and weight-averaged RMs (WARM) are the best-supported mitigations, and both have been shown on roughly 1B-class models. Ensembles reduce overoptimization but do not remove it, because members make correlated errors (Eisenstein et al.). Newer cheap tricks such as bounded or centered reward shaping (PAR, 2025) and single-model uncertainty (2025-2026) are easy to bolt on as extra arms.

### Cited Findings

**Gao, Schulman, Hilton 2022/ICML 2023: the synthetic gold-RM setup** [verified, paper text]
- A fixed "gold-standard" RM stands in for humans and labels the data used to train a proxy RM. The proxy is then optimized with RL (PPO) or best-of-n, and the gold score is tracked as optimization proceeds — [Gao et al., arXiv 2210.10760](https://arxiv.org/abs/2210.10760)
- Concrete recipe: the gold RM is the 6B RM from Ouyang et al. 2022. Proxy RMs range from 3M to 3B parameters. Rollouts from the policy, in pairs on the same prompt, are labeled **deterministically** by marking the higher-gold-score trajectory as preferred. The authors found sampled labels gave noisier results. They generate 100,000 synthetic comparisons and hold out 10% for validation — [Gao et al.](https://arxiv.org/abs/2210.10760)
- Post-hoc recalibration: each RM is re-centered so the initial policy's mean reward is 0, and the gold RM is normalized to unit variance. Proxy RM logits are rescaled to minimize cross-entropy on a validation set of soft labels, which corrects the miscalibration that hard-threshold labels cause — [Gao et al.](https://arxiv.org/abs/2210.10760)
- Distance metric: d := sqrt(KL(pi || pi_init)). BoN KL is computed analytically from n, and RL KL is measured. Functional forms: **R_bon(d) = d(alpha_bon - beta_bon * d)** and **R_RL(d) = d(alpha_RL - beta_RL * log d)**, with R(0)=0. The coefficients scale smoothly with proxy-RM parameter count — [Gao et al.](https://arxiv.org/abs/2210.10760)
- Default policy size: 1.2B, with data size held at 90k for the RM-size sweeps. Policy-size experiments compared 1.2B and 6B — [Gao et al.](https://arxiv.org/abs/2210.10760)
- Data threshold: below about 2,000 comparisons, all RM sizes stay near chance loss. Running 4 epochs instead of 1 yields "no change in gold score whatsoever", while 4x more data in 1 epoch "performs substantially better" — [Gao et al.](https://arxiv.org/abs/2210.10760)
- KL penalty: gold score "depends only on the KL distance". The KL penalty acts like early stopping and "does not affect the KL_RL-gold reward frontier" — [Gao et al.](https://arxiv.org/abs/2210.10760)
- Policy size: larger policies gain less from optimization against the RM, but the gold score peaks at almost the same KL, and the proxy-gold gap is almost the same — [Gao et al.](https://arxiv.org/abs/2210.10760)
- RL vs BoN: as a function of KL, RL is slower than BoN at both optimization and overoptimization, which makes KL a weak common axis across methods — [Gao et al.](https://arxiv.org/abs/2210.10760)

**Coste et al. 2023 (ICLR 2024): RM ensembles** [verified, abstract]
- Follows the Gao synthetic setup and adds **25% label noise** to mimic real annotator disagreement. Compares worst-case optimization (WCO: min over ensemble members) and uncertainty-weighted optimization (UWO: mean minus lambda times variance) against a single RM, under both BoN and PPO — [Coste et al., arXiv 2310.02743](https://arxiv.org/abs/2310.02743)
- BoN: conservative ensemble optimization "nearly eliminates" overoptimization and improves performance by up to 70%. PPO: ensembles consistently reduce overoptimization, and adding a small KL penalty prevents it at no performance cost — [Coste et al.](https://arxiv.org/abs/2310.02743)
- Scale detail [not re-fetched]: as I recall, Coste et al. used Pythia-scale proxy RMs (around 44M-1.3B), a Pythia-1.4B SFT policy, AlpacaFarm prompts, and AlpacaFarm's 7B human-preference RM as gold. This is close to the student scale here and should be confirmed in the paper body — [Coste et al.](https://arxiv.org/abs/2310.02743)

**Eisenstein et al. 2023 (COLM 2024): "Helping or Herding?"** [verified via search snippet and TRL docs]
- Ensembles mitigate but do not eliminate reward hacking. When members share error patterns, the ensemble still gets hacked. Ensembles whose members differ in **pretraining seed** generalize better than ensembles that differ only in fine-tuning seed — [Eisenstein et al., arXiv 2312.09244](https://arxiv.org/abs/2312.09244)
- The paper proposes an auxiliary reward-centering loss for the underdetermined BT model. TRL exposes it as `center_rewards_coefficient` (recommended 0.01) — [TRL RewardTrainer docs](https://huggingface.co/docs/trl/main/en/reward_trainer)

**WARM (Ramé et al. 2024): weight-averaged RMs** [verified, abstract]
- Fine-tune several RMs from the same pretrained initialization and average their weights instead of their predictions. This works because fine-tuned weights stay linearly mode-connected when they share pretraining. Inference cost equals one RM — [Ramé et al., arXiv 2401.12187](https://arxiv.org/abs/2401.12187)
- On summarization (BoN and RL), a policy trained with RL against WARM has a **79.4% win rate** against a policy trained against a single RM. The abstract also claims robustness to distribution shift and to label inconsistencies — [Ramé et al.](https://arxiv.org/abs/2401.12187)

**Uncertainty-penalized and lightweight-ensemble rewards**
- Single-RM uncertainty is moving to calibrated estimates. "Uncertainty-Aware Reward Modeling for Stable RLHF" (June 2026) proposes a quantile-based conformal RM that gives per-sample uncertainty and feeds it into GRPO updates. It frames full ensembles as a costly way to get uncertainty — [arXiv 2606.19818](https://arxiv.org/pdf/2606.19818)
- Probabilistic Uncertain Reward Model (PURM, Mar 2025) — [arXiv 2503.22480](https://arxiv.org/pdf/2503.22480). "Towards Reliable, Uncertainty-Aware Alignment" (Jul 2025) — [arXiv 2507.15906](https://arxiv.org/pdf/2507.15906). Details of both were not read this session.
- "Evaluator Ensembles Under Reward Hacking: Covariance Geometry and Finite-Search Guarantees" (2026) analyzes ensembles through error covariance and does not claim that an ensemble mean is optimal. It cites Gleave and Irving (2022): ensemble-uncertainty active learning did not beat random sampling, and the uncertainty estimates were only weakly related to error — [arXiv 2608.08002](https://arxiv.org/pdf/2608.08002)
- Earlier cheap variants [not re-fetched]: UP-RLHF uses diverse LoRA ensembles plus an uncertainty penalty — [Zhai et al., arXiv 2401.00243](https://arxiv.org/abs/2401.00243). AdvPO uses lightweight last-layer-embedding uncertainty — [Zhang et al., arXiv 2403.05171](https://arxiv.org/abs/2403.05171). A shared-backbone, multi-head efficient ensemble — [Zhang et al., arXiv 2401.16635](https://arxiv.org/abs/2401.16635). Laplace-LoRA Bayesian RMs — [Yang et al., arXiv 2402.13210](https://arxiv.org/abs/2402.13210)

**Information bottleneck and hidden-state regularization** [not re-fetched]
- InfoRM adds a variational information bottleneck to the RM and detects overoptimization from outliers in the latent space — [Miao et al., arXiv 2402.09345](https://arxiv.org/abs/2402.09345). A follow-up on detecting and mitigating reward hacking with information-theoretic RMs (Oct 2025) — [arXiv 2510.13694](https://arxiv.org/html/2510.13694)
- GRM regularizes the RM's hidden states with an SFT/text-generation loss kept alongside the BT loss. It reports better out-of-distribution generalization and less overoptimization — [Yang et al., arXiv 2406.10216](https://arxiv.org/abs/2406.10216)

**Reward shaping and policy-side constraints that use the RM (2023-2026)**
- PAR (Preference As Reward, Feb 2025) argues the RL reward should be **bounded** and should grow rapidly at first, then saturate gradually. It proposes a sigmoid transform of the centered reward. This is a few lines of code on top of any RM — [Fu et al., arXiv 2502.18770](https://arxiv.org/html/2502.18770v8)
- BSPO (ICLR 2025) treats RM extrapolation error on out-of-distribution responses as the main cause of overoptimization. It regularizes the policy toward responses in the support of the RM's training data — [arXiv 2503.18130](https://arxiv.org/abs/2503.18130)
- Constrained RLHF: with composite RMs, treat each component RM as a constraint with a threshold at its "proxy point", the point beyond which more proxy reward stops improving gold reward. Thresholds are set with Lagrange multipliers — [Moskovitz et al., arXiv 2310.04373](https://arxiv.org/abs/2310.04373) [not re-fetched]
- Iterated RLHF (May 2025): on AlpacaFarm, overoptimization decreases over successive RM-retraining iterations as the RMs approach the ground-truth preferences — [arXiv 2505.18126](https://arxiv.org/abs/2505.18126)
- Advantage-sign robustness (Apr 2026) — [arXiv 2604.02986](https://arxiv.org/pdf/2604.02986). Adversarial Reward Auditing (Feb 2026) — [arXiv 2602.01750](https://arxiv.org/pdf/2602.01750). Methods not read beyond titles.
- 2026 survey of reward hacking mechanisms and emergent misalignment — [arXiv 2604.13602](https://arxiv.org/html/2604.13602v1)

**Reward model distillation** [not re-fetched]
- Fisch et al. 2024 distill an explicit RM (or an ensemble of RMs) into the policy with a DPO-style squared loss. Using a pessimistic family of RMs makes offline preference optimization more robust — [arXiv 2405.19316](https://arxiv.org/abs/2405.19316)
- Direct-alignment algorithms also overoptimize, following Gao-like curves of KL against win rate — [Rafailov et al., arXiv 2406.02900](https://arxiv.org/abs/2406.02900). Importance-sampling mitigation for DAAs (2025) — [arXiv 2506.08681](https://arxiv.org/abs/2506.08681)

### Inferences
- **Cheapest high-signal experiment:** replicate Gao at small scale. Use a strong off-the-shelf RM as gold (see Q5; for example Skywork-Reward-V2-Llama-3.1-8B, or Qwen3-4B/8B to save memory). Label about 20k-100k pairs of SFT-policy rollouts on HH-RLHF or TL;DR prompts, train proxy RMs at 0.5B and 1.5B, then sweep BoN (n = 1 to 256, KL_bon = log n - (n-1)/n) and PPO checkpoints. Plot gold and proxy reward against sqrt(KL). Gao's ~2k-comparison threshold suggests at least 10k labels.
- **Ranked by expected payoff per GPU-hour at 0.5-1.5B:**
  1. WARM: train k=3-5 RMs with different seeds, data orders, or learning rates from the same init, then average. Inference cost is unchanged.
  2. Ensemble with WCO/UWO: k=3-5 heads or LoRA adapters on a shared backbone keep memory manageable.
  3. Centering (`center_rewards_coefficient=0.01`) plus PAR-style sigmoid shaping, which is nearly free.
  4. GRM's SFT-regularized RM.
  5. Constrained RLHF if HH's helpful and harmless signals are split (Q3).
- Eisenstein's finding on pretraining seeds suggests small students can only partly diversify an ensemble. Mixing base families (Qwen2.5-0.5B, Llama-3.2-1B, Pythia-1B) is the closest available substitute for different pretraining seeds, at the cost of tokenizer handling.
- Keep the evaluation identical across arms: gold reward as a function of sqrt(KL), the peak gold reward, and the KL at that peak. This follows Gao and Coste and makes the results comparable with the literature.

### Gaps
- No reviewed 2025-2026 paper was found that benchmarks all of the mitigations (ensembles, WARM, PAR, InfoRM, GRM) head-to-head at the 0.5-1.5B scale. The 2026 uncertainty papers were not read in depth, and their gains are unverified.
- Coste et al.'s exact model sizes were not re-verified this session.
- Coste and Gao disagree on the KL penalty. Gao found it ineffective on the gold-KL frontier, while Coste found a small KL plus ensembles prevented overoptimization. The difference may come from setup details (noise, RM size), which were not resolved here.

---

## Q2. Length bias: ODIN, length-penalized rewards, Singhal et al., and length-controlled evaluation

### Takeaway
Length is the main hackable feature in HH- and TL;DR-style RMs. Singhal et al. show that much of PPO's reward gain can come from length alone. ODIN's two-head RM (keep the quality head, discard the length head at RL time) is the canonical RM-side fix and is easy to implement. Since 2025, newer methods model a non-linear length-reward relation (FiMi-RM) or augment the data counterfactually. Results should be reported as win rate against output length, or as a length-controlled win rate.

### Cited Findings
- ODIN puts two linear heads on shared features. One head is trained to correlate with length and the other to be decorrelated from it, and the length head is discarded during RL "to prevent reward hacking on length". Reported results: the reward-length correlation is almost eliminated and the policy improves "by a significant margin". Evaluation plots LLM-judge score against response length across hyperparameter sweeps — [Chen et al., ODIN, arXiv 2402.07319](https://arxiv.org/abs/2402.07319) [verified, abstract]
- Singhal et al., "A Long Way to Go": across WebGPT, Stack, and RLCD-style settings, RLHF mostly increases length. A reward that uses only length reproduces most of the "improvement" from PPO against the learned RM — [arXiv 2310.03716](https://arxiv.org/abs/2310.03716) [not re-fetched]
- Length-controlled AlpacaEval regresses out the length difference with a GLM, which raises correlation with Chatbot Arena — [Dubois et al., arXiv 2404.04475](https://arxiv.org/abs/2404.04475) [not re-fetched]
- Product-of-experts style RM with a separate length expert — [Shen et al., "Loose lips sink ships", arXiv 2310.05199](https://arxiv.org/abs/2310.05199). Length-regularized DPO (R-DPO) — [Park et al., arXiv 2403.19159](https://arxiv.org/abs/2403.19159). Both [not re-fetched].
- FiMi-RM (May 2025, later ACL 2026): train a standard RM, fit a lightweight model to the **non-linear** length-reward relation, then subtract it. The authors criticize earlier methods for assuming a linear relation. They report better length-controlled win rate and less verbosity under DPO and BoN — [arXiv 2505.12843](https://arxiv.org/html/2505.12843v1); [ACL 2026](https://aclanthology.org/2026.acl-long.133/)
- Causal / counterfactual data augmentation (Nov 2025): build response pairs that separate content quality from verbosity, which yields more concise policy outputs — [arXiv 2511.12573](https://arxiv.org/html/2511.12573v1)
- ALBM (NAACL Findings 2025): decouple the length reward, then reintegrate it depending on the query type, since some queries legitimately need long answers — [ACL Anthology 2025.findings-naacl.169](https://preview.aclanthology.org/moar-dois/2025.findings-naacl.169.pdf)
- Response-conditioned Bradley-Terry (Rc-BT, 2025) targets length bias and length-instruction following, and also plugs into DPO — [arXiv 2502.00814](https://arxiv.org/pdf/2502.00814v2)
- ArmoRM applies a learned transformation matrix that "mainly aims at reducing the verbosity bias" of its objective rewards before combining them — [ArmoRM model card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) [verified]

### Inferences
- A clean semester ablation has four arms: (a) baseline BT RM; (b) baseline reward minus lambda x len, with lambda swept; (c) ODIN two-head RM; (d) FiMi-style post-hoc debiasing. Report the reward-length Pearson correlation on held-out pairs, the policy's mean output length, and the gold or judge win rate. Either length-control the win rate (AlpacaEval-LC style GLM) or plot win rate against length as ODIN does.
- On TL;DR, length is a strong confound. Many summarization setups cap tokens at about 48-53, but a capped or truncated length still lets the RM prefer longer summaries. Hold the generation cap fixed across arms.
- ODIN's decorrelation loss is simple: Pearson correlation between the quality head and length added to the BT loss. It fits in a custom `compute_loss` on TRL's RewardTrainer.

### Gaps
- No small-scale (1B or smaller) replication of ODIN was found in this session. ODIN's original experiments used larger models (not re-verified).
- Exact numbers from Singhal et al. were not re-fetched.

---

## Q3. Generative and LLM-as-judge RMs, critic RMs, PRMs vs ORMs, and multi-objective rewards (Safe RLHF, Llama 2's two RMs): costs and feasibility at small scale

### Takeaway
Fine-tuned generative RMs match BT in-distribution and beat it out of distribution. Inference is far more expensive, though (generate a rationale or verdict for every rollout), and pairwise judges do not give the pointwise scalar PPO needs. Strong reasoning GenRMs start around 7B, which is borderline on 1-4 GPUs. Of the three families, a helpful/harmless split into two RMs on HH-RLHF is the cheapest and fits the setting most directly. PRMs mostly target math and reasoning and are less relevant to HH or TL;DR.

### Cited Findings
- GenRM (Mahan et al., Oct 2024): zero-shot LLM judges underperform BT RMs in-distribution. A fine-tuned GenRM reaches comparable in-distribution accuracy and "significantly" outperforms BT out of distribution — [arXiv 2410.12832](https://arxiv.org/abs/2410.12832) [verified, search snippet]
- Generative Verifiers (Zhang et al., 2024): next-token-prediction verifiers ("Yes" token probability), optionally with CoT and majority voting — [arXiv 2408.15240](https://arxiv.org/abs/2408.15240) [not re-fetched]
- Think-RM (May 2025): BT RMs are sensitive to data size and coverage and vulnerable to reward hacking. Pairwise GenRM outputs are "incompatible with standard RLHF algorithms that require pointwise reward signals" — [arXiv 2505.16265](https://arxiv.org/html/2505.16265v1)
- RLBFF (Sep 2025): many baseline GenRMs do well on RM-Bench but poorly on JudgeBench, often below scalar RMs, which the authors attribute to substantial **position bias** in pairwise or n-wise GenRMs — [arXiv 2509.21319](https://arxiv.org/pdf/2509.21319)
- Single-domain evidence (storytelling, Jan 2026): a 7B GenRM after GRPO refinement reaches 64.5% against 54.1% for a discriminative BT baseline, and 32B reaches 68.3% — [arXiv 2601.07149](https://arxiv.org/pdf/2601.07149)
- Critic-RM: an RM that generates and filters critiques, then predicts the reward conditioned on them — [Yu et al., arXiv 2411.16646](https://arxiv.org/abs/2411.16646). Reasoning RMs from 2025: RM-R1 — [arXiv 2505.02387](https://arxiv.org/abs/2505.02387); DeepSeek-GRM inference-time scaling — [arXiv 2504.02495](https://arxiv.org/abs/2504.02495); J1 — [arXiv 2505.10320](https://arxiv.org/abs/2505.10320). All [not re-fetched]; most report results at 7B and above.
- PRM vs ORM: on GSM8K, process and outcome supervision give similar final-answer error, but process supervision reduces reasoning errors — [Uesato et al., arXiv 2211.14275](https://arxiv.org/abs/2211.14275). PRMs trained on 800k human step labels beat ORMs for best-of-N on MATH — [Lightman et al., arXiv 2305.20050](https://arxiv.org/abs/2305.20050). Automatic step labels from Monte Carlo rollouts — [Math-Shepherd, arXiv 2312.08935](https://arxiv.org/abs/2312.08935). All [not re-fetched]
- Llama 2 trains **two separate RMs (Helpfulness and Safety)**. At RL time it uses the safety RM score when the prompt is tagged unsafe or the safety score falls below a threshold (0.15), and otherwise the helpfulness score, with whitening — [Touvron et al., arXiv 2307.09288](https://arxiv.org/abs/2307.09288) [not re-fetched; threshold should be spot-checked]
- Safe RLHF separates a reward model (helpfulness) from a cost model (harmlessness) and solves a constrained (Lagrangian) PPO problem on BeaverTails-style dual annotations — [Dai et al., arXiv 2310.12773](https://arxiv.org/abs/2310.12773) [not re-fetched]
- ArmoRM: 19 objective heads (HelpSteer, UltraFeedback, BeaverTails safety, code, and others) combined by a prompt-conditioned gating layer into one score. 8B, Llama 3 license, RewardBench 89.0 — [ArmoRM card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1); [Wang et al., arXiv 2406.12845](https://arxiv.org/abs/2406.12845) [card verified]

### Inferences
- **Feasibility at small scale:**
  - A pointwise GenRM (P("Yes") from a 0.5-1.5B LM fine-tuned on HH) is trainable, but CoT GenRMs at 1.5B are unlikely to be reliable. Each PPO step would need an extra generation pass per rollout, which multiplies rollout cost.
  - A strong external judge served with vLLM (7-8B) is feasible as the **evaluation** gold or judge but expensive inside the PPO loop.
  - Pairwise judges need position-swap averaging to counter position bias, and a pointwise conversion (for example, comparing against a fixed reference response) to work with PPO.
- **Most testable multi-objective experiment:** HH-RLHF ships separate `helpful-base` / `helpful-online` / `helpful-rejection-sampled` and `harmless-base` splits. Train a helpful RM and a harmless RM at 0.5-1.5B, then compare (a) a single RM on the pooled data, (b) a Llama-2-style piecewise combination, (c) a Safe-RLHF-style Lagrangian constraint on the harmless score, and (d) Moskovitz-style constraints at proxy points. Measure with a gold helpfulness RM and a gold safety signal.
- PRMs are a poor fit for HH or TL;DR, which have no step structure. Skip them unless the team adds a math task such as GSM8K.

### Gaps
- No paper was found that compares GenRMs with BT RMs specifically at 0.5-1.5B inside a PPO loop. Cost figures (GPU-hours per PPO step with a GenRM) were not found.
- The exact Llama 2 safety threshold and margin values were not re-fetched.

---

## Q4. RM training details: margin loss, pairwise vs K-way loss (InstructGPT's C(K,2) batching), label smoothing, RM size relative to policy, and RewardBench / RewardBench 2 for evaluation

### Takeaway
InstructGPT puts all C(K,2) comparisons from one prompt (K = 4-9) into the same batch as a single element. This both speeds training and prevents overfitting, and it is the main detail worth reproducing. Margin terms (Llama 2), label smoothing or flipping, and reward centering are cheap ablations. RewardBench 2 (accuracy in a best-of-4 format) is now the standard offline RM metric and tracks BoN better than PPO outcomes, so RM accuracy gains still have to be validated downstream.

### Cited Findings
- InstructGPT RM: a 6B RM (not 175B, which was unstable) trained on K = 4 to 9 ranked responses per prompt. All C(K,2) pairs from a prompt are treated as **one batch element**, giving a single forward pass per completion. Shuffling pairs independently caused overfitting after one epoch. Loss: -1/C(K,2) * E[log sigma(r(x,y_w) - r(x,y_l))], with the RM normalized so labeler demos average 0 — [Ouyang et al., arXiv 2203.02155](https://arxiv.org/abs/2203.02155) [not re-fetched; widely reproduced]
- K-wise theory: the MLE under Plackett-Luce K-wise comparisons, or its split into pairwise terms, converges, and pairwise splitting is consistent but less efficient than the full PL likelihood — [Zhu, Jordan, Jiao, arXiv 2301.11270](https://arxiv.org/abs/2301.11270) [not re-fetched]
- Llama 2 margin loss: L = -log sigma(r_c - r_r - m(r)), where m is a discrete function of the annotator's preference strength ("significantly better", "slightly better", and so on). It helps most on clearly separable pairs — [Touvron et al., arXiv 2307.09288](https://arxiv.org/abs/2307.09288) [not re-fetched]
- "Secrets of RLHF Part II": measure preference strength with an ensemble of RMs, then flip or label-smooth the low-confidence or incorrect pairs and add an adaptive margin plus contrastive learning. This improves RM generalization and RLHF stability on HH-RLHF — [Wang et al., arXiv 2401.06080](https://arxiv.org/abs/2401.06080) [not re-fetched]
- TRL's current `RewardTrainer` / `RewardConfig` (docs read 2026-12):
  - Uses the plain BT loss. Dataset format is `chosen` / `rejected`, with optional `prompt`.
  - `center_rewards_coefficient` (recommended 0.01, from Eisenstein et al.) is the RM-specific regularizer exposed.
  - `label_smoothing_factor` appears in the config signature (inherited from TrainingArguments). Its effect on the BT loss is not documented on the page.
  - Defaults: lr 1e-4, `max_length` 1024, `disable_dropout=True`, `gradient_checkpointing=True`, bf16.
  - PEFT must include `modules_to_save=["score"]`.
  - Logs accuracy, margin, and min/mean/max reward.
  - The current docs **do not mention a per-example `margin` column** (older TRL versions supported one). A margin loss or K-way batching needs a custom `compute_loss` — [TRL RewardTrainer docs](https://huggingface.co/docs/trl/main/en/reward_trainer) [verified]
- RM size vs policy, in Gao's synthetic setting: larger proxy RMs give better gold scores and less goodharting. Under about 2k comparisons, all sizes are at chance. The proxy-gold gap is about the same for 1.2B and 6B policies — [Gao et al.](https://arxiv.org/abs/2210.10760) [verified]
- RewardBench (v1): accuracy on chosen/rejected pairs across Chat, Chat-Hard, Safety, and Reasoning, plus prior sets — [Lambert et al., arXiv 2403.13787](https://arxiv.org/abs/2403.13787) [not re-fetched]
- RewardBench 2 (AI2, Jun 2025; ICLR 2026 as "RewardEval"): top models score **about 20 points lower than on RewardBench v1**. The authors report that it is highly correlated with downstream BoN performance and gives a helpful signal for PPO. They also warn that the best RM for RLHF "is dependent on one's training setup" and a top score does not guarantee a strong post-RLHF policy — [arXiv 2506.01937](https://arxiv.org/abs/2506.01937); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008221). A third-party summary reports Pearson r = 0.87 against BoN performance (not confirmed in the paper) — [alphaXiv](https://alphaxiv.org/overview/2506.01937v1)
  - Format detail [not re-fetched]: RB2 uses 1 chosen vs 3 rejected responses (random baseline 25%) across Factuality, Precise IF, Math, Safety, Focus, and Ties — [arXiv 2506.01937](https://arxiv.org/abs/2506.01937)
- PPE reports that among top models, RewardBench v1 score is now **negatively** correlated with downstream RLHF performance — [Frick et al., PPE, arXiv 2410.14872](https://arxiv.org/html/2410.14872v2)

### Inferences
- **Cheap, low-risk RM-training ablations at 0.5-1.5B:**
  1. InstructGPT K-way batching vs i.i.d. shuffled pairs. HH-RLHF is pairwise, so K-way needs synthetic K-sample rankings from the gold RM, which the Gao setup provides naturally.
  2. Margin from gold-score differences, replacing Llama 2's annotator scale.
  3. Label smoothing at eps = 0.05-0.1, or Secrets-II-style flipping of ensemble-disagreement pairs.
  4. `center_rewards_coefficient=0.01`.
  5. RM size 0.5B vs 1.5B with a fixed policy.
- **Evaluation stack:**
  - In-distribution held-out accuracy.
  - RewardBench 2 accuracy, overall and per subset. A 0.5-1.5B HH-trained RM will score low, so compare deltas, not absolute numbers.
  - The downstream gold-vs-sqrt(KL) curve, which is the metric that matters.

### Gaps
- No direct 2025-2026 study was found that isolates K-way vs pairwise batching at small scale.
- The exact semantics of TRL's `label_smoothing_factor` for RewardTrainer were not confirmed.
- No sourced rule of thumb for RM size relative to policy beyond Gao and InstructGPT (6B RM for a 175B policy).

---

## Q5. Off-the-shelf strong RMs usable as "gold" judges: sizes and licenses

### Takeaway
Skywork-Reward-V2 (Jul 2025, Apache-2.0 per its model card, 0.6B-8B on Qwen3 and Llama-3.x) is the best gold-RM choice for a student budget. Its 4B/8B Qwen3 and Llama-3.1-8B variants are much stronger than any 0.5-1.5B proxy, and they load as plain `AutoModelForSequenceClassification`. ArmoRM-8B (Llama 3 license, multi-objective) and InternLM POLAR (1.8B/7B) are alternatives.

### Cited Findings
- **Skywork-Reward-V2** (July 2025): eight BT RMs trained on 26M curated preference pairs from a 40M-pair pool. The card states that the repository, weights included, is under **Apache 2.0** and that the Qwen3-derived models may be used commercially. Usage: `AutoModelForSequenceClassification`, `num_labels=1`, reward = `logits[0][0]`, no system prompt, strip a duplicated BOS, and up to 16k tokens. SGLang `--is-embedding` is suggested for high-throughput scoring — [HF card, Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B); [paper, arXiv 2507.01352](https://arxiv.org/abs/2507.01352) [verified]
  - Scores (RB v1 / RB v2 / PPE-Pref / RM-Bench / JudgeBench) — [HF card](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B):
    - Qwen3-0.6B: 85.2 / 61.3 / 65.3 / 74.4 / 67.6
    - Qwen3-1.7B: 90.3 / 68.3 / 67.6 / 78.7 / 72.9
    - Qwen3-4B: 93.4 / 75.5 / 69.5 / 81.6 / 69.3
    - Qwen3-8B: 93.7 / 78.2 / 70.6 / 82.6 / 73.4
    - Llama-3.2-1B: 89.9 / 64.3 / 66.6 / 76.4 / 65.0
    - Llama-3.2-3B: 93.0 / 74.7 / 69.1 / 81.1 / 69.2
    - Llama-3.1-8B: 96.4 / **84.1** / 77.3 / 92.8 / 80.0
    - Llama-3.1-8B-40M: 97.8 / 86.5 / 79.8 / 96.0 / 83.4. Experimental, research-only; about one-third of its pairs were flipped.
  - License caveat (inference): the Llama-based variants are presumably also bound by Meta's Llama 3.x community license, so check each card.
- **ArmoRM-Llama3-8B-v0.1** (RLHFlow): 8B, **Llama 3 license**, 19 objectives with a gating layer, RewardBench 89.0 (Chat 96.9, Chat-Hard 76.8, Safety 92.2, Reasoning 97.3). Requires `trust_remote_code=True`. Exposes per-objective rewards, which are useful as separate gold helpfulness and gold safety signals — [HF card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) [verified]
- **InternLM POLAR** (Jul 2025): RMs "pre-trained as policy discriminators", in 1.8B and 7B with base and fine-tuned checkpoints. The authors report STEM preference accuracy rising from 54.8% to 81.0% against SOTA baselines. **License not confirmed** in this session — [GitHub](https://github.com/internlm/polar); [HF POLAR-1_8B](https://huggingface.co/internlm/POLAR-1_8B); [HF POLAR-7B](https://huggingface.co/internlm/POLAR-7B); [arXiv 2507.05197](https://arxiv.org/abs/2507.05197)
- Earlier options [not re-fetched]: Skywork-Reward v1 (Gemma-2-27B, Llama-3.1-8B; Oct 2024) — [arXiv 2410.18451](https://arxiv.org/abs/2410.18451). InternLM2-Reward 1.8B/7B/20B — [InternLM2 report, arXiv 2403.17297](https://arxiv.org/abs/2403.17297). Licenses not re-checked.
- The Skywork-Reward-V2-Qwen3-1.7B checkpoint has already been fine-tuned into downstream RMs (for example LARK-Lab/CodeScaler-1.7B, MIT on its own card), which shows the base weights are practical to fine-tune — [HF commit](https://huggingface.co/LARK-Lab/CodeScaler-1.7B/commit/5bf8b6144b47d043c57cdad197fa558f8a42d5e9)

### Inferences
- **Recommended gold setup:**
  - Gold: Skywork-Reward-V2-Llama-3.1-8B (RB2 84.1). If memory or licensing matters, use Skywork-Reward-V2-Qwen3-8B (RB2 78.2, Apache-2.0).
  - Proxies: 0.5B-1.5B RMs trained on gold-labeled pairs of the SFT policy's samples. At bf16, an 8B scorer needs about 16 GB, so it fits beside a 1B policy, its reference model, a value model, and the proxy RM on one 80 GB GPU. On 40 GB A100s, put the gold scorer on its own GPU or score offline.
  - To keep the gold-proxy capability gap Gao relies on, do **not** use Skywork-V2-0.6B or 1.7B as gold when the proxies are the same size.
- A secondary "gold" from a different family (ArmoRM-8B or POLAR-7B) guards against conclusions specific to a single gold RM. This echoes the Eisenstein shared-error concern at the evaluation level.
- Use ArmoRM's safety objective (BeaverTails) as the gold harmlessness signal for the helpful/harmless split experiments in Q3.

### Gaps
- POLAR and InternLM2-Reward licenses were not confirmed. The Llama-based Skywork-V2 variants' combined license (Apache-2.0 plus the Llama community license) was not confirmed.
- No live check of the current RewardBench 2 leaderboard (late 2026) was done. Newer RMs released after mid-2025 may outrank Skywork-V2 at the 1-8B scale.
