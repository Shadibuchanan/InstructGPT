# Direct (RL-free) Preference Optimization as an Alternative to InstructGPT's PPO-RLHF Stage

Scope: offline and online/iterative direct preference methods that a student team could test against a small InstructGPT-style baseline (0.5B-1.5B models, HH-RLHF or TL;DR, 1-4 A100/H100). Research date: 2026-12-02.

Note on verification. Items marked **[verified]** were read in this session (arXiv abstract pages, TRL v1.19.0 docs, HF blog). Items marked **[paper, not re-fetched]** are cited to the primary arXiv paper, but the specific detail (a hyperparameter value or a number from the paper body) comes from prior knowledge of the paper and was not re-read this session. The report writer should treat those numbers as "check before quoting".

---

## Q1. Offline direct methods (DPO, IPO, KTO, ORPO, SimPO, cDPO/robust DPO, beta-DPO, R-DPO, and 2025-2026 variants): core idea, what each fixes, key hyperparameters

### Takeaway
All of these methods replace PPO's reward model + value model + on-policy RL loop with a supervised classification-style loss on a fixed preference dataset. They differ mainly in (a) the link function (sigmoid vs squared vs hinge vs prospect-theoretic), (b) whether a reference model is needed (DPO/IPO/KTO need one; ORPO/CPO/SimPO do not), and (c) the extra term added to fix a known DPO pathology: overfitting with deterministic preferences (IPO), label noise (cDPO/rDPO/UDPO), length exploitation (R-DPO, LD-DPO, SimPO), a fixed β (beta-DPO), or falling chosen likelihood (DPOP, RPO/NLL term). For a semester project, DPO (sigmoid) plus 2-3 variants that are one config flag away in TRL (IPO, robust, SimPO-style length norm, LD-DPO, NLL/"sft" mixing) is the cheapest high-value comparison.

### Cited Findings

**DPO (Rafailov et al., 2023)**
- DPO reparameterizes the reward model so the optimal KL-regularized RLHF policy can be extracted in closed form, which turns RLHF into a simple classification loss with no sampling from the LM during training. The authors report it matches or beats PPO-RLHF on summarization and single-turn dialogue and beats PPO at sentiment control. **[verified]** — [TRL DPO docs quoting the DPO abstract](https://huggingface.co/docs/trl/dpo_trainer); [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)
- Loss: L = -E[log σ(β(log πθ(y+|x)/πref(y+|x) - log πθ(y-|x)/πref(y-|x)))]. β (default 0.1 in TRL) controls deviation from the reference; higher β keeps the policy closer to the reference. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- TRL's own docs note that in practice DPO widens the margin "by suppressing the likelihood of dispreferred completions rather than by increasing the likelihood of preferred ones." This is the likelihood-displacement issue covered in Q3. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- TRL DPOConfig defaults (v1.19.0): learning_rate 1e-6, beta 0.1, max_length 1024, num_train_epochs 3, disable_dropout True, gradient_checkpointing True, bf16 True. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)

**IPO (Azar et al., 2023, "A General Theoretical Paradigm to Understand Learning from Human Preferences", ΨPO)**
- The IPO authors argue that DPO's logit (Bradley-Terry) transform can overfit, and they propose an identity transform that optimizes preferences directly. In TRL it is `loss_type="ipo"`, and `beta` is reinterpreted as the regularization parameter τ. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer); [arXiv 2310.12036](https://arxiv.org/abs/2310.12036)
- Mechanism: when preferences are deterministic (p(y+ > y-) = 1, which is common when each pair has one label), the BT/sigmoid objective drives the log-ratio margin to infinity, and the KL regularizer stops constraining it. IPO instead regresses the margin toward a finite target 1/(2τ) with a squared loss. **[paper, not re-fetched]** — [arXiv 2310.12036](https://arxiv.org/abs/2310.12036)

**cDPO / Robust DPO / UDPO (label-noise fixes)**
- Robust DPO (rDPO, Chowdhury et al. 2024) gives an unbiased DPO loss under noisy preferences. In TRL it is `loss_type="robust"`, with `label_smoothing` = flip probability ε in [0, 0.5); the paper's typical value is 0.1. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer); [arXiv 2403.00409](https://arxiv.org/abs/2403.00409)
- cDPO ("conservative DPO", Mitchell 2023 note) is the label-smoothed variant: it mixes the sigmoid loss for (y+, y-) and (y-, y+) with weight ε. In older TRL it was obtained with `loss_type="sigmoid"` plus `label_smoothing>0`. **[paper, not re-fetched]**. In the v1.19.0 DPOConfig, `label_smoothing` is documented only for robust, UDPO and EXO, so check whether sigmoid + label_smoothing still gives cDPO. **[verified: docs wording]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- **New (2026): UDPO** (arXiv 2607.03248) is an unbiased DPO loss under noisy preferences that, unlike `robust`, stays unbiased when the flip probability is overestimated. It is in TRL as `loss_type="udpo"`, using `label_smoothing` for ε; the paper recommends a = ε/(1-ε) = 0.8, i.e. ε = 4/9. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)

**KTO (Ethayarajh et al., 2024)**
- KTO uses a prospect-theoretic (Kahneman-Tversky) value function over *unpaired* binary "desirable/undesirable" labels, so it does not need preference pairs. It has separate weights for desirable vs undesirable examples (λ_D, λ_U) and a reference point estimated from the policy/reference KL. The paper reports KTO matching or exceeding DPO from 1B to 30B parameters. **[paper, not re-fetched]** — [arXiv 2402.01306](https://arxiv.org/abs/2402.01306)
- In TRL v1.19.0, `KTOTrainer` is listed under stable "Offline methods" alongside SFT and DPO. The TRL v1.0 blog (Mar 31, 2026) had named KTO as a candidate for graduation to stable. **[verified]** — [TRL index](https://huggingface.co/docs/trl/index); [TRL v1.0 blog](https://huggingface.co/blog/trl-v1)
- TRL v1.13.0 (Sep 10, 2026) vendored the fused KTO loss from Liger-Kernel v0.8.2 into `trl.losses`, with behavior unchanged. **[verified, aggregator]** — [ai-tldr summary of TRL v1.13.0](https://ai-tldr.dev/releases/huggingface-trl-v1-13-0/)

**ORPO (Hong et al., 2024) and CPO (Xu et al., 2024)**
- ORPO is reference-free and "monolithic": it folds preference alignment into SFT by adding an odds-ratio penalty λ·(-log σ(log odds(y+) - log odds(y-))) to the NLL loss on y+, so there is no separate SFT stage and no reference model. The key hyperparameter is λ (TRL calls it `beta`). **[paper, not re-fetched]** — [arXiv 2403.07691](https://arxiv.org/abs/2403.07691)
- CPO (Contrastive Preference Optimization, from machine translation) drops the reference model from DPO and adds an NLL/BC term on chosen responses. In TRL, `CPOTrainer` also hosts SimPO (`loss_type="simpo"`) and CPO-SimPO. **[paper, not re-fetched]** — [arXiv 2401.08417](https://arxiv.org/abs/2401.08417)
- TRL status: ORPO and CPO are in **experimental** (`trl.experimental`) as of v1.0 and v1.19.0. **[verified]** — [TRL index](https://huggingface.co/docs/trl/index); [TRL v1.0 blog](https://huggingface.co/blog/trl-v1)

**SimPO (Meng et al., 2024)**
- SimPO uses the *length-normalized average log-probability* as the implicit reward (no reference model) and adds a target reward margin γ to the Bradley-Terry objective. It reports up to +6.4 points on AlpacaEval 2 and +7.5 on Arena-Hard over DPO "without substantially increasing response length", and dropping the reference model makes it more compute- and memory-efficient. **[verified]** — [arXiv 2405.14734](https://arxiv.org/abs/2405.14734)
- Hyperparameters: β is much larger than in DPO (roughly 2-10), with γ/β ≈ 0.5 in the authors' recommended settings, and the learning rate is very sensitive (around 3e-7 to 1e-6). **[paper/repo, not re-fetched]** — [arXiv 2405.14734](https://arxiv.org/abs/2405.14734)
- TRL v1.19.0 DPOTrainer exposes SimPO's length normalization as `loss_type="sigmoid_norm"` (which still uses a reference model). The fully reference-free SimPO lives in the experimental CPOTrainer. **[verified for sigmoid_norm]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)

**beta-DPO (Wu et al., 2024)**
- β-DPO calibrates β dynamically at the batch level from the implicit reward margin of the data (larger β for high-margin, low-noise batches) and adds β-guided data filtering. It targets DPO's sensitivity to a single fixed β across heterogeneous data. It is not a TRL loss_type. **[paper, not re-fetched]** — [arXiv 2407.08639](https://arxiv.org/abs/2407.08639)
- TRL OnlineDPOConfig accepts `beta` as a list, giving a per-epoch β schedule, which is a crude form of β scheduling. **[verified]** — [TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer)

**Length-regularized DPO (R-DPO, Park et al., 2024) and LD-DPO**
- R-DPO adds a length term α(|y+| - |y-|) inside the DPO sigmoid, which disentangles length from quality. The paper shows DPO exploits verbosity much as RLHF does. **[paper, not re-fetched]** — [arXiv 2403.19159](https://arxiv.org/abs/2403.19159)
- LD-DPO (length desensitization) is in TRL as `ld_alpha` ∈ [0, 1], which down-weights the log-probabilities of the "verbose" tokens beyond the shared length. 1.0 means no weighting; 0.0 masks tokens beyond the shared length. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)

**Other offline variants available as one-line TRL flags (v1.19.0)** **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- `hinge` (RSO/SLiC), `exo_pair` (EXO, reverse-KL), `nca_pair` (NCA, absolute likelihood), `bco_pair` (BCO), `sppo_hard` (hard-label SPPO approximation), `aot`/`aot_unpaired` (optimal-transport distributional alignment), `apo_zero`/`apo_down` (anchored objectives), `discopop` (LLM-discovered loss; `discopop_tau=0.05`), `sft` (NLL).
- Multi-loss combinations: `loss_type=["sigmoid","bco_pair","sft"]` with `loss_weights=[0.8,0.2,1.0]` (MPO recipe). This is how to add an NLL anchor to DPO, in the style of RPO/DPOP, now that there is no dedicated `rpo_alpha` field in DPOConfig.
- `f_divergence_type` ∈ {reverse_kl, forward_kl, js_divergence, alpha_divergence} (f-DPO). `use_weighting=True` gives WPO-style off-policy reweighting. `sync_ref_model=True` with `ref_model_mixup_alpha=0.6` and `ref_model_sync_steps=512` gives TR-DPO, which periodically updates the reference model.
- "BEMA for Reference Model" is listed as an experimental TRL feature. **[verified: listing only]** — [TRL index](https://huggingface.co/docs/trl/index)

**2025-2026 variants (author claims, mostly 7-9B evaluations)**
- Surveys: "A Survey of Direct Preference Optimization" (Mar 2025) organizes variants by data strategy, learning framework, constraint mechanism and model property, and includes an empirical comparison. A Jan 2026 paper gives a theoretical unification of IPO/KTO/SimPO/ORPO. **[verified: search snippets]** — [arXiv 2503.11701](https://arxiv.org/abs/2503.11701); [arXiv 2601.06108](https://arxiv.org/html/2601.06108v1); [arXiv 2410.15595 (v3, Jul 2025)](https://arxiv.org/html/2410.15595v3)
- RePO (Mar 2025): ReLU-based preference optimization with a single hyperparameter; reported to beat DPO and SimPO on AlpacaEval 2 and Arena-Hard. **[search snippet]** — [arXiv 2503.07426](https://arxiv.org/abs/2503.07426)
- Uni-DPO (ICLR 2026): dynamic, quality- and difficulty-aware weighting of preference pairs; authors report consistent gains over DPO and SimPO. **[search snippet]** — [arXiv 2506.10054](https://arxiv.org/html/2506.10054)
- ξ-DPO (May 2026): SimPO-style ratio reward margin designed to remove SimPO's hyperparameter tuning; reported to beat SimPO's best-tuned configuration. **[search snippet]** — [arXiv 2605.10981](https://arxiv.org/html/2605.10981v2)
- AdaDPO (May 2026): self-adaptive DPO with balanced gradient updates; on Llama-3-8B-Instruct it reports a higher length-controlled win rate than DPO in 81% of hyperparameter combinations, which suggests better hyperparameter robustness. **[search snippet]** — [arXiv 2605.28440](https://arxiv.org/abs/2605.28440)
- DPO with penalization (Jun 2026): reports 5.3%/4.4% relative LC-win-rate gains on AlpacaEval 2 over DPO, SimPO and AlphaDPO. **[search snippet]** — [arXiv 2606.12505](https://arxiv.org/html/2606.12505)
- LSC-DPO (Oct 2026): learning-signal-controlled DPO; reports improvements over DPO on AlpacaEval 2, MT-Bench, and **Anthropic-HH**. Its HH result makes it the most directly relevant 2026 variant for an HH-based project. **[search snippet]** — [arXiv 2610.07592](https://arxiv.org/html/2610.07592v1)

### Inferences
- For a student team, the cheapest controlled comparison is a single TRL `DPOTrainer` script that sweeps `loss_type` over {sigmoid, ipo, robust/udpo, sigmoid_norm, sigmoid+sft} and `ld_alpha`, holding data, SFT checkpoint and compute fixed. That covers the DPO, IPO, cDPO/rDPO, SimPO-style length-norm, LD-DPO and RPO-style families with no new code. ORPO and reference-free SimPO need the experimental trainers. KTO is stable and can be run from the same HH pairs by splitting chosen = desirable and rejected = undesirable.
- None of the 2025-2026 variants found has been independently replicated at 0.5B-1.5B on HH or TL;DR. They are best framed as an optional "newest variant" arm (e.g., LSC-DPO or AdaDPO), not as the baseline.
- R-DPO and beta-DPO are not first-class TRL options. Implementing them means about 10 lines in a custom loss, which is a reasonable student task.

### Gaps
- I did not re-read the IPO, KTO, ORPO, CPO, β-DPO or R-DPO papers this session. The exact recommended hyperparameter values for those (e.g., ORPO λ, KTO λ_D/λ_U, R-DPO α, SimPO β/γ) should be checked against the papers or repos before quoting.
- The 2026 variant claims come from search-result snippets, not full papers. Model scales, seeds and baseline tuning are unverified.
- Not confirmed: whether `label_smoothing` still produces cDPO with `loss_type="sigmoid"` in TRL v1.19.0.

---

## Q2. Online and iterative DPO (OAIF/online DPO, iterative DPO with an RM, self-rewarding, SPPO, Nash-MD, XPO): comparison with offline DPO and PPO; online-vs-offline evidence

### Takeaway
The best-supported finding through 2024-2026 is that **on-policy sampling, not the RL machinery itself, accounts for most of PPO's advantage over offline DPO**. Online/iterative DPO, which samples from the current policy, labels pairs with an RM or judge, and applies the DPO loss, recovers much of the gap at lower cost than PPO. Well-tuned PPO can still win on some tasks, notably code and math. For a small-scale InstructGPT replication, "SFT → RM (already needed for PPO) → online DPO with that RM" is the most direct apples-to-apples comparison against PPO.

### Cited Findings
- **OAIF / online DPO (Guo et al., 2024):** On each iteration, sample two responses from the current model and have an LLM annotator pick the preferred one; then apply a DAP loss (DPO/IPO/SLiC). The authors argue offline DAP is off-policy because the dataset responses come from a different model and the model evolves during training. In human evaluation, OAIF outperforms both offline DAP and RLHF, and the feedback is controllable via annotator prompts. **[verified]** — [TRL Online DPO docs quoting the abstract](https://huggingface.co/docs/trl/online_dpo_trainer); [arXiv 2402.04792](https://arxiv.org/abs/2402.04792)
- **Tang et al. (2024), "Understanding the performance gap between online and offline alignment algorithms":** In controlled ablations, data coverage and data quality alone do not convincingly explain the gap. Offline algorithms get *better at pairwise classification but worse at generation*, while online algorithms are the reverse. The gap persists for contrastive and non-contrastive losses and does not close when the policy is scaled up. The authors conclude that on-policy sampling plays a "pivotal role" and that offline alignment faces fundamental challenges. **[verified]** — [arXiv 2405.08448](https://arxiv.org/abs/2405.08448)
- **Xu et al. (2024), "Is DPO Superior to PPO for LLM Alignment?" (ICML 2024):** Their theoretical and empirical analysis finds DPO "may have fundamental limitations." The paper identifies key factors for PPO's performance, and PPO outperforms the other alignment methods in all cases across dialogue-to-code testbeds, including state-of-the-art results on competitive code. **[verified]** — [arXiv 2404.10719](https://arxiv.org/abs/2404.10719). The specific limitation (DPO can assign high probability to out-of-distribution responses not covered by the preference data, and benefits from SFT on in-distribution data and iterative/on-policy data), and the named PPO factors (advantage normalization, large batch size, EMA reference update), are from the paper body. **[paper, not re-fetched]**
- **Ivison et al. (2024), "Unpacking DPO and PPO":** Preference data quality matters most (up to +8% on instruction following/truthfulness), then the learning algorithm (PPO beats DPO by up to 2.5% on math and 1.2% on general tasks), then reward model scale (up to +5% on math, marginal elsewhere), then extra unlabeled prompts. **[verified]** — [arXiv 2406.09279](https://arxiv.org/abs/2406.09279)
- **Asynchronous off-policy RLHF (Noukhovitch et al., 2024):** Among the RLHF algorithms tested, online DPO was the *most robust to off-policy data*, and its robustness grows with policy scale. Asynchronous training reached final performance about 40% faster for an 8B chatbot and about 70% faster for Rho-1B on GSM8k, at matched accuracy. **[verified]** — [arXiv 2410.18252](https://arxiv.org/abs/2410.18252)
- **Tajwar et al. (2024):** Preference fine-tuning benefits from on-policy sampling and from "negative gradient"/mode-seeking objectives, which supports online contrastive methods over pure offline maximum likelihood. **[paper, not re-fetched]** — [arXiv 2404.14367](https://arxiv.org/abs/2404.14367)
- **Iterative DPO with a reward model:** Xiong et al. give a theory and practice for iterative/online DPO under a KL constraint (batch-wise: generate → label with RM → DPO → repeat). The "RLHF Workflow" recipe (Dong et al.) builds on it. **[paper, not re-fetched]** — [arXiv 2312.11456](https://arxiv.org/abs/2312.11456); [arXiv 2405.07863](https://arxiv.org/abs/2405.07863)
- **Self-Rewarding LMs (Yuan et al., 2024):** The model judges its own samples (LLM-as-a-judge prompting) to build DPO pairs for the next iteration. This was demonstrated on Llama-2-70B and depends on a strong base model to be a usable judge. **[paper, not re-fetched]** — [arXiv 2401.10020](https://arxiv.org/abs/2401.10020)
- **SPPO (Wu et al., 2024):** A self-play game formulation that iteratively approximates the Nash equilibrium of a general (non-BT) preference model. It pushes chosen rewards toward +1/2 and rejected toward -1/2. TRL offers only a hard-label approximation, `loss_type="sppo_hard"`, inside the offline DPOTrainer. **[verified for TRL description]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer); [arXiv 2405.00675](https://arxiv.org/abs/2405.00675)
- **Nash-MD (Munos et al., 2023):** Nash learning from human feedback. It learns a preference model and finds the Nash equilibrium via mirror descent against a geometric mixture of the current policy and the reference. **[paper, not re-fetched]** — [arXiv 2312.00886](https://arxiv.org/abs/2312.00886)
- **XPO (Xie et al., 2024, "Exploratory Preference Optimization"):** Online DPO plus an optimism/exploration bonus (weighted by α) that encourages the policy to explore beyond the reference's support, with provable sample-efficiency guarantees. **[paper, not re-fetched]** — [arXiv 2405.21046](https://arxiv.org/abs/2405.21046). XPO is described in TRL docs as experimental, and its API "may change without notice." **[verified: search snippet]** — [TRL XPO docs (main)](https://huggingface.co/docs/trl/main/en/xpo_trainer)
- **Overoptimization in direct alignment:** Rafailov et al. (2024) show that direct alignment algorithms (DPO, IPO, SLiC) also exhibit reward over-optimization, with Goodhart-like degradation at larger KL budgets, much like classic RLHF. The experiments use Pythia on TL;DR, which is directly relevant to small-scale work. **[paper, not re-fetched]** — [arXiv 2406.02900](https://arxiv.org/abs/2406.02900)

### Inferences
- Online and offline DPO differ in data distribution, not in loss. A clean student experiment holds the loss fixed (DPO sigmoid) and varies only the source of pairs: (i) static HH pairs, (ii) pairs sampled once from the SFT model and labeled by the RM (on-policy, one round), (iii) 2-4 rounds of iterative DPO, (iv) fully online DPO (OnlineDPOTrainer). Tang et al.'s result predicts a monotonic improvement in generation quality with policy-pair freshness, which is a testable claim at 0.5B-1.5B.
- Because InstructGPT already trains an RM for PPO, online DPO reuses that RM, so the PPO-vs-online-DPO comparison isolates "RL optimizer vs contrastive loss on on-policy pairs" with shared reward signal.
- Self-rewarding LMs are a poor fit below about 7B because the judge quality of 0.5B-1.5B models is weak. Use the trained RM, or a small external judge such as a PairRM-style model, instead.

### Gaps
- I did not find a source re-checking Xu et al.'s or Tang et al.'s conclusions specifically at 0.5B-1.5B with Qwen2.5/Qwen3/Llama-3.2/SmolLM.
- XPO and Nash-MD reported numbers were not re-verified this session.
- The asynchronous-RLHF abstract names LLaMA-3.1-8B and Rho-1B. I believe the paper body also reports Pythia/TL;DR experiments, but I did not verify this.

---

## Q3. Known failure modes: likelihood displacement / chosen-likelihood decrease, length exploitation, overfitting with deterministic preferences, distribution shift

### Takeaway
Four failure modes are well documented, and each has a cheap mitigation that is testable at small scale:
- **Likelihood displacement:** DPO lowers the likelihood of *both* responses and can shift mass to semantically opposite outputs. Mitigate with an NLL/"sft" term, DPOP, or by filtering near-duplicate pairs by CHES.
- **Length exploitation:** Mitigate with R-DPO, LD-DPO, SimPO normalization, and length-controlled evaluation.
- **Deterministic-preference overfitting:** Mitigate with IPO, label smoothing/robust losses, early stopping, or a larger β.
- **Off-policy distribution shift:** Mitigate with online/iterative DPO, WPO weighting, or a reference model refreshed via TR-DPO.

### Cited Findings
- **Likelihood displacement (Razin et al., 2024):** The likelihood of preferred responses often *decreases* during DPO. Mass can move to responses with the opposite meaning: training to prefer "No" over "Never" can sharply raise P("Yes"). In refusal training, this cut Llama-3-8B-Instruct's refusal rate from 74.4% to 33.4%. The cause is preference pairs whose responses have similar hidden embeddings, measured by the CHES (centered hidden embedding similarity) score. Filtering high-CHES pairs mitigates it. **[verified]** — [arXiv 2410.08847](https://arxiv.org/abs/2410.08847)
- TRL's DPO documentation itself states that DPO in practice widens the margin mostly by suppressing the rejected completion rather than raising the chosen one, and it logs `logps/chosen` and `logps/rejected` for monitoring. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- DPO-Positive (DPOP, "Smaug") adds a penalty when the chosen log-ratio drops below the reference, to prevent chosen-likelihood decrease. RPO/iterative RPO adds an NLL term on the chosen response. **[paper, not re-fetched]** — [arXiv 2402.13228](https://arxiv.org/abs/2402.13228); [arXiv 2404.19733](https://arxiv.org/abs/2404.19733). In TRL v1.19.0 the NLL term is available via a multi-loss `["sigmoid","sft"]`, and anchored objectives via `apo_zero`/`apo_down`. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- **Length exploitation:** R-DPO shows DPO, like RLHF, inflates response length to exploit length-correlated preferences, and adds an explicit length regularizer. **[paper, not re-fetched]** — [arXiv 2403.19159](https://arxiv.org/abs/2403.19159). Length correlations in RLHF more broadly are documented in [arXiv 2310.03716](https://arxiv.org/abs/2310.03716) **[paper, not re-fetched]**. SimPO length-normalizes the reward and claims its gains come without substantially increasing length. **[verified]** — [arXiv 2405.14734](https://arxiv.org/abs/2405.14734). Many 2025-2026 variants report AlpacaEval 2 *length-controlled* win rate for this reason. **[verified: snippets]** — [arXiv 2605.28440](https://arxiv.org/abs/2605.28440); [arXiv 2606.12505](https://arxiv.org/html/2606.12505)
- **Overfitting with deterministic preferences:** IPO's motivation is that the logit transform overfits. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer); [arXiv 2310.12036](https://arxiv.org/abs/2310.12036). Direct alignment algorithms over-optimize as the KL budget grows, analogous to RM over-optimization. **[paper, not re-fetched]** — [arXiv 2406.02900](https://arxiv.org/abs/2406.02900)
- **Label noise:** rDPO and UDPO address flipped labels (UDPO stays unbiased even if ε is overestimated). HH-RLHF is known to be noisy, so these are directly relevant. **[verified for loss descriptions]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- **Distribution shift / off-policy data:** Offline pairs come from a different model than the one being aligned, so alignment is inevitably off-policy. **[verified]** — [OAIF abstract via TRL docs](https://huggingface.co/docs/trl/online_dpo_trainer). Offline methods improve classification but not generation. **[verified]** — [arXiv 2405.08448](https://arxiv.org/abs/2405.08448). DPO can favor out-of-distribution responses. **[paper, not re-fetched]** — [arXiv 2404.10719](https://arxiv.org/abs/2404.10719). TRL offers WPO reweighting (`use_weighting`) and TR-DPO reference syncing as mitigations. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)

### Inferences
- Students should log, at a minimum, `logps/chosen`, `logps/rejected`, `rewards/margins`, mean response length, and KL to the reference. These turn the failure modes into measurable outcomes rather than anecdotes.
- HH-RLHF's harmless split is a natural small-scale testbed for the safety version of likelihood displacement (refusal-rate drop), because Razin et al.'s headline example is refusal training.

### Gaps
- I found no published CHES-filtering result at the 0.5B-1.5B scale. Whether the effect size holds for small models is open.

---

## Q4. Compute cost relative to PPO (models in memory, generation required or not)

### Takeaway
Offline DPO, IPO and KTO need two models (policy + frozen reference) and **no generation**. The reference can be precomputed, so only one model is in memory during training. ORPO, CPO and SimPO need only the policy. Online DPO, XPO and Nash-MD need policy + reference + RM/judge **plus generation**, but no value model. PPO (InstructGPT) needs policy, reference, reward model and value/critic **plus generation**. On 1-4 GPUs with 0.5B-1.5B models, every option fits. The practical cost driver is generation time for the online methods, which vLLM colocation largely solves.

### Cited Findings
- DPO is "computationally lightweight, eliminating the need for sampling from the LM during fine-tuning." **[verified]** — [DPO abstract via TRL docs](https://huggingface.co/docs/trl/dpo_trainer)
- `precompute_ref_log_probs=True` computes reference log-probs for the whole dataset before training, "as the reference model does not need to be kept in memory." With PEFT/LoRA, the reference is the base model with adapters disabled. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- The TRL v1.0 blog describes DPO-style methods as removing the need for a separate reward model, a value model, or online RL. **[verified]** — [TRL v1.0 blog](https://huggingface.co/blog/trl-v1)
- SimPO removes the reference model, which makes it more compute- and memory-efficient. **[verified]** — [arXiv 2405.14734](https://arxiv.org/abs/2405.14734)
- Online DPO requires generation from the policy and a reward function or model (`reward_funcs`), and it supports vLLM in `colocate` mode (sharing training GPUs, default `vllm_gpu_memory_utilization=0.55`) or `server` mode. The TRL quick-start (Qwen2-0.5B-Instruct with a 0.5B RM on UltraFeedback prompts) takes about 1 hour on 8 GPUs. **[verified]** — [TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer)
- InstructGPT-style PPO needs a value model; TRL v1.13.0 (Sep 2026) removed PPOTrainer, PPOConfig and value-head models. **[verified, aggregator]** — [ai-tldr summary of TRL v1.13.0](https://ai-tldr.dev/releases/huggingface-trl-v1-13-0/)

### Inferences
- Approximate per-step model count (forward/backward):
  - Offline DPO with precomputed reference: 1 model.
  - SimPO/ORPO: 1 model.
  - KTO: 2 models (policy + reference) unless the reference is precomputed.
  - Online DPO: 3 models (policy, reference, RM) plus generation.
  - PPO: 4 models (policy, reference, RM, critic) plus generation.
- At 1.5B in bf16, even 4 models fit on one 80GB GPU, so on this hardware the case for DPO is *simplicity, stability and wall-clock* (no generation), not feasibility.
- Using the same total GPU-hours for PPO and the direct methods would make for a fairer comparison than using the same number of steps.

### Gaps
- I found no published wall-clock benchmark comparing TRL DPO, Online DPO and PPO at 0.5B-1.5B on identical hardware. The team would need to measure it.

---

## Q5. Open-source implementations: TRL, OpenRLHF, verl (API state as of late 2026)

### Takeaway
As of TRL **v1.19.0** (late 2026, after the v1.0 release on Mar 31, 2026):
- **Stable:** SFT, DPO, KTO, RewardTrainer, GRPO/AsyncGRPO, RLOO.
- **Experimental:** OnlineDPOTrainer, ORPOTrainer and CPOTrainer, imported from `trl.experimental.*`.
- **Removed:** PPOTrainer (v1.13.0).
- **Absent from the v1.19.0 docs:** XPOTrainer and NashMDTrainer. Their pages exist only on `main`, so treat them as unstable or possibly removed.

This matters directly for an InstructGPT replication. If the team needs PPO from TRL, it must pin an older TRL version or use OpenRLHF/verl.

### Cited Findings
- The TRL v1.19.0 index taxonomy is as follows. **[verified]** — [TRL docs index](https://huggingface.co/docs/trl/index)
  - Stable online: AsyncGRPOTrainer, GRPOTrainer, RLOOTrainer.
  - Stable reward modeling: RewardTrainer.
  - Stable offline: SFTTrainer, DPOTrainer, KTOTrainer.
  - Experimental online: A2POTrainer, GMPOTrainer, OnlineDPOTrainer.
  - Experimental offline: BEMA for Reference Model, CPOTrainer, ORPOTrainer.
  - Neither section lists PPO, XPO or Nash-MD.
- TRL v1.0 (Mar 31, 2026) defined the stable surface (semantic versioning applies) as SFT, DPO, reward modeling, RLOO and GRPO plus close variants, with newer methods in `trl.experimental`. ORPO is imported from `trl.experimental`. KTO was a named graduation candidate. Trainers now subclass `Trainer` independently rather than sharing base classes. **[verified]** — [TRL v1.0 blog](https://huggingface.co/blog/trl-v1)
- TRL v1.13.0 (Sep 10, 2026) removed PPOTrainer, PPOConfig and value-head models (`modeling_value_head.py`). **[verified via aggregator only, not the official release notes]** — [ai-tldr summary](https://ai-tldr.dev/releases/huggingface-trl-v1-13-0/)
- The `xpo_trainer` docs page "doesn't exist in v1.19.0" but exists on `main`. **[verified]** — [TRL XPO docs](https://huggingface.co/docs/trl/xpo_trainer). Earlier (v0.26.x), XPOTrainer was moved to `trl.experimental.xpo` and NashMDTrainer to the experimental module. NashMD and XPO inherit from OnlineDPOTrainer. **[search snippets of release notes]** — [TRL releases](https://github.com/lvwerra/trl/releases); [TRL Nash-MD docs (main)](https://huggingface.co/docs/trl/main/en/nash_md_trainer)
- OnlineDPOTrainer import is `from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer`.
  - It takes a prompt-only dataset and `reward_funcs`, which can be a model, a path or a callable.
  - Supported losses are `sigmoid` and `ipo`.
  - Defaults: lr 5e-7, beta 0.1 (can be a per-epoch list), max_new_tokens 64, temperature 0.9.
  - Other options: `missing_eos_penalty` and `use_vllm` with colocate/server modes.
  - The original example script was removed after v1.10.0.
  - **[verified]** — [TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer)
- DPOTrainer (stable): the `loss_type` list, multi-loss weights, `ld_alpha`, `f_divergence_type`, `use_weighting` (WPO), `sync_ref_model` (TR-DPO), `precompute_ref_log_probs`, PEFT/QLoRA and VLM support are all described in Q1. `padding_free` is "temporarily unavailable" since the DPO refactor. The quick-start uses Qwen3-0.6B on `trl-lib/ultrafeedback_binarized`. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer)
- OpenRLHF and verl: **not verified this session.** From prior knowledge, OpenRLHF (Ray + vLLM + DeepSpeed) supports PPO, REINFORCE++, GRPO, RLOO, DPO/IPO/cDPO, KTO, iterative DPO and rejection sampling. verl (ByteDance/Volcengine, Ray + FSDP/Megatron + vLLM/SGLang) is PPO/GRPO-centric, with community recipes that include SPPO and online-DPO-style methods. **[unverified]** — [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF); [verl GitHub](https://github.com/volcengine/verl)

### Inferences
- A practical toolchain for a student team in late 2026:
  - TRL stable `DPOTrainer`/`KTOTrainer` for the offline arms.
  - TRL experimental `OnlineDPOTrainer` (pin the exact version, since experimental APIs change) for the online arm.
  - OpenRLHF or verl, or a pinned pre-v1.13 TRL, for the PPO baseline.
- Mixing frameworks introduces implementation confounds, such as different generation settings and EOS handling. Recording the versions and the generation configs is essential.

### Gaps
- Not checked against the official TRL GitHub release notes: the exact version in which XPO/Nash-MD left the documented API, and whether they still exist in the `trl.experimental` source.
- OpenRLHF and verl READMEs were not fetched this session (tool-call budget). Their current DPO/KTO/online-DPO support should be confirmed.

---

## Q6. Reported results at small scale (Pythia-1B/2.8B on HH or TL;DR, Zephyr-style recipes)

### Takeaway
The best-documented small-scale testbed is **TL;DR summarization with Pythia 1B/2.8B/6.9B**. The "N+ Implementation Details of RLHF with PPO" paper provides public SFT and RM checkpoints (`trl-lib/pythia-*-deduped-tldr-sft/-rm`), and TRL's online DPO benchmarks are built on them. That gives a ready-made PPO-vs-DPO-vs-online-DPO comparison at 1B-2.8B. The original DPO paper used Pythia-2.8B on Anthropic HH. Zephyr's recipe (SFT → DPO on UltraFeedback, β=0.1) is the standard chat-style template.

### Cited Findings
- TRL benchmarked Online DPO on Pythia 1B, 2.8B and 6.9B on TL;DR on one 8×H100 node. SFT/RM models came from "The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization".
  - 1B and 2.8B settings: lr 5e-7, β 0.1, 3 epochs, max_new_tokens 53, missing_eos_penalty 1.0, per-device batch 8 × grad-accum 2.
  - Win rate increases with model size.
  - Reproduce from a v1.10.0 checkout, since the example script was removed afterwards.
  - Model IDs: `trl-lib/pythia-1b-deduped-tldr-sft`, `trl-lib/pythia-1b-deduped-tldr-rm`, dataset `trl-lib/tldr`.
  - **[verified]** — [TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer); [W&B report linked there](https://wandb.ai/huggingface/trl/reports/Online-DPO-experiments-for-TL-DR-summarisation--Vmlldzo5MTczMDU0); [arXiv 2403.17031](https://arxiv.org/abs/2403.17031)
- The original DPO paper (2023; older result) reports the following. **[paper, not re-fetched]** — [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)
  - Anthropic HH single-turn dialogue with Pythia-2.8B: DPO was the only efficient method to improve over the preferred completions in the test set.
  - TL;DR with a ~6B GPT-J SFT model: DPO reached about a 61% GPT-4 win rate vs reference summaries, against about 57% for PPO at its best sampling temperature, and DPO was more robust to temperature.
- Rafailov et al. (2024): scaling-law study of over-optimization for DPO/IPO/SLiC using Pythia on TL;DR. It shows that DAAs degrade at high KL budgets, so early stopping and β selection matter at small scale. **[paper, not re-fetched]** — [arXiv 2406.02900](https://arxiv.org/abs/2406.02900)
- KTO reports parity with or wins over DPO across Pythia and Llama scales from 1B to 30B. **[paper, not re-fetched]** — [arXiv 2402.01306](https://arxiv.org/abs/2402.01306)
- Zephyr (Tunstall et al., 2023; older result): distilled DPO (dDPO) on UltraFeedback on top of an SFT Mistral-7B. It is the template for "SFT → DPO" chat recipes and reported state-of-the-art 7B MT-Bench at the time. **[paper, not re-fetched]** — [arXiv 2310.16944](https://arxiv.org/abs/2310.16944)
- Modern small-model defaults: the TRL DPO quick-start uses Qwen3-0.6B on `trl-lib/ultrafeedback_binarized`, and the Online DPO quick-start uses Qwen2-0.5B-Instruct with the `trl-lib/Qwen2-0.5B-Reward` RM. Both show the current tooling targets the 0.5B range. **[verified]** — [TRL DPO docs](https://huggingface.co/docs/trl/dpo_trainer); [TRL Online DPO docs](https://huggingface.co/docs/trl/online_dpo_trainer)
- Ivison et al.: PPO beats DPO by up to 2.5% on math and 1.2% general, but data quality has a larger effect, up to 8%. Their experiments used Tulu-2 13B scale, which is larger than the target range. **[verified for numbers; model scale from paper body, not re-fetched]** — [arXiv 2406.09279](https://arxiv.org/abs/2406.09279)

### Inferences
- Recommended semester plan, ordered by cost and risk:
  1. Reuse `trl-lib/pythia-1b-deduped-tldr-sft/-rm`, or train the same pipeline on Qwen2.5-0.5B/1.5B, as the InstructGPT SFT + RM.
  2. Run offline DPO, IPO, rDPO/UDPO, length-normalized and LD-DPO, KTO, and SimPO/ORPO on the TL;DR preference pairs.
  3. Run on-policy 1-round and iterative DPO with the RM as labeler.
  4. Run OnlineDPOTrainer.
  5. Compare all of them to PPO (pinned TRL < 1.13, or OpenRLHF) on RM score vs KL, GPT-4-class or strong-open-judge win rate vs reference summaries, length, and `logps/chosen`.
  6. Repeat the best 3 on HH-RLHF, adding a harmlessness/refusal probe for likelihood displacement.
- TL;DR is preferable to HH as the primary testbed. Outputs are short (max_new_tokens about 53), which keeps online generation cheap; public SFT/RM checkpoints exist; and there is a published PPO reproduction to compare against.

### Gaps
- I did not find published DPO-variant results specifically for Qwen2.5/Qwen3/Llama-3.2/SmolLM at 0.5B-1.5B on HH or TL;DR. Those numbers would be novel results from the student project.
- I did not obtain the exact win-rate numbers from TRL's Pythia online-DPO W&B report (behind the W&B page), nor the PPO numbers from the N+ implementation-details paper.
- Zephyr and DPO-paper figures were not re-verified this session.
