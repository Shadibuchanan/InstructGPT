# RL Optimizer Variants for the InstructGPT RLHF Stage, and Canonical Small-Scale PPO Reproduction References

Research date: 2026-12-02. Scope: building a faithful small (0.5B-1.5B) InstructGPT-style PPO baseline on HH-RLHF or TL;DR with 1-4 A100/H100 GPUs, and critic-free or modified RL algorithms to compare against it. Facts marked "(from prior knowledge, not re-fetched this session)" come from well-known primary papers, but I did not open them in this session. Verify them before quoting exact numbers.

## Q1. Canonical reproduction references and critical implementation details

### Takeaway
The most useful blueprint is Huang et al. 2024 ("The N+ Implementation Details of RLHF with PPO", Pythia 1B/2.8B/6.9B on TL;DR, 8xH100). It lists more than 20 details and gives a full hyperparameter table. The HF/ICLR-blogpost "N Implementation Details of RLHF with PPO" (2023) covers the older lm-human-preferences (Ziegler et al. 2019) codebase. The details that matter most for fidelity are these:
- dropout disabled
- RM score taken at the EOS token, with a fixed penalty when no EOS is generated
- reward normalization
- value model initialized from the RM
- per-token KL-in-reward, with the score added at the last token
- advantage whitening
- γ=1, λ=0.95
- a carefully matched Adam epsilon and padding/position-id handling

### Cited Findings

**Huang et al. 2024 (TL;DR, Pythia), arXiv:2403.17031 (submitted 2024-03-24)**
- The paper presents itself as the first open reproduction of OpenAI's TL;DR RLHF scaling behavior. It identifies over 20 implementation details and reports that its Pythia 2.8B and 6.9B PPO models beat OpenAI's released 1.3B checkpoint. Checkpoints and code are released. — [arXiv abs](https://arxiv.org/abs/2403.17031)
- **Dropout:** disabled in SFT, RM and PPO so that PPO probability ratios and KL stay consistent. — [arXiv html](https://arxiv.org/html/2403.17031)
- **Value model:** initialized from the reward model. The trained value function then behaves like a per-token reward model. — [arXiv html](https://arxiv.org/html/2403.17031)
- **EOS handling:**
  - Generations are truncated at the first EOS.
  - Completions with no EOS get a constant score of -1. The authors say they "suspect" the original OpenAI code did this, so it is a reconstruction rather than a confirmed original detail.
  - The trick keeps rewards well defined and discourages overlong outputs.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)
- **Reward whitening** (optional detail): yields shorter outputs and lower GPT-judged preference. Under length-controlled comparison, performance is similar with and without it. — [arXiv html](https://arxiv.org/html/2403.17031)
- **Advantage whitening** is used. The KL penalty uses a fixed β=0.05; no adaptive controller is described. — [arXiv html](https://arxiv.org/html/2403.17031)
- **Generation:** temperature 0.7, with responses capped at 53 tokens (the Pythia-tokenized equivalent of OpenAI's 48-token limit). — [arXiv html](https://arxiv.org/html/2403.17031)
- **PPO hyperparameters (Table 7):**
  - Budget: 1M episodes (about 8.56 passes over the SFT prompts).
  - Optimizer: AdamW with ε=1e-5, lr=3e-6, linear schedule.
  - Batching: batch 512, 1 minibatch, 4 PPO epochs per batch.
  - Clipping: policy clip 0.2, value clip 0.2, value coefficient 0.1.
  - Returns: γ=1.0, λ=0.95, β=0.05.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)
- **SFT and RM:**
  - SFT: 1 epoch (116,722 episodes), lr 3e-6, cosine schedule, batch 128.
  - RM: 1 epoch (92,858 pairs), lr 3e-6, batch 64.
  - DPO baseline: β=0.05.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)
- **RM validation accuracy** (TL;DR split): 0.628 at 1B, 0.669 at 2.8B, 0.689 at 6.9B. GPT-3.5 agreement with the RM: about 0.40, 0.726 and 0.767. — [arXiv html](https://arxiv.org/html/2403.17031)
- **Compute and software:**
  - 8xH100 machines.
  - DeepSpeed ZeRO-2, Accelerate, bf16.
  - For 6.9B PPO, the reference policy and RM were offloaded to CPU.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)
- **Results:** the 6.9B PPO model is preferred over reference summaries "nearly 80%" of the time by the GPT-3.5 judge. Per-size win rates appear only in Figure 1 and could not be extracted as text. — [arXiv html](https://arxiv.org/html/2403.17031)
- **Failure cases:**
  - PPO summaries get longer, and win rate rises with length, so length is a confounder.
  - Some 1B PPO runs reached KL of about 50-85 and over-optimized into run-on strings. GPT-3.5 preferred them less than 20% of the time.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)

**HF / ICLR-blogpost "The N Implementation Details of RLHF with PPO" (2023; reproduces OpenAI lm-human-preferences, Ziegler et al. 2019)**
- **RM and value head inputs:** both take query+response and output per-token values; the RLHF reward is read at the last token. — [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Padding:**
  - Use left padding with a dedicated [PAD] token, never EOS.
  - Pass explicit `position_ids` in training forward passes (but not to `generate`) so that padding does not change the logits.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Sampling:**
  - top_k=0, top_p=1.0, i.e. pure sampling.
  - Logits are divided by temperature when log-probs are recomputed.
  - The original code used fixed-length responses and kept sampling after EOS. This needs `eos_token_id`/`pad_token_id=None` in the HF generation config.
  - The later summarize-from-feedback code stops at EOS.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Reward head and normalization:**
  - Reward head initialized from N(0, 1/sqrt(d_model+1)) with bias 0.
  - Rewards are normalized to mean 0, std 1 using samples from the frozen pretrained policy, applied before and after RM training.
  - The RM is trained for 1 epoch.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Policy and value training:**
  - In that older codebase the value head is initialized to zero (unlike the later TL;DR work, which initializes from the RM).
  - Dropout off, γ=1.
  - Per-token KL penalty added to the reward, with the RM score added only at the final token.
  - Clipped value loss; PPO clip 0.2.
  - Learning rate annealed to 0.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Adaptive KL controller (Ziegler et al.):**
  - Update rule: β ← β·(1 + clip(KL/target − 1, −0.2, 0.2)·n_steps/horizon).
  - Settings: init β=0.15, target 6 nats, horizon 10,000 (sentiment/descriptiveness tasks).
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Whitening:**
  - Rewards are whitened without shifting the mean; advantages are whitened with the mean shifted back.
  - TF `moments` (biased variance) differs from `torch.var` (unbiased by default).
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Adam epsilon pitfall:**
  - PyTorch and TF1 Adam place ε differently, so the effective ε in PyTorch is much smaller early in training.
  - Result: about 6x higher logprob-diff variance and approxKL, and 4.4x higher clipfrac.
  - With gpt2-xl, KL spiked to about 17.5 in one seed.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Reproduction cost and brittleness:**
  - The original OpenAI code only ran on 8xV100-32GB, at about 30% GPU utilization and about 4 days per run.
  - The "smart copier" behavior from Ziegler et al. was not reproduced.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)

**InstructGPT and Stiennon (from prior knowledge, not re-fetched this session)**
- **InstructGPT (Ouyang et al. 2022):**
  - PPO uses a per-token KL penalty against the SFT policy, with β≈0.02.
  - "PPO-ptx" mixes in a pretraining log-likelihood term (coefficient γ≈27.8) to reduce regressions on public NLP benchmarks (the "alignment tax").
  - The value function is initialized from the RM, and a 6B RM is used for all policy sizes.
  - Source: [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- **Stiennon et al. 2020:** TL;DR summarization RLHF with 1.3B/6.7B policies. — [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)

### Inferences
- **Recommended baseline:** a faithful small-scale baseline should copy Huang et al.'s Table 7 almost verbatim: β=0.05 fixed, lr 3e-6, 4 PPO epochs, γ=1, λ=0.95, value initialized from the RM, EOS -1 penalty, dropout off, temperature 0.7.
- **Adding InstructGPT-specific pieces:** to make it explicitly "InstructGPT", add PPO-ptx (a pretraining-mix loss) as an ablation arm.
- **Why PPO-ptx is an ablation:** Huang et al. did not use PPO-ptx, so it is an InstructGPT-specific extension rather than part of the TL;DR recipe.
- **Scale choice:** Pythia-1B is the natural "faithful reproduction" scale because Huang et al. report numbers and failure cases at 1B. Expect high seed variance and occasional KL blow-ups there, so plan 3+ seeds.
- **RM quality at 1B:** RM accuracy is only about 0.63, and GPT-3.5 agreement only about 0.40. Students may want a larger RM, or a modern 0.5-1.5B base (Qwen2.5/Qwen3) for the RM, to reduce noise.

### Gaps
- **Not extracted from Huang et al.:**
  - exact per-size win rates (figure only)
  - wall-clock time per run
  - per-size GPU-hours
- **Not fetched:**
  - the vwxyzjn/summarize_from_feedback_details README (it likely has run times and commands)
  - the InstructGPT paper (its hyperparameters above are from memory)

## Q2. Critic-free RL variants (GRPO, RLOO, REINFORCE++, ReMax, Dr. GRPO, DAPO, VAPO, GSPO, newer)

### Takeaway
On RLHF tasks with a learned Bradley-Terry RM (as opposed to math or verifiable rewards), the strongest direct evidence favors RLOO and REINFORCE-style methods over PPO. Back to Basics reports RLOO k=4 beating PPO by 10-32 win-rate points on TL;DR and HH (2024). REINFORCE++ roughly ties GRPO on general chat (2025). ReMax cuts memory by about 46% at 7B (2023). Dr. GRPO, DAPO, GSPO and VAPO were developed and evaluated mainly on math reasoning (2025), so their RLHF-task benefits are largely untested. That gap is a good opening for a student project.

### Cited Findings

**RLOO (Ahmadian et al. 2024, "Back to Basics", arXiv:2402.14740, Feb 2024)**
- **Method:** sample k completions per prompt. Each completion's baseline is the mean reward of the other k−1, and the whole completion is treated as a single action. — [arXiv html](https://arxiv.org/html/2402.14740)
- **GPT-4 simulated win rates** (TL;DR on Pythia-6.9B; HH on Pythia-6.9B; HH on Llama-7B):

| Method | TL;DR (Pythia) | HH (Pythia) | HH (Llama) |
|---|---|---|---|
| RLOO k=4 | 77.9 | 43.7 | 64.1 |
| RLOO k=2 | 74.2 | 47.6 | 62.2 |
| RAFT k=4 | 73.2 | 42.1 | 63.3 |
| REINFORCE w/ baseline | 70.7 | 37.9 | 55.3 |
| Vanilla PG | 70.4 | 36.4 | 52.3 |
| DPO | 66.6 | 39.0 | 61.9 |
| PPO | 67.6 | 29.2 | 32.0 |

  Source: [arXiv html](https://arxiv.org/html/2402.14740)
- **Arguments against PPO's components:**
  - PPO clipping was active in under 5% of samples per batch, and removing it slightly helped.
  - Reward fell monotonically as GAE λ decreased from 1.0, so the high-variance but unbiased estimator worked best.
  - PPO loads up to 4 models; RLOO drops the critic.
  - Source: [arXiv html](https://arxiv.org/html/2402.14740)
- **Robustness:** RLOO was more robust than RAFT to larger KL β (0.25-1.0) and to Gaussian reward noise (σ=1-5). — [arXiv html](https://arxiv.org/html/2402.14740)
- **Hyperparameters:**
  - β=0.03 on TL;DR and 0.10 on HH.
  - Constant lr 1e-6 with 3% warmup, 2 gradient steps per batch.
  - TL;DR: 600 steps, rollout batch 512.
  - Context 512.
  - Source: [arXiv html](https://arxiv.org/html/2402.14740)
- **Caveat on PPO outputs:** PPO produced the shortest outputs (about 16.5 tokens on HH) and DPO the longest (about 104 tokens). The PPO baseline here may be under-tuned compared with Huang et al.'s PPO. — [arXiv html](https://arxiv.org/html/2402.14740)

**REINFORCE++ (Hu et al., arXiv:2501.03262, v9 revised 2025-11-10)**
- **Method:** removes the critic and normalizes advantages over the whole global batch rather than per-prompt group. The authors argue group-local normalization (GRPO, RLOO) is biased. Updates use the PPO clipped surrogate, with a k1 KL penalty inside the reward. — [arXiv html](https://arxiv.org/html/2501.03262)
- **REINFORCE++-Baseline (k>1):** subtracts the group mean, then normalizes globally, and adds a k2 KL loss. It is described as PPO with no critic and λ=γ=1. — [arXiv html](https://arxiv.org/html/2501.03262)
- **General RLHF results:**
  - Setup: Llama-3-8B-SFT with a Bradley-Terry RM trained on about 700K pairs and 20K prompts.
  - Chat-Arena-Hard: REINFORCE++ 46.7, GRPO 46.8, RLOO 44.6, ReMax 45.1.
  - REINFORCE++ responses were slightly shorter.
  - No variance is reported.
  - Source: [arXiv html](https://arxiv.org/html/2501.03262)
- **Reward hacking and overfitting claims:**
  - GRPO's KL rises faster, which the authors read as reward hacking.
  - GRPO overfits a 30-question AIME train set (95% train, 0% on AIME-25), while REINFORCE++ scores 71% train and 2.5% Pass@1 on test.
  - Source: [arXiv html](https://arxiv.org/html/2501.03262)

**ReMax (Li et al., arXiv:2310.10505, Oct 2023)**
- **Method:** REINFORCE that exploits fast simulation, deterministic transitions and trajectory-level rewards, plus a new variance-reduction technique. It uses no value model and removes more than four PPO hyperparameters.
- **Memory:** about 46% less GPU memory than PPO at 7B, with no offloading needed on A800-80GB.
- **Results:** Mistral-7B reached 94.78% on AlpacaEval and 7.739 on MT-bench.
- Source: [arXiv abs](https://arxiv.org/abs/2310.10505)
- From prior knowledge: the variance-reduction baseline is the reward of the greedy-decoded response. This is not confirmed from the fetched abstract.

**GRPO (DeepSeekMath, arXiv:2402.03300, Feb 2024; from prior knowledge)**
- **Method:** group-normalized advantages (r − mean)/std over G samples per prompt, with no critic. The KL is added to the loss using the k3 estimator rather than to the reward. — [arXiv abs](https://arxiv.org/abs/2402.03300)
- **TRL documentation of the objective:**
  - Advantage: (r − mean(r))/std(r) within each group.
  - KL estimator: k3, applied only if beta>0.
  - TRL default beta=0.0, in which case no reference model is loaded.
  - Source: [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)

**Dr. GRPO (Liu et al., "Understanding R1-Zero-Like Training", arXiv:2503.20783, Mar 2025)**
- **Findings:** GRPO has an optimization bias that artificially lengthens responses, especially incorrect ones. Dr. GRPO is an unbiased fix that improves token efficiency. With a 7B base it reaches 43.3% on AIME24. — [arXiv abs](https://arxiv.org/abs/2503.20783)
- **TRL implementation (`loss_type="dr_grpo"`):** normalizes by a constant L·G (max completion length times group size) instead of per-sequence length, which removes length bias. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **Survey description:** local mean baseline with no std scaling. — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)

**DAPO (ByteDance/Tsinghua, arXiv:2503.14476, Mar 2025)**
- **Four techniques:** Clip-Higher (asymmetric clip), dynamic sampling, token-level loss, overlong reward shaping. — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **Reference model:** removed. — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)
- **TRL implementation:**
  - Token-level normalization is now TRL's default `loss_type="dapo"`.
  - DAPO recommends epsilon_high=0.28.
  - Source: [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **Evaluation domain:** math (AIME) with Qwen2.5-32B, from prior knowledge. — [arXiv abs](https://arxiv.org/abs/2503.14476)

**VAPO (arXiv:2504.05118, Apr 2025)**
- **Not critic-free:** it is a value-model-based PPO variant with an "enhanced critic" and 4 models, reporting 60.4 on AIME'24. — [GRPO Family survey](https://fredericvan.github.io/GRPO-Family-Survey/)

**GSPO (Qwen team, arXiv:2507.18071, Jul 2025)**
- **Method:** the importance ratio is defined from sequence likelihood, and clipping and optimization happen at sequence level.
- **Claimed benefits:** more stable and efficient than GRPO, stabilizes MoE RL, and contributed to Qwen3.
- Source: [arXiv abs](https://arxiv.org/abs/2507.18071)
- **TRL support:** via `importance_sampling_level="sequence"`. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)

**Newer variants (2025-2026) exposed in TRL**
- **SAPO** (`loss_type="sapo"`): a sigmoid soft gate replaces hard clipping, with τ_pos=1.0 and τ_neg=1.05. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **CISPO** (`loss_type="cispo"`): clips importance weights, with epsilon_high defaulting to 5.0 per ScaleRL. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **VESPO:** listed but not described. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **Lite PPO:** recommends group-mean with batch-std scaling (`scale_rewards='batch'`). — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **"Tricks or Traps?" (ICLR 2026):** in a unified framework, a simple two-technique combination beats GRPO and DAPO. — [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009539)
- **TRL experimental trainers:** A2PO and GMPO. — [TRL index](https://huggingface.co/docs/trl/index)
- **OpenRLHF FlashREINFORCE:** critic-free and single-rollout, added 2026/9. — [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)

**PPO vs GRPO vs DAPO comparison (Dec 2025):** a larger group size in GRPO and DAPO gave more stable training and higher accuracy, and the effect of the KL penalty was non-monotonic. This study was on reasoning, not RLHF. — [arXiv:2512.07611](https://arxiv.org/html/2512.07611v1)

### Inferences
- **Memory:** every critic-free method (RLOO, GRPO, REINFORCE++, ReMax, Dr. GRPO, GSPO) removes the critic's weights, gradients and Adam states, roughly one full trainable model. In return it needs k>1 samples per prompt (except REINFORCE++ k=1 and ReMax, which adds one greedy sample). The saving moves from memory into generation compute.
- **Generation cost:** with vLLM, the extra generation is cheap at 1B.
- **Experiment matrix for a semester:**
  - PPO (Huang recipe) vs RLOO k=4 vs GRPO (TRL default) vs Dr. GRPO vs REINFORCE++ (global norm).
  - Keep the same SFT, RM, β, prompt set and sample budget.
  - This directly tests whether math-derived fixes transfer to RM-scored RLHF, which is largely untested.
- **What to measure:** GPT-judge or RM win rate vs KL to the reference, and response length. Length bias (Dr. GRPO's target) and reward hacking are both measurable on TL;DR/HH.
- **Methods to skip:** DAPO's dynamic sampling (filtering groups with all-same rewards) matters less with a continuous RM reward, where groups rarely have zero variance. VAPO needs a critic plus extra machinery, so it is low priority.

### Gaps
- **No RLHF-task results found** for Dr. GRPO, DAPO, GSPO, VAPO, SAPO or CISPO. All published results I found are math, reasoning or tool use.
- **No head-to-head study at 0.5-1.5B on HH/TL;DR** across these variants. Back to Basics used 6.9B-7B; REINFORCE++ used 8B.
- **ReMax's greedy-baseline detail** and **TRL's own RLOO-vs-PPO memory/speed numbers** (from the "Putting RL back in RLHF" blog, June 2024) were not verified this session.

## Q3. KL control (KL-in-reward vs KL-in-loss, k1/k2/k3, reference resets, adaptive vs fixed β)

### Takeaway
Classic InstructGPT/TL;DR PPO puts a per-token k1 KL in the reward, with either an adaptive controller (Ziegler: init 0.15, target 6) or a fixed β (Huang: 0.05). GRPO moved the KL into the loss with the k3 estimator, and TRL's GRPO now defaults to β=0. Several 2025-2026 analyses show that k3-in-loss gives a biased gradient, while k1-in-reward (or k2-in-loss) gives the correct reverse-KL gradient. The KL setup is a principled, cheap ablation axis for a student project.

### Cited Findings
- **Ziegler adaptive controller:** β ← β·(1 + clip(KL/target−1, ±0.2)·n_steps/horizon), with init 0.15, target 6 and horizon 10k. — [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **Huang et al. 2024:** fixed β=0.05, with KL as a per-token reward penalty. Over-optimized 1B runs reached KL of about 50-85 with degenerate outputs. — [arXiv html](https://arxiv.org/html/2403.17031)
- **"Rethinking KL Regularization in RLHF" (arXiv:2510.01555, Oct 2025):** k3-in-loss (GRPO-style) is a biased first-order approximation of the principled gradient, giving weaker regularization and possible instability. The paper proves that k1-in-reward implements the correct KL gradient. — [arXiv html](https://arxiv.org/html/2510.01555v1)
- **arXiv:2512.21852 (v3, 2026):** analyzes how K1/K3 estimator placement (reward vs loss) shapes gradient bias, with experiments on Qwen2.5-7B, Llama-3.1-8B-Instruct and Qwen3-4B-Instruct-2507. — [arXiv pdf](https://arxiv.org/pdf/2512.21852v3)
- **arXiv:2601.10201 appendix:** k2 gives an unbiased on-policy gradient and k3 a biased one. It describes a "k3+" straight-through variant in verl that pairs the k3 value with the k2 gradient. — [arXiv pdf](https://arxiv.org/pdf/2601.10201)
- **DeepSeek-V3.2 (arXiv:2512.02556):** corrects k3 with an importance ratio between the current and old policies, making the gradient unbiased. Uncorrected k3 can assign large, unbounded weights to tokens that are much less likely under the current policy than the reference. — [arXiv pdf](https://arxiv.org/pdf/2512.02556)
- **REINFORCE++:**
  - Uses k1 in the reward, and k2 as the loss for its Baseline variant.
  - Criticizes k3 as a high-variance, numerically unstable forward-KL estimator.
  - Reports that GRPO's KL grows faster, which it reads as reward hacking.
  - Source: [arXiv html](https://arxiv.org/html/2501.03262)
- **Back to Basics:** RLOO stayed robust as β rose from 0.25 to 1.0, while RAFT degraded. — [arXiv html](https://arxiv.org/html/2402.14740)
- **TRL GRPO:**
  - Uses k3, with default beta=0.0, so the reference model is skipped.
  - DeepSeek-R1 used 0.001.
  - Source: [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **OpenRLHF:** `--algo.kl.init_coef 0` drops the reference model; RLOO there uses per-token KL. — [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)

### Inferences
- **β=0 is wrong for RM-based RLHF:** TRL's β=0 default comes from verifiable-reward reasoning. With a learned RM, removing KL invites reward hacking, which is the regime Huang's 1B failures already show.
- **Keep a nonzero β (about 0.03-0.1)** and compare:
  - (a) k1-in-reward (InstructGPT-faithful)
  - (b) k3-in-loss (GRPO default)
  - (c) k2-in-loss
  - (d) adaptive vs fixed β
- **Reporting:** plot reward vs KL frontiers rather than single endpoints.
- **Reference-model resets:** periodically setting π_ref to the current policy is another axis. I found no RLHF-specific (non-math) evidence for it in this session.

### Gaps
- **Reference resets:** no primary source fetched. ProRL (NVIDIA, 2025) is known to use reference/optimizer resets in reasoning RL, but this was not verified here.
- **No RLHF-task study** directly measuring reward-hacking rates under k1-in-reward vs k3-in-loss at sub-2B scale.

## Q4. Failure modes, stability, and what works at sub-2B scale

### Takeaway
PPO at about 1B works (Huang et al. report 1B results) but is brittle: KL blow-ups, length exploitation, seed sensitivity, and sensitivity to Adam ε and padding. Critic-free methods are simpler and were more robust in Back to Basics, but have their own biases:
- GRPO: length bias, std-normalization bias, faster KL growth
- group-local normalization: bias, per REINFORCE++
- token- vs sequence-level ratio mismatch (GSPO's concern)

Direct published evidence at 0.5-1.5B on HH/TL;DR is thin beyond Huang et al.'s Pythia-1B.

### Cited Findings
- **Huang et al., 1B PPO:**
  - Some 1B PPO seeds over-optimized (KL about 50-85) into run-on strings, preferred less than 20% of the time.
  - The 1B RM is weak (0.628 validation accuracy; about 0.40 agreement with GPT-3.5).
  - PPO length grows, and win rate correlates with length.
  - Source: [arXiv html](https://arxiv.org/html/2403.17031)
- **Subtle numerical details destabilize PPO** (from the HF/ICLR replication):
  - The Adam ε mismatch gave 6x approxKL, 4.4x clipfrac, and KL spikes to about 17.5 on gpt2-xl.
  - Pad=EOS conflation and HF `generate` stopping at EOS also caused problems.
  - The "smart copier" behavior was not reproduced.
  - Source: [HF blog](https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo)
- **PPO under-performance in Back to Basics:** PPO trailed (29.2% on HH Pythia, 32.0% on HH Llama) and produced very short outputs, about 16.5 tokens. This suggests PPO collapse or under-tuning is a real risk, though it may also reflect weak tuning. — [arXiv html](https://arxiv.org/html/2402.14740)
- **GRPO length bias:** GRPO lengthens incorrect responses; Dr. GRPO fixes it. — [arXiv abs](https://arxiv.org/abs/2503.20783)
- **GRPO reward hacking and overfitting:** faster KL growth and overfitting to a tiny training set, compared with REINFORCE++. — [arXiv html](https://arxiv.org/html/2501.03262)
- **Group size:** larger groups stabilize GRPO and DAPO. — [arXiv:2512.07611](https://arxiv.org/html/2512.07611v1)
- **GSPO motivation:** token-level ratios destabilize RL, especially for MoE; GSPO addresses this. — [arXiv abs](https://arxiv.org/abs/2507.18071)
- **Train-inference mismatch with vLLM:** vLLM-generated log-probs differ from trainer log-probs. TRL now applies sequence-level masked importance sampling (`vllm_importance_sampling_mode="sequence_mask"`) by default to correct for this. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **TRL small-model example:** the RM-as-reward example uses Qwen/Qwen2.5-0.5B-Instruct, showing the API targets sub-1B use. — [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)

### Inferences
- **Instability at sub-2B:** expect the dominant source to be a noisy, exploitable small RM rather than the optimizer.
- **Mitigations:**
  - nonzero KL
  - the EOS penalty
  - length-controlled evaluation
  - multiple seeds (at least 3)
  - early stopping on KL
- **Checks on any vLLM-based pipeline:** monitor clipfrac, approxKL, KL-to-ref, mean length, and the gap between vLLM and trainer log-probs.

### Gaps
- **No primary source found** that benchmarks RLOO, GRPO or REINFORCE++ on HH-RLHF or TL;DR specifically at 0.5-1.5B (Qwen2.5/Qwen3, Llama-3.2-1B, SmolLM). This is a genuine opening for the project.
- **"What Broke & Why"** (arXiv:2611.10844, a practitioner-oriented paper on RL post-training failures) was surfaced but not read.

## Q5. Framework support (late 2026) and GPU memory at about 1B

### Takeaway
As of December 2026:
- **TRL** (v1.19 docs) has stable GRPOTrainer, AsyncGRPOTrainer and RLOOTrainer. PPOTrainer was moved to `trl.experimental.ppo` in 0.26 with removal from `trl.trainer` scheduled for 0.29, and is not in the current taxonomy. GRPOTrainer exposes Dr. GRPO, DAPO (default), GSPO, SAPO and CISPO via config flags, with vLLM colocate or server modes.
- **OpenRLHF** (Ray + vLLM + DeepSpeed) supports PPO with a critic plus REINFORCE++, GRPO, RLOO, Dr. GRPO and FlashREINFORCE under one switch. It is the most convenient single codebase for a PPO-vs-critic-free comparison.
- **verl** (HybridFlow) is the other major option.

At 1B, the full PPO stack (policy, critic, ref and RM) fits on a single 80GB GPU.

### Cited Findings
- **TRL taxonomy** (docs v1.19.0):
  - Stable online trainers: AsyncGRPOTrainer, GRPOTrainer, RLOOTrainer.
  - Experimental online trainers: A2PO, GMPO, OnlineDPO.
  - AsyncGRPOTrainer became stable in November 2026 (blog dated 2026-11-13); a vLLM server streams rollouts while the trainer updates.
  - TRL v1.0 was released 2026-03-31.
  - Source: [TRL index](https://huggingface.co/docs/trl/index)
- **TRL PPOTrainer deprecation:** "PPOTrainer and PPOConfig have been moved to trl.experimental.ppo and will be removed from trl.trainer in TRL 0.29.0." Experimental APIs may change without notice. — [TRL v0.26 PPO docs](https://huggingface.co/docs/trl/v0.26.0/en/ppo_trainer); [TRL experimental](https://huggingface.co/docs/trl/experimental)
- **TRL GRPOTrainer options:**
  - `loss_type`: dapo (default), dr_grpo, sapo, cispo, vespo; sequence-level IS via `importance_sampling_level="sequence"` (GSPO).
  - `scale_rewards`: group (default), batch, or off.
  - Other defaults: epsilon 0.2, epsilon_high, num_generations 8, beta 0.0, max_completion_length 512.
  - `reward_funcs` accepts a sequence-classification RM by model ID.
  - vLLM `colocate` mode (default, gpu_memory_utilization 0.3) or `server` mode.
  - Memory options: `vllm_enable_sleep_mode`, DeepSpeed ZeRO-3, LoRA.
  - Source: [TRL GRPO docs](https://huggingface.co/docs/trl/grpo_trainer)
- **OpenRLHF:**
  - Estimators selectable via `--algo.advantage.estimator`: PPO (default, with critic), REINFORCE++ (`reinforce`), REINFORCE++-baseline, GRPO (`group_norm`), RLOO, Dr. GRPO, FlashREINFORCE (2026/9).
  - Ray places Actor, Reward, Reference and Critic models; vLLM handles generation; DeepSpeed ZeRO-3.
  - Hybrid-engine colocation via `--train.colocate_all` and sleep modes.
  - States that generation is about 80% of RLHF time.
  - Version 0.10 released 2026/4.
  - Examples target 8B on 8 GPUs; there are no small-model examples.
  - Source: [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)
- **Huang et al. stack:** HF Transformers, DeepSpeed ZeRO-2, Accelerate, bf16 on 8xH100. At 6.9B the ref and RM needed CPU offload. — [arXiv html](https://arxiv.org/html/2403.17031)
- **ReMax memory:** about 46% less memory than PPO at 7B. — [arXiv abs](https://arxiv.org/abs/2310.10505)
- **verl:** ByteDance/volcengine's HybridFlow framework (arXiv:2409.19256). It supports PPO, GRPO, RLOO, REINFORCE++, DAPO and others with vLLM/SGLang rollout. — [verl GitHub](https://github.com/volcengine/verl); from prior knowledge, docs not fetched this session.
- **"Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries"** (TRL blog, 2026-03-10) surveys RL library design. — [TRL index](https://huggingface.co/docs/trl/index)

### Inferences (memory estimate, back-of-envelope, not from a source)
- **Trainable 1B model** (bf16 weights + fp32 master + AdamW states + grads, about 16 bytes/param): about 16GB each for the policy and the critic.
- **Frozen 1B models** (ref, RM; bf16, 2 bytes/param): about 2GB each.
- **Totals:**
  - Before activations and KV cache: about 36GB.
  - With activations (512-token contexts, gradient checkpointing) and a vLLM KV cache: roughly 50-70GB.
- **Consequences:**
  - Fits on 1x80GB A100/H100.
  - Comfortable on 2 GPUs with ZeRO-2.
  - Critic-free methods save about 16GB.
  - A 1.5B model roughly scales these figures by 1.5x.
- **Episode budget:** Huang's 1M episodes at 1B on 8xH100 is likely too long for limited wall-clock jobs. Plan about 100-250k episodes per run, with checkpoint/resume support. TRL and OpenRLHF both support resume.
- **Framework choice:**
  - TRL GRPOTrainer/RLOOTrainer is the lowest-friction path for critic-free arms.
  - PPO in TRL is now experimental and may break.
  - For an apples-to-apples PPO-vs-critic-free comparison in one codebase, OpenRLHF (or verl) is preferable.
  - Alternatively, use the vwxyzjn/summarize_from_feedback_details single-file scripts for the faithful PPO baseline.

### Gaps
- **TRL release status:** did not confirm whether `trl.experimental.ppo` still exists in TRL v1.19 or was removed entirely; PPO is absent from the current taxonomy page.
- **No measured memory or throughput figures** found for 1B PPO in TRL, OpenRLHF or verl. The estimates above are inference.
- **verl docs** (current algorithm list, small-model examples) were not fetched.
