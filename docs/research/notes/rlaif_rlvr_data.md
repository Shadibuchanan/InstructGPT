# AI-feedback, verifiable-reward, and data-centric alternatives or additions to InstructGPT's human-feedback stages (small-scale, 0.5B-1.5B, 1-4 GPUs)

Notes compiled 2026-12-02. Source-verification convention: findings marked † are well-known paper results quoted from the arXiv abstract or paper as I know them and were **not re-fetched in this session**. Spot-check them before quoting exact numbers. Unmarked findings were read from the source or a search result during this session.

Baseline reference (for context): InstructGPT uses three human-data stages. SFT uses about 13k prompts. The reward model (RM) uses about 33k prompts, with labelers ranking K=4-9 completions per prompt; all C(K,2) pairs from one prompt are trained as one batch element to avoid overfitting. PPO uses about 31k prompts. PPO-ptx mixes in pretraining gradients to reduce regressions ("alignment tax") on public NLP benchmarks. The 1.3B InstructGPT was preferred over 175B GPT-3 — [Ouyang et al. 2022, arXiv 2203.02155](https://arxiv.org/abs/2203.02155) †

---

## Q1. RLAIF / Constitutional AI / d-RLAIF / self-rewarding / Self-Instruct / UltraFeedback-style AI labeling: do they match human labels at small scale, and which labelers are practical?

### Takeaway
AI preference labels from a strong labeler gave results statistically tied with human labels in the main controlled study (Lee et al., TL;DR and HH-style dialogue), and beat them on harmlessness. Labeler quality is what matters: a labeler the same size as the policy still beats SFT but agrees with humans much less often, and is badly position-biased. For a 0.5B-1.5B policy, a 7B-70B open-weight judge or a cheap API judge is the practical labeler. Self-rewarding, where the policy judges itself, is unlikely to work below about 7B.

### Cited Findings
**RLAIF vs RLHF (Lee et al., Google; arXiv v1 Sep 2023, ICML 2024)**
- Summarization (Reddit TL;DR) human-judged win rates: RLAIF vs SFT 71%; RLHF vs SFT 73%; RLAIF vs RLHF 50% (not statistically different) — [Lee et al., arXiv 2309.00267 (HTML v3)](https://arxiv.org/html/2309.00267v3)
- Helpful dialogue: RLAIF vs SFT 63%; RLHF vs SFT 64%; RLAIF vs RLHF 52% — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Harmless dialogue, harmless rate: SFT 64%, RLHF 76%, **RLAIF 88%** — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Setup: the default labeler is PaLM 2 L and the policy is PaLM 2 XS initialized from SFT. Same-size RLAIF (PaLM 2 XS labeling for a PaLM 2 XS policy) still wins 68% vs SFT on summarization — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- **d-RLAIF** (an off-the-shelf LLM scores responses directly during RL, with no reward model trained): 74% vs SFT on summarization, 66% vs SFT on helpfulness, and 60% vs same-size RLAIF — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Labeler-human agreement on summarization falls with labeler size: PaLM 2 L 78.0%, S 73.8%, XS 62.7%. Position bias (the same position preferred after swapping): L 18%, S 21%, **XS 56%** — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Prompting: chain-of-thought generally improves alignment. Detailed instructions plus CoT, 0-shot, is the best summarization prompt (78.0% vs 76.1% for the base prompt). Few-shot helps only for harmlessness. Self-consistency *lowers* alignment (78.0% → 72.8%) — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Length-controlled summarization win rates are smaller: RLAIF vs SFT 59%, RLHF vs SFT 61% — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- Estimated cost: about $0.06 per AI label vs about $0.67 per human label (over 10x cheaper) — [Lee et al.](https://arxiv.org/html/2309.00267v3)
- The arXiv listing confirms v1 on 1 Sep 2023, v3 on 3 Sep 2024, ICML 2024 (PMLR 235) — [arXiv 2309.00267](https://arxiv.org/abs/2309.00267)

**Constitutional AI (Bai et al., Anthropic, Dec 2022)**
- Two phases. In the supervised phase the model critiques and revises its own responses against a written "constitution" of principles, then is fine-tuned on the revisions. In the RL phase an AI model labels harmlessness preferences, a preference model is trained on those labels, and RL follows ("RLAIF"). Helpfulness labels stayed human. The paper reports a harmless but non-evasive assistant and uses CoT for the AI labels — [Bai et al., arXiv 2212.08073](https://arxiv.org/abs/2212.08073) †

**Self-Instruct / synthetic instructions**
- Self-Instruct bootstraps about 52K instructions from 175 seed tasks using GPT-3 itself. Fine-tuning vanilla GPT-3 on them gave a 33% absolute improvement on Super-NaturalInstructions, close to InstructGPT-001 — [Wang et al., arXiv 2212.10560](https://arxiv.org/abs/2212.10560) †
- Magpie prompts an aligned open model (Llama-3-Instruct) with only the chat-template prefix, so the model writes its own user queries. This yields millions of instructions with no seed prompts. The authors report that Llama-3-8B fine-tuned on Magpie data rivals the official Llama-3-8B-Instruct on alignment benchmarks — [Xu et al., arXiv 2406.08464](https://arxiv.org/abs/2406.08464) †

**UltraFeedback-style AI labeling**
- UltraFeedback has about 64k prompts, each with 4 completions sampled from a pool of 17 models. GPT-4 rates each completion on instruction-following, truthfulness, honesty and helpfulness, for about 1M annotations. The authors trained UltraRM and a PPO model from it — [Cui et al., arXiv 2310.01377](https://arxiv.org/abs/2310.01377) †
- Zephyr-7B: distilled SFT on UltraChat, then DPO on UltraFeedback binarized (top-rated response = chosen, a random other response = rejected). It reached MT-Bench 7.34 with no human annotation and beat Llama-2-Chat-70B on MT-Bench — [Tunstall et al., arXiv 2310.16944](https://arxiv.org/abs/2310.16944) †
- Ivison et al. found that synthetic, diverse, per-aspect-rated preference data such as UltraFeedback gave the best results among the datasets they tested. Preference data quality was the largest lever, "up to 8%" on instruction following and truthfulness — [Ivison et al., arXiv 2406.09279](https://arxiv.org/abs/2406.09279v1)
- Tülu 3 judge ablation for its UltraFeedback-style on-policy pipeline: GPT-4o 57.3 avg, Llama 3.1 405B 57.2, GPT-4 Turbo 57.0, GPT-4o-mini 56.9, Llama 3.1 70B 56.6. The judge choice barely matters among strong judges — [Lambert et al., Tülu 3, arXiv 2411.15124](https://arxiv.org/html/2411.15124v5)

**Self-rewarding / self-play / online AI feedback**
- Self-Rewarding LMs: Llama 2 70B acts as its own LLM-as-a-Judge and runs 3 iterations of iterative DPO. It outperformed Claude 2, Gemini Pro and GPT-4 0613 on AlpacaEval 2.0 — [Yuan et al., arXiv 2401.10020](https://arxiv.org/abs/2401.10020) †
- Meta-Rewarding adds a "meta-judge" step and was shown on Llama-3-8B-Instruct, improving AlpacaEval 2 LC win rate substantially (reported 22.9% → 39.4%) — [Wu et al., arXiv 2407.19594](https://arxiv.org/abs/2407.19594) †
- SPIN (self-play fine-tuning) uses no new preference labels: the model learns to tell SFT data apart from its own generations. Shown on Zephyr-7B-SFT — [Chen et al., arXiv 2401.01335](https://arxiv.org/abs/2401.01335) †
- Online AI Feedback (OAIF) labels on-policy samples with an LLM annotator during DPO-style training. It outperformed offline DPO and RLHF baselines in human evaluation — [Guo et al., arXiv 2402.04792](https://arxiv.org/abs/2402.04792) †

**Practical open-weight labelers and reward models**
- Prometheus 2 (7B and 8x7B) is an open evaluator LM for both direct scoring and pairwise ranking — [Kim et al., arXiv 2405.01535](https://arxiv.org/abs/2405.01535) †
- Skywork-Reward-V2 is a family of open reward models that includes sizes from 0.6B to 8B (Qwen3- and Llama-3-based), trained on large curated preference data — [Skywork, arXiv 2507.01352](https://arxiv.org/abs/2507.01352) †
- ArmoRM-Llama3-8B is a multi-objective, interpretable RM — [Wang et al., arXiv 2406.12845](https://arxiv.org/abs/2406.12845) †
- RewardBench is the standard way to check an off-the-shelf RM or judge before using it as a labeler — [Lambert et al., arXiv 2403.13787](https://arxiv.org/abs/2403.13787) †

### Inferences
- The cleanest student experiment is a direct replication of Lee et al. on TL;DR or HH-RLHF with a 0.5B-1.5B policy. Hold the pipeline fixed (SFT → RM → PPO/GRPO, or DPO) and vary only the label source: (a) original human labels; (b) a 7B-32B open judge such as Qwen2.5/Qwen3-Instruct or Llama-3.1-8B/70B served with vLLM, with position swapping and CoT; (c) a same-size judge (the policy's own base); (d) d-RLAIF, where the judge scores online in place of an RM. Lee et al.'s labeler-size and position-bias table predicts that (c) will be much noisier.
- Always randomize or swap A/B order and average both orders. The 56% position bias in the smallest labeler shows that small judges without debiasing produce substantially corrupted labels.
- At 0.5B-1.5B, self-rewarding (policy = judge) is unlikely to reproduce the 70B result, because judging ability scales with size (Lee et al. agreement table). A frozen external judge is the realistic variant.
- Report length-controlled win rates. Lee et al.'s raw-to-length-controlled drop (71% → 59%) shows that a large share of the apparent gain can be length.
- An open RM that fits on one GPU (Skywork-Reward-V2 0.6B-8B, ArmoRM-8B) can be used as a "gold" labeler. This mirrors Gao et al.'s synthetic-gold setup (see Q3) and makes a human-vs-AI-label study cheap.

### Gaps
- I found no controlled study that runs RLAIF vs RLHF with a sub-2B open policy and an open-weight labeler. Lee et al. use PaLM 2 XS, whose size is unpublished. Small-scale evidence is therefore extrapolated.
- I could not verify current API prices for cheap judges (GPT-4o-mini, Gemini Flash, Claude Haiku); check provider pricing pages.
- Self-rewarding results at ≤1.5B: I found no reliable source.

---

## Q2. RL with verifiable rewards (Tülu 3 RLVR, DeepSeek-R1-style GRPO, IFEval-style constraints): can they be mixed with an RM, and what happens at sub-2B?

### Takeaway
RLVR is cheap and works at 0.5B-1.5B on GSM8K-style math, but the gains vary widely across reward design, seed and contamination. Tülu 3 found that verifiable-only rewards beat mixing in RM scores at 8B. For general chat quality, RLVR is a small add-on after DPO (+1-3 points on GSM8K, MATH and IFEval at 8B), not a replacement for preference feedback. IFEval-style constraint rewards are the natural bridge to instruction following, but models overfit the small IFEval constraint set.

### Cited Findings
**Tülu 3 RLVR (AllenAI, Nov 2024)**
- Pipeline: data curation → SFT → DPO (length-normalized) → RLVR. RLVR tasks are GSM8K, MATH and IFEval-style constraints, with a constant reward for verifiably correct completions — [Lambert et al., arXiv 2411.15124](https://arxiv.org/html/2411.15124v5)
- Reward α = 10 if correct, else 0. The KL β sweep covered {0.1, 0.05, 0.03, 0.01}, and the final 8B uses β = 0.05. About 30k prompts: 7,473 GSM8K, 7,500 MATH, 14,973 IFEval — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- **Mixing RM + verifiable reward:** "using only verifiable rewards outperformed adding RM scores", and RM scores added noise, especially to averages — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- Initializing the PPO value model from a general RM gave the best GSM8K and averages. Starting RLVR from SFT or from DPO reached the same verifiable reward, but the SFT start incurred more KL. Stronger starting models gave better test performance. Lower β gave more KL and generally lower averages (overoptimization) — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- 8B gains DPO → final RLVR: GSM8K 84.3 → 87.6 (the fetched text also showed 83.4 in one place, an inconsistency in the source extraction), MATH 42.0 → 43.7, IFEval 81.1 → 82.4. The average rose only 64.7 → 65.1. At 70B, GSM8K was unchanged (93.5), MATH went 62.3 → 63.0 and IFEval 82.6 → 83.2 — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- The 70B KL β is reported inconsistently in the paper (0.07 in the Table 21 caption vs 0.7 in the text) — [Tülu 3](https://arxiv.org/html/2411.15124v5)

**GRPO and DeepSeek-R1**
- GRPO (from DeepSeekMath) drops PPO's value model and uses the group-mean reward of G samples per prompt as the baseline. This cuts memory, which matters on 1-4 GPUs — [Shao et al., arXiv 2402.03300](https://arxiv.org/abs/2402.03300) †
- DeepSeek-R1 uses rule-based accuracy and format rewards. The paper reports that distilling R1 outputs into small Qwen/Llama models (including Qwen2.5-1.5B) beats running large-scale RL directly on small models — [DeepSeek-AI, arXiv 2501.12948](https://arxiv.org/abs/2501.12948) †
- Dr. GRPO identifies a length bias and a difficulty bias in GRPO's normalization and proposes an unbiased variant — [Liu et al., arXiv 2503.20783](https://arxiv.org/abs/2503.20783) †

**Sub-2B results (Qwen2.5-0.5B/1.5B)**
- In arXiv 2509.21282, a GRPO variant (GR-PSPO) gets 39.7% vs 17.6% for clipped GRPO at 0.5B and 59.4% vs 37.8% at 1.5B on GSM8K. The baseline numbers show how sensitive small-model GRPO is to implementation — [arXiv 2509.21282](https://arxiv.org/html/2509.21282v1) (search-snippet level)
- A hobbyist SFT → GRPO pipeline on Qwen2.5-0.5B reports GSM8K rising from about 24% to about 50% at best. Binary reward beat tiered reward, seed spread was about 4-5 points, and the author suspects GSM8K contamination of the base model — [tripathysagar blog](https://tripathysagar.github.io/sagaTrip/13_grpo-reward-design.html) (non-peer-reviewed)
- A Groningen student thesis on Qwen variants found pure RL outperformed SFT→RL under a fixed output-token limit. 0.5B suffered when optimizing multiple objectives — [Steringa 2025 thesis](https://fse.studenttheses.ub.rug.nl/36470/1/bAI2025SteringaQE.pdf) (search-snippet level)
- SimpleRL-Zoo ran "zero-RL" across 10 base models including Qwen2.5-0.5B and 1.5B, Llama-3.1-8B and Mistral, and reported gains for small models along with model-family-specific behavior — [Zeng et al., arXiv 2503.18892](https://arxiv.org/abs/2503.18892) †
- "RL for Reasoning in Small LLMs: What Works and What Doesn't": DeepSeek-R1-Distill-Qwen-1.5B with GRPO on about 7k curated math problems, 4×A40 for 24h (about $42), raised AIME24 from 28.8% to 46.7%. Instability appeared with longer training — [Dang & Ngo, arXiv 2503.16219](https://arxiv.org/abs/2503.16219) †
- 1-shot RLVR: a single training example raised Qwen2.5-Math-1.5B on MATH500 from 36.0% to 73.6% — [Wang et al., arXiv 2504.20571](https://arxiv.org/abs/2504.20571) †
- TinyZero reproduced R1-Zero-style behavior on Countdown with Qwen2.5-3B for a few tens of dollars. Its README reports that 0.5B did not learn to reason in that setup — [TinyZero GitHub](https://github.com/Jiayi-Pan/TinyZero) †

**Caveats: spurious rewards and contamination**
- Shao et al. report RLVR lifting Qwen2.5-Math-7B on MATH-500 by 21.4 points with *random* rewards, vs 29.1 points with ground truth. Format-only reward gave +13.8 and incorrect labels +24.1. These did *not* transfer to Llama3.1-8B-Instruct or OLMo2-7B — [Shao et al., arXiv 2506.10947](https://arxiv.org/abs/2506.10947?context=cs); ICML 2026 version: [PMLR v306](https://proceedings.mlr.press/v306/shao26d.html)
- A rebuttal attributes the effect to MATH-500 contamination in Qwen. On a leakage-free dataset only accurate rewards gave steady gains — [Wu et al., arXiv 2507.10532](https://arxiv.org/html/2507.10532v2)
- RLVR may mostly sharpen sampling: base models match or beat RLVR models at large pass@k — [Yue et al., arXiv 2504.13837](https://arxiv.org/abs/2504.13837) †

**Instruction-following verifiable rewards**
- IFBench / "Generalizing Verifiable Instruction Following" introduces new out-of-distribution verifiable constraints and IFTrain constraints for RLVR. It reports that models overfit IFEval's small constraint set and that RLVR on diverse constraints improves generalization — [Pyatkin et al., arXiv 2507.02833](https://arxiv.org/abs/2507.02833) †
- The Tülu 3 SFT mix includes about 30k "Persona IF" examples, plus 65,530 IF-augmented prompts used only in DPO and RLVR — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- OLMo 3 RLVR mixes math, code, instruction-following and chat prompts in the RL stage (Dolci-Think-RL), using the Open-Instruct codebase — [OLMo 3 model card](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/README.md); report [arXiv 2512.13961](https://arxiv.org/pdf/2512.13961)

### Inferences
- **Hybrid reward experiment:** take the InstructGPT-style RM trained on HH-RLHF/UltraFeedback. For prompts that have a checker (GSM8K answers, IFEval-style constraints), give r = r_verifiable (e.g., 10/0) instead of, or in addition to, the RM score. Compare against RM-only and verifiable-only. Tülu 3's negative result at 8B (adding RM hurt) is a prior worth testing at 0.5-1.5B. Per-source reward normalization is the obvious knob to sweep.
- GRPO on Qwen2.5-0.5B/1.5B-Instruct for GSM8K plus IFEval-style constraints fits on 1-4 A100s with TRL's GRPOTrainer or verl and vLLM rollouts. Use ≥3 seeds (expect 4-5 points of spread), and report contamination-robust evals (GSM-Plus/GSM-Symbolic-style variants) given the Qwen contamination debate.
- Use Llama-3.2-1B or SmolLM2-1.7B as a non-Qwen control, so the results do not hinge on Qwen-specific spurious-reward effects.
- Expect at most small chat-quality gains (AlpacaEval/MT-Bench) from RLVR. Evaluate the alignment tax on general benchmarks, since RLVR is narrow.

### Gaps
- No authoritative paper reports Tülu-3-style RLVR plus RM mixing specifically at 0.5-1.5B. The small-model GSM8K numbers above come from variable-quality sources.
- The 2026 small-model RLVR study [arXiv 2604.18381](https://arxiv.org/html/2604.18381) (low-data RLVR on small language models) was found only by title and snippet. Its findings were not read.

---

## Q3. Data-centric ideas: preference data quality and filtering, on- vs off-policy, K>2 rankings, data scaling, LIMA-style curation, synthetic data, rejection sampling / best-of-N, PPO-ptx

### Takeaway
The data choices with the largest documented effects are: (1) preference-pair quality and source, the biggest single lever in Ivison et al.; (2) including on-policy completions (Tülu 3, Tajwar et al.); (3) more *unique* prompts rather than more pairs per prompt (Tülu 3); (4) small, high-quality SFT sets (LIMA, AlpaGasus). Rejection-sampling / best-of-N fine-tuning is a cheap, stable baseline worth comparing against PPO. Weight interpolation or PPO-ptx addresses the alignment tax.

### Cited Findings
**Preference data quality and algorithm**
- Ivison et al. (NeurIPS 2024) rank the factors as preference data > learning algorithm > reward model > policy prompts. The quality of the chosen/rejected *preference labels* matters more than the quality of the generations. PPO beats DPO by up to 2.5% on math and 1.2% overall. Scaling the RM helps math (up to 5%) but helps other areas only marginally. The recommended recipe is synthetic preference data + PPO + a large RM — [Ivison et al., arXiv 2406.09279](https://arxiv.org/abs/2406.09279v1); [HF papers summary](https://huggingface.co/papers/2406.09279.md)

**On-policy vs off-policy**
- Tajwar et al. (ICML 2024): methods that sample on-policy and use a "negative gradient" (pushing down likelihood on dispreferred responses) beat offline and max-likelihood objectives. They are mode-seeking — [Tajwar et al., arXiv 2404.14367](https://arxiv.org/abs/2404.14367); [PMLR](https://proceedings.mlr.press/v235/tajwar24a.html)
- In Tülu 3, adding on-policy completions (from the Tülu 3 SFT model) to the off-policy pool improved DPO over fully off-policy data — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- Online vs offline alignment: the performance gap is attributed to on-policy sampling and data coverage, not just to offline data quality — [Tang et al., arXiv 2405.08448](https://arxiv.org/abs/2405.08448) †

**Prompt scaling and duplication (Tülu 3)**
- More unique prompts improved DPO. A 383k set built by duplicating prompts (several pairs per prompt) performed about the same as a 64k set, with slight drops on DROP, GSM8K and AlpacaEval. Unused (new) prompts scored slightly better than reused SFT prompts, and combining both was best. Final preference mixes were 271,409 pairs (8B) and 334,302 (70B) — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- Tülu 3's "what did not work" section lists online DPO and rejection sampling as unfruitful at their scale. I saw the section headings but could not read the body — [Tülu 3](https://arxiv.org/html/2411.15124v5)

**K>2 rankings (InstructGPT's K=4-9)**
- InstructGPT collects rankings of K=4-9 completions and trains on all C(K,2) pairs per prompt as one batch element, to avoid overfitting from correlated pairs — [Ouyang et al., arXiv 2203.02155](https://arxiv.org/abs/2203.02155) †
- Theory: MLE under the K-wise Plackett-Luce model vs splitting into pairs. Both converge, and the paper analyzes the efficiency trade-offs of K-wise comparisons — [Zhu, Jordan & Jiao, arXiv 2301.11270](https://arxiv.org/abs/2301.11270) †
- The DPO paper derives a Plackett-Luce (K-way ranking) generalization — [Rafailov et al., arXiv 2305.18290](https://arxiv.org/abs/2305.18290) †
- West-of-N: generate N responses and label the best and worst with an RM to create synthetic pairs. This improves RM accuracy, a cheap way to exploit K>2 samples — [Pace et al., arXiv 2401.12086](https://arxiv.org/abs/2401.12086) †
- UltraFeedback provides 4 rated completions per prompt, so ranking/listwise and "best vs worst" vs "best vs random" binarization ablations are free — [Cui et al., arXiv 2310.01377](https://arxiv.org/abs/2310.01377) †

**Data size scaling for SFT and RM**
- In Stiennon et al. (TL;DR), doubling RM training data gave about +1.1% RM validation accuracy, and doubling RM size about +1.8% — [Stiennon et al., arXiv 2009.01325](https://arxiv.org/abs/2009.01325) †
- Gao et al.: a synthetic "gold RM" labels data for proxy RMs. Overoptimization scales predictably with proxy RM size and data size. This is a cheap template for data-scaling curves without humans — [Gao et al., arXiv 2210.10760](https://arxiv.org/abs/2210.10760) †
- An open reproduction of OpenAI's TL;DR RLHF with Pythia 1B/2.8B/6.9B documents the implementation details needed for a credible small-scale baseline — [Huang et al., arXiv 2403.17031](https://arxiv.org/abs/2403.17031) †

**LIMA-style curated SFT and filtering**
- LIMA fine-tuned LLaMA-65B on 1,000 curated examples with no RLHF. Its responses were equivalent to or preferred over GPT-4's in 43% of cases, 58% vs Bard and 65% vs DaVinci003 — [Zhou et al., arXiv 2305.11206](https://arxiv.org/abs/2305.11206) †
- AlpaGasus used ChatGPT to filter Alpaca's 52k examples down to about 9k high-scoring ones, and the filtered model beat the full-data model — [Chen et al., arXiv 2307.08701](https://arxiv.org/abs/2307.08701) †
- Superfiltering uses a small model (GPT-2) to compute instruction-following difficulty (IFD) scores for filtering, which is cheap at student scale — [Li et al., arXiv 2402.00530](https://arxiv.org/abs/2402.00530) †
- For reasoning, very small curated sets also work: LIMO (817 examples) and s1 (1k examples + budget forcing), both at 32B — [LIMO arXiv 2502.03387](https://arxiv.org/abs/2502.03387) †; [s1 arXiv 2501.19393](https://arxiv.org/abs/2501.19393) †

**Synthetic data from stronger models**
- Tülu 3's SFT mix has 939,344 prompts, including persona-driven synthetic data: Persona MATH 149,960, GSM 49,980, Algebra 20,000, Python 34,999, IF 29,980 — [Tülu 3](https://arxiv.org/html/2411.15124v5)
- Zephyr (distilled SFT + distilled DPO) and Magpie show that fully synthetic SFT and preference data can approach official instruct models — [Zephyr](https://arxiv.org/abs/2310.16944) †; [Magpie](https://arxiv.org/abs/2406.08464) †

**Rejection sampling / best-of-N fine-tuning**
- RAFT (Reward rAnked FineTuning): sample K responses, keep the top-reward one, and run SFT on it. It is iterative and more stable than PPO — [Dong et al., arXiv 2304.06767](https://arxiv.org/abs/2304.06767) †
- ReST runs Grow (sample) and Improve (filter by reward and fine-tune offline) loops, shown on machine translation — [Gulcehre et al., arXiv 2308.08998](https://arxiv.org/abs/2308.08998) †
- ReST-EM uses binary verifiable rewards on MATH and APPS (PaLM 2). Self-generated filtered data outperformed fine-tuning on human data — [Singh et al., arXiv 2312.06585](https://arxiv.org/abs/2312.06585) †
- Llama 2-Chat used rejection-sampling fine-tuning for the early RLHF iterations (V1-V4), followed by PPO. Rejection sampling was done with the 70B model and distilled into the smaller ones — [Touvron et al., arXiv 2307.09288](https://arxiv.org/abs/2307.09288) †

**Alignment tax: PPO-ptx and alternatives**
- PPO-ptx mixes pretraining-distribution gradients into PPO and reduces regressions on SQuAD, DROP, HellaSwag and WMT relative to plain PPO — [Ouyang et al., arXiv 2203.02155](https://arxiv.org/abs/2203.02155) †
- Model averaging (interpolating the weights of the pre-RLHF and post-RLHF models) gave the best alignment-vs-forgetting Pareto front among the methods compared — [Lin et al., "Mitigating the Alignment Tax of RLHF", arXiv 2309.06256](https://arxiv.org/abs/2309.06256) †
- SmolLM3 merges APO-aligned weights with an earlier (mid-training) checkpoint to preserve long-context ability. This is a modern instance of the interpolation fix — [SmolLM3 blog](https://www.huggingface.co/blog/smollm3); merging details via secondary [W&B report](https://wandb.ai/byyoung3/ml-news/reports/HuggingFace-s-new-LLM-SmolLM3--VmlldzoxMzUxODEzMg)

### Inferences
Cheap, well-posed experiments at 0.5B-1.5B:
1. **Label-source × on-policy grid:** off-policy UltraFeedback pairs vs on-policy pairs (sample 4 completions from your SFT model and label with a 7B-32B judge or an open RM), with DPO or PPO held fixed.
2. **K-wise vs pairwise RM:** with K=4 UltraFeedback completions, compare (a) InstructGPT's all-pairs-per-prompt batching, (b) a Plackett-Luce listwise loss, (c) best-vs-worst only, (d) best-vs-random (Zephyr binarization), at equal annotation budget.
3. **RM data-scaling curve:** train RMs on 1k/4k/16k/64k HH-RLHF or TL;DR pairs. Measure RM accuracy and downstream best-of-N or PPO gold reward, using a large open RM as gold (Gao et al.'s design).
4. **LIMA-style SFT ablation:** 1k curated (filtered by IFD/Superfiltering or judge score) vs 10k random vs the full set, before preference tuning.
5. **Best-of-N / RAFT vs PPO:** iterative rejection-sampling fine-tuning with the RM as a cheap, stable baseline. Report KL and win rate.
6. **Alignment tax:** PPO vs PPO-ptx vs post-hoc weight interpolation. Measure the tax on HellaSwag/ARC/MMLU, and SQuAD/DROP to mirror InstructGPT.

### Gaps
- I did not retrieve explicit SFT data-size scaling curves at sub-2B scale. InstructGPT's own data-size ablations were not checked this session.
- The Tülu 3 "what did not work" bodies (online DPO, rejection sampling) were not readable. The numeric on- vs off-policy deltas exist only in a figure.

---

## Q4. Rubric-based / checklist rewards (2025-2026) and other cheap recent ideas

### Takeaway
Rubric and checklist rewards turn an LLM judge's holistic score into per-criterion checks, optionally mixed with programmatic verifiers. They emerged in mid-2025 as the main way to extend RLVR to non-verifiable instruction following. They are cheap to try with an open judge plus GRPO. The published evidence is at 7B+ (RLCF on Qwen2.5-7B; RaR on medicine and science), so a 0.5B-1.5B study would be novel.

### Cited Findings
- **Rubrics as Rewards (RaR)** (Scale AI; arXiv July 2025, revised Oct 2025; NeurIPS 2025 / ICLR 2026 listings): checklist-style rubrics serve as rewards for on-policy GRPO. The best method gives up to 28% relative improvement on HealthBench-1k over Likert-based rewards and matches or beats expert-reference rewards. v2 reports up to +31% on HealthBench and +7% on GPQA-Diamond over LLM-as-judge baselines — [Gunjal et al., arXiv 2507.17746](https://arxiv.org/html/2507.17746v2); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10008552)
- **RLCF: "Checklists Are Better Than Reward Models"** (CMU/Apple, NeurIPS 2025): instruction-specific checklists are scored by AI judges plus verifier programs and combined into a reward. On Qwen2.5-7B-Instruct it was the only method to improve all 5 benchmarks: +4 points FollowBench hard satisfaction rate, +6 InFoBench, +3 Arena-Hard win rate. It also works off-policy for Llama-3.1-8B-Instruct and OLMo-2-7B-Instruct. Data: WildChecklists, 130k instructions with checklists (HF `viswavi/rlcf`); code at github.com/viswavi/RLCF — [Viswanathan et al., arXiv 2507.18624](https://arxiv.org/html/2507.18624v2); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a6837c1dd021f76f1b4098e3722052a8-Abstract-Conference.html)
- **Synthetic rubric generation at scale** for reward modeling (Oct 2025) — [arXiv 2510.07743](https://arxiv.org/pdf/2510.07743v2) (title/snippet only)
- **Rubric anchors**: an open-sourced Qwen-30B-A3B model trained with rubric-based RL — [arXiv 2508.12790](https://arxiv.org/pdf/2508.12790v1) (snippet only)
- **RIFL / AdvancedIF** (Meta, late 2025): a rubric-based instruction-following RL pipeline reporting +6.7% absolute on AdvancedIF, with the benchmark released — [arXiv 2511.10507](https://arxiv.org/html/2511.10507v2) (snippet only)
- **2026 follow-ups:** Scale's "Rubric-Guided Self-Distillation" calls rubric-based RL "increasingly becoming the default recipe for post-training on open-ended tasks" — [arXiv 2606.12507](https://arxiv.org/pdf/2606.12507) (snippet). POW3R (May 2026) adapts per-criterion reward weights during training — [Scale Labs](https://labs.scale.com/papers/not-every-rubric-teaches-equally). Robust Rubric Rewards (RLR3) beat plain RLVR on Qwen3-VL-30B-A3B, a VLM — [arXiv 2605.30244](https://arxiv.org/html/2605.30244)
- Scale's enterprise rubric experiment: Qwen3-4B-Instruct-2507 trained with domain rubrics surpassed zero-shot GPT-4.1 on a narrow task, with very small n (51 train / 41 test) — [Scale blog](https://scale.com/blog/enterprise-rar)
- Other cheap ideas: d-RLAIF (judge-as-reward, no RM; see Q1) — [Lee et al.](https://arxiv.org/html/2309.00267v3). OAIF (online DPO with an LLM annotator) — [arXiv 2402.04792](https://arxiv.org/abs/2402.04792) †

### Inferences
- **Concrete small-scale rubric experiment:** use WildChecklists (or generate checklists for HH-RLHF/UltraFeedback prompts with a 7B-14B open model). Score each policy sample per checklist item with a 7B-8B judge, plus Python verifiers for format/length/keyword items. Train a 0.5B-1.5B policy with GRPO. Compare against (a) a scalar Bradley-Terry RM (the InstructGPT baseline), (b) a Likert LLM-judge reward, and (c) the checklist reward, on IFEval/IFBench, AlpacaEval-LC and Arena-Hard-style evals.
- The cost is dominated by judge inference: G samples × C checklist items × prompts. Batching checklist items into one judge call (as RLCF and RaR do with aggregated scoring) keeps it within 1-4 GPU budgets if the judge is served with vLLM on one GPU.
- Rubric rewards resist some reward hacking relative to a learned scalar RM. Test this by tracking RM-score vs gold-judge divergence over training.

### Gaps
- I found no published rubric/checklist-reward results with policies ≤2B. The 2026 Scale papers (RGSD, POW3R) and the 2604.18381 small-model RLVR study were seen only as titles or snippets, so their details are unverified.

---

## Q5. Modern open recipes as reference points (Tülu 3, Zephyr, SmolLM2/3, OLMo 2/3, 2025-2026 successors)

### Takeaway
The modern open recipe is SFT on a large synthetic and curated mix → DPO-family on on-policy, AI-judged preferences → RLVR on verifiable prompts, optionally with model merging. Tülu 3 introduced it (Nov 2024), and OLMo 2 (Jan 2025) and OLMo 3 (Dec 2025) adopted it. SmolTulu shows it transfers to a 1.7B model. This is the natural "modern baseline" to put next to an InstructGPT reproduction.

### Cited Findings
- **Tülu 3** (AllenAI, Nov 2024): SFT (939k prompts) → length-normalized DPO (on-policy + off-policy, GPT-4o-judged; 271k pairs for 8B) → RLVR (about 30k GSM8K/MATH/IFEval prompts, PPO, α=10, β=0.05). Fully open data and code (Open-Instruct) — [arXiv 2411.15124](https://arxiv.org/html/2411.15124v5)
- **SmolTulu** (Dec 2024): applies the Tülu 3 pipeline to SmolLM2-1.7B. The learning-rate-to-batch-size ratio has task-dependent effects: higher ratios help reasoning (ARC, GSM8K), lower ratios help IFEval and HellaSwag. Ablations ran at 135M. Reported IFEval 67.7%, GSM8K 51.6%, claimed state of the art among sub-2B models for instruction following — [Alrashed, arXiv 2412.08347](https://arxiv.org/abs/2412.08347)
- **Zephyr-7B** (Oct 2023): distilled SFT (UltraChat) + distilled DPO (UltraFeedback); recipes in the HF alignment-handbook — [arXiv 2310.16944](https://arxiv.org/abs/2310.16944) †; [alignment-handbook](https://github.com/huggingface/alignment-handbook) †
- **SmolLM2** (Feb 2025): post-training is SFT on SmolTalk followed by DPO on UltraFeedback — [Allal et al., arXiv 2502.02737](https://arxiv.org/abs/2502.02737) †
- **SmolLM3** (3B, July 2025): a reasoning mid-training stage (blog: 35B-token dataset trained for about 140B tokens; the model card says "140B reasoning tokens", a minor inconsistency), then SFT, then Anchored Preference Optimization (APO, a DPO variant), then checkpoint merging — [HF blog](https://www.huggingface.co/blog/smollm3); [model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)
- **OLMo 2** (Jan 2025): post-training follows the Tülu 3 recipe (SFT → on-policy DPO → RLVR) — [OLMo et al., arXiv 2501.00656](https://arxiv.org/abs/2501.00656) †
- **OLMo 3 / 3.1** (Dec 2025): post-trained on the Dolci suite, with separate mixes for SFT (reasoning and tool use), DPO (contrastive preferences, multi-turn for Instruct) and RLVR (math, code, IF, chat), for both "Think" and "Instruct" variants. Open-Instruct is used for DPO and RLVR — [OLMo 3 report arXiv 2512.13961](https://arxiv.org/pdf/2512.13961); [Olmo-3-7B-Think card](https://huggingface.co/allenai/Olmo-3-7B-Think/blob/main/README.md); [Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/OLMo-3.1-32B-Instruct-SFT)
- **DeepSeek-R1 distills** (Jan 2025): Qwen2.5-1.5B distilled from R1 reasoning traces, a reference point for "synthetic data from a stronger model" vs RL at small scale — [arXiv 2501.12948](https://arxiv.org/abs/2501.12948) †

### Inferences
- For a semester project, the strongest framing is a 2x2 or 3-way comparison on one 0.5B-1.5B base (e.g., Qwen2.5-0.5B/1.5B, Llama-3.2-1B, SmolLM2-1.7B): (i) InstructGPT-style SFT → RM → PPO(-ptx) on human data (HH-RLHF/TL;DR); (ii) the same with AI labels (RLAIF / d-RLAIF); (iii) a Tülu-3-style SFT → on-policy DPO → RLVR (± checklist rewards). SmolTulu gives published sub-2B numbers to sanity-check (iii).
- Tooling: TRL (SFT/DPO/PPO/GRPO trainers), Open-Instruct (Tülu/OLMo RLVR), OpenRLHF or verl (Ray + vLLM rollouts), and the alignment-handbook recipes. These are known to run 1-2B models on 1-4 GPUs (general knowledge; no specific benchmark source found this session).
- Tune the learning-rate/batch-size ratio per task. SmolTulu shows the optimum differs between reasoning and IF tasks at small scale.

### Gaps
- I found no "Tülu 4" or other 2026 AllenAI successor recipe. OLMo 3/3.1 (Dec 2025) is the most recent AllenAI post-training reference I found. OLMo 3's quantitative ablations (on-policy DPO "delta learning", RLVR hyperparameters) were not read this session.
- I did not find a 2026 open release of a sub-2B model trained with a rubric-plus-RLVR recipe.
- A SmolLM3 or SmolLM successor technical report with post-training ablations from 2026 was not located.
