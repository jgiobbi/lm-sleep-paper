# Language Models Need Sleep: a learning guide

A standalone guide to **"Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories"** (Behrouz, Hashemi, Javanmard, Mirrokni; arXiv:2606.03979v2, July 2026).
Made for the DS 5690 AI SOTA paper presentations (Group 9: Qinxia Wang, Josh Giobbi).

**Start here:** [open the interactive demo](demo/index.html) (GitHub Pages: `https://jgiobbi.github.io/lm-sleep-paper/`), then read on.
No install is needed. The demo is one HTML file that also works offline.

Read in order: [1 Problem](#1-the-problem) → [2 Idea](#2-the-idea-in-one-picture) → [3 How it works](#3-how-it-works) → [4 Demo](#4-interactive-demo) → [5 Results](#5-results) → [6 Critique](#6-critique-and-open-questions) → [7 Uses](#7-where-it-could-be-useful) → [8 Questions](#8-questions-to-think-about) → [9 Repo map](#9-repository-contents) → [10 References](#10-references)

---

## 1. The problem

A deployed LLM learns in two places, and both have a flaw:

| Where knowledge lives | What goes wrong |
|---|---|
| **The context window** (in-context learning, ICL) | It is fast, but everything is gone when the prompt is gone. |
| **The weights** (pretraining, fine-tuning, LoRA) | Updating them again later tends to overwrite earlier skills (*catastrophic forgetting*). Re-pretraining on new data avoids that but is too expensive to do often. |

The authors compare this to anterograde amnesia: a model has its context (the "present") and its pretraining (the "distant past"), but no good path from one to the other.
Retrieval (RAG) sidesteps the problem with an external store, but the knowledge never enters the model.

**Question the paper asks:** how can a model move fragile short-term knowledge into stable long-term parameters, over and over, without forgetting what it already knows?

## 2. The idea in one picture

Humans consolidate memory partly during sleep. The paper argues a continual learner has no real "train time" and "test time", only two states:

- **Wake:** new input arrives and is processed.
- **Sleep:** little or no input; the model works on what it already holds.

```mermaid
flowchart LR
  W["WAKE: new input arrives; fast modules adapt in context"] --> S1["SLEEP stage 1, consolidation: distill the fast block into a new low-rank expert in a slower block"]
  S1 --> S2["SLEEP stage 2, dreaming: write synthetic practice data, keep what helps"]
  S2 --> W
```

The two sleep stages are loosely modeled on slow-wave sleep (consolidate and prune) and REM sleep (recombine and strengthen). The biology is the motivation, not the evidence.

## 3. How it works

### 3.1 Fast and slow blocks (the setting)

In a standard transformer there are two extremes. **Attention** is very fast memory (it only lasts one context). The **MLP/FFN layers** are frozen after pretraining.
The paper builds on *Nested Learning* / the *Continuum Memory System (CMS)* (Behrouz et al. 2025): put a **chain of MLP blocks** after attention, and let each block update its weights at a different frequency.
Fast blocks hold recent, fragile knowledge. Slow blocks hold older, stable knowledge. This already gives some *online* consolidation while the model is awake.

Each block is a **mixture of experts (MoE)**: several small FFNs plus a router that decides which experts a token passes through.
A **new expert** is simply one more small FFN added to a block's pool. It is *low-rank*: it squeezes the hidden size `d` down to a small `d_low` and back (`A: d x d_low`, `B: d_low x d`), so it is cheap.

### 3.2 Stage 1: consolidation (Knowledge Seeding)

Before a fast block updates (and would lose what it holds), its knowledge is copied into the next slower block:

```mermaid
flowchart LR
  X["tokens"] --> ATT["Attention: lasts one context"] --> F["Fast MLP block: updates often"] --> SL["Slower MLP block: MoE with experts 1..s"] --> OUT["output"]
  F -. "sleep: distill (teacher = old model, student = updated model + new expert)" .-> NE["New low-rank expert (A, B)"]
  NE --> SL
```

1. **Compute** the fast block's pending weight update, but do not apply it yet.
2. **Consolidate.** *Teacher* = the model as it is now. *Student* = the model with the pending update, the fast block's temporary experts cleared, and **one new low-rank expert** added to the slower block. Everything in the student is frozen **except the new expert**, so old knowledge cannot be overwritten.
3. **Train the expert** so the student matches the teacher. No external data is used; the teacher generates the sequences. The loss is on-policy distillation (GKD) plus an RL "Learning to Imitate" reward (semantic similarity + edit-distance similarity to the teacher's continuation).
4. **Update.** Apply the pending update, reset the fast block's experts (the paper calls this "synaptic pruning"), and activate the new expert.

Why "upward" distillation: the student has *more* capacity than the teacher, the reverse of usual distillation. Details and equations: [`pseudocode/consolidation.md`](pseudocode/consolidation.md).

### 3.3 Stage 2: dreaming

```mermaid
flowchart LR
  C["Context C with the new knowledge"] --> G["Generate m dreams; router adds one random expert"]
  G --> SEL["Select: top-k by gradient importance plus b random"]
  SEL --> FT["Fine-tune a separate copy on each dream (LoRA)"]
  FT --> EV["Score the downstream task"]
  EV --> R{"Improved?"}
  R -- "yes, reward 1" --> UP["Train the generator on good dreams (ReST-EM)"]
  R -- "no, reward 0" --> DROP["discard"]
  UP --> G
```

Dreaming is not just mixing contexts. The model **learns to write useful practice data for itself**: a dream is kept only if fine-tuning a copy on it improves the downstream score. The random expert injects unrelated knowledge during generation to encourage novel combinations.
Details: [`pseudocode/dreaming.md`](pseudocode/dreaming.md).

### 3.4 Key technical details at a glance

| Piece | What it does |
|---|---|
| CMS / multi-frequency MLP blocks | Gives a spectrum from fast (fragile) to slow (stable) memory. |
| Low-rank expert growth | Adds capacity instead of overwriting; only the new expert trains. |
| Knowledge Seeding (GKD + imitation RL) | Moves the fast block's knowledge into the new expert using self-generated data. |
| Reset of old experts | Frees capacity so growth stays bounded. |
| Random expert in the router (dreaming) | Mixes in unrelated knowledge when generating dreams. |
| Gradient-based dream selection + ReST-EM | Keeps dreams that help and trains the generator on them. |

## 4. Interactive demo

**File:** [`demo/index.html`](demo/index.html). Open it in any browser (or via GitHub Pages). It takes about 3 minutes.

**What it is:** a toy analogy of stage 1. A tiny classifier sees three tasks in a row (two new classes each, points in 2D). Three learners get the same stream:

| Panel | Learner | What you should see |
|---|---|---|
| A | Fine-tune all weights on the newest task only | Old tasks drop to about 0%: catastrophic forgetting. |
| B | Prompt only: a buffer of the current task's examples, replaced by the next task | Old tasks fade once their examples leave the prompt. |
| C | Same prompt, plus a **sleep** step that trains a new low-rank expert to absorb the prompt, then clears it | Old tasks stay mostly intact. |

**How to use it**
1. Predict first: after Task 3, which panel still answers Task 1?
2. Press the button repeatedly: Wake 1, Sleep 1, Wake 2, ... Watch the shaded regions and the accuracy bars (held-out points).
3. Move the **expert rank** slider (this restarts the run). Rank 1 is too small to hold the knowledge.

**Typical numbers** (default seed, rank 4): after Task 3, A scores 0 / 0 / 100%, B scores 0 / 5 / 100%, C scores 98 / 94 / 100% on Tasks 1 / 2 / 3. At rank 1, C falls to about 54 / 50 / 51%.
Across seeds 1–8 at rank 4, C kept 91–99% on Task 1 and 84–96% on Task 2. Panel B's leftover accuracy is luck of the frozen random backbone (0–98% on Task 1 depending on seed), so don't read much into it.

**What it leaves out (so it is not a replication of the paper):** the router and mixture of experts (the toy expert is always on and adds to the output), the RL imitation reward, the multi-level fast/slow schedule, and dreaming. The backbone is a frozen random network, not a pretrained model. "Distillation" here is KL divergence to the prompt-aided model on random probe points.
The code is in the page itself (`SleepEngine`, `advance`) and is commented. Mapping to the paper: bottom of [`pseudocode/consolidation.md`](pseudocode/consolidation.md).

**If the live demo fails:** screenshots of every step and a GIF are in [`figures/`](figures/) (`demo_rank4.gif`, `demo_rank4_step1.png` ... `demo_rank4_step6.png`, and `demo_rank1_final.png`).
**To run it locally:** download `demo/index.html` and double-click it. No server or internet needed.
**To host it:** in the repo's Settings → Pages, deploy from the `main` branch, root folder. The root `index.html` redirects to the demo.

## 5. Results

All numbers below are from the paper (the authors' own experiments). Higher is better unless noted.

**Knowledge incorporation** (Table 3; SQuAD facts, answered *without* the passage, SEAL's protocol). Left column: one passage; right: 200 passages in one continued-pretraining run.

| Method | n = 1 | n = 200 |
|---|---|---|
| Base model | 31.9 | 31.9 |
| Fine-tuned, no dreaming | 33.4 | 32.0 |
| SEAL | 46.7 | 43.2 |
| Sleep (Transformer) | 48.1 | 44.3 |
| Sleep (Transformer + four-level memory) | **48.9** | **46.2** |
| ... minus gradient-based selection | 47.1 | 45.2 |
| ... minus random expert | 48.0 | 44.7 |
| ... minus dreaming | 35.7 | 36.2 |

Removing dreaming costs 10.0 points at n = 200 (46.2 to 36.2), by far the biggest drop.

**Few-shot abstract reasoning** (Table 4): success rate ICL 0%, TTT 10%, SEAL 72.5%, **Sleep 80%**.

**Math reasoning, consolidation only** (Table 2; average@16):

| Model | Method | AIME-24 | AIME-25 | HMMT-25 |
|---|---|---|---|---|
| Qwen3-8B | Base (Instruct) | 73.8 | 68.1 | 42.4 |
| | SFT | 75.5 | 66.4 | 43.7 |
| | GRPO | 76.4 | 68.1 | 44.9 |
| | OPSD | 76.6 | 67.4 | 45.1 |
| | **Sleep** | **79.2** | **69.0** | **46.1** |
| Qwen3-1.7B | GRPO | 51.0 | 38.6 | 26.1 |
| | OPSD | 51.6 | 40.0 | 28.1 |
| | **Sleep** | **53.2** | **40.2** | **29.3** |

Ablation on Qwen3-8B (Table 1): without imitation learning 76.8 / 67.9 / 45.0; without expansion 78.2 / 67.9 / 44.9; without the semantic reward 78.9 / 69.2 / 44.5 (full Sleep: 79.2 / 69.0 / 46.1).

**Continual learning and long context** (figures; we describe them qualitatively):
- *Sequential translation* (two unseen languages, Manchu and Kalamang, Figure 5): ICL drops sharply when the languages are learned in sequence. Hope with more consolidation stages keeps far more; Hope-3 comes close to its single-language score. SFT and Cartridges forgot at least one language.
- *Class-incremental text classification* (CLINC, Banking, DBpedia, Figure 3): the Hope variant with consolidation beats EWC and InCA.
- *Long context* (LongHealth, QASPER, MK-NIAH, Figure 4; BABILong, Figure 6): consolidation helps over ICL and DuoAttention, and the authors report near-perfect BABILong scores up to 10M tokens.

**Cost** (Appendix B.5, math task): at equal step count SFT is about 4x cheaper than Sleep, but to reach the same scores SFT needs 4.3x, 3.6x and 4.8x more wall-clock time on AIME-24, AIME-25 and HMMT-25.

## 6. Critique and open questions

**What is convincing**
- The ablations point to real contributions: dreaming accounts for most of the knowledge-incorporation gain (Table 3), and the continual-translation result directly tests forgetting.
- The method is explicit about what is frozen and what trains, which makes the "no overwriting" claim easy to reason about.

**What to be careful about**
- **Many moving parts.** CMS/Hope, MoE, an RL imitation reward with a reward model, gradient-based selection, SEAL-style dreaming. It is hard to know which pieces a practitioner could skip.
- **Small margins on math.** Over GRPO on Qwen3-8B the gains are 2.8 (AIME-24), 0.9 (AIME-25) and 1.2 (HMMT-25) points. We did not see error bars or seed variance in the tables we read.
- **Scale.** Experiments use roughly 1B to 8B parameter models.
- **Architecture dependence.** Several continual-learning and long-context results use the Hope architecture, not a plain transformer (Table 3 does include a plain-transformer Sleep row).
- **Authors' own benchmarks and baselines.** No independent replication that we know of. An earlier version was submitted to ICLR 2026 (OpenReview link in references).
- **The dreaming reward checks a task score, not whether a fact is true.** A dream could help the score without being correct.
- **Cost is real but not free.** Consolidation and dreaming need extra offline training (distillation, RL, per-dream fine-tuning). The paper's one measurement (B.5, math) is favorable relative to SFT at equal accuracy, but it covers only that task.
- **Auditability.** Knowledge written into weights is harder to inspect or remove than documents in a retrieval store.
- **The biology is an analogy.** It motivates the design; it is not evidence that the method works.

**Open questions**
- How often should the model sleep, and how fast do experts accumulate on slow blocks over many cycles? The paper resets the *sender's* experts, but the receiving block grows with each sleep.
- What if the prompt knowledge was wrong or adversarial? Consolidation would make it permanent.
- Does the benefit survive larger models and real, messy streams of data?

*(We read the teacher/student definitions in §3.3 as described above; the paper's wording is terse, so check the original if you implement it.)*

## 7. Where it could be useful

Our reading, not claims from the paper:
- Assistants or agents that must keep learning from a user or a domain over weeks, without a full retraining cycle.
- Keeping a model's knowledge fresh (new documents, new terminology) without forgetting existing skills.
- Settings where facts should live *inside* the model (latency, privacy, no external store) rather than be retrieved.

Retrieval (RAG) remains the better choice when knowledge changes constantly, must be auditable, or must be deletable.

## 8. Questions to think about

1. **Weights vs notebook.** Our demo's prompt buffer is really a lookup table, like retrieval. What does writing knowledge into the weights buy you that a notebook cannot, and what does it cost?
2. **Predict a failure.** After many sleep cycles, each slow block has accumulated many experts. Where do you expect things to break: capacity, routing, stale knowledge, or something else? What would you change?
3. **Weigh a design choice.** The random expert injects unrelated knowledge while dreaming. When would that help, and when could it hurt?

## AI assistance

This guide, the demo code and the pseudocode were drafted with Claude (Anthropic), working from the paper and the group's slides. Claude checked the results tables against the paper's text and tested the demo in a headless Chrome browser. The numbers in section 4 ("Typical numbers") come from those runs of the demo.

## 9. Repository contents

```
README.md                      this guide
demo/index.html                interactive demo (one file; open in a browser)
pseudocode/consolidation.md    sleep step, Knowledge Seeding objective, mapping to the demo
pseudocode/dreaming.md         dreaming loop
figures/                       demo screenshots for every step and a GIF (fallback)
slides/                        the presentation deck (a supplement; this repo is complete without it)
index.html                     redirects to the demo (for GitHub Pages)
```

## 10. References

**The paper**
- Behrouz, A., Hashemi, F., Javanmard, A., & Mirrokni, V. (2026). *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories.* arXiv:2606.03979v2. https://arxiv.org/abs/2606.03979

**Additional resources (why each helps)**
1. Behrouz, A., & Mirrokni, V. (2026, Oct. 27). *The sleep framework: A new way for LLMs to retain knowledge in continual learning.* Google Research Blog. The authors' plain-language explainer of the two stages.
2. Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025). *Nested Learning: The Illusion of Deep Learning Architectures.* NeurIPS 2025. Introduces the multi-frequency memory view and the Hope architecture that Sleep extends.
3. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531. The standard teacher-to-student distillation; Knowledge Seeding reverses the capacity direction.
4. Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.* ICLR 2024. The on-policy distillation objective that Knowledge Seeding builds on.
5. Zweiger, A., Pari, J., Guo, H., Akyürek, E., Kim, Y., & Agrawal, P. (2025). *Self-Adapting Language Models (SEAL).* NeurIPS 2025. The generate, fine-tune, reward loop that dreaming builds on; Table 3 follows its setup.
6. Singh, A., et al. (2024). *Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models (ReST-EM).* TMLR; arXiv:2312.06585. The self-training algorithm that optimizes the dream generator.
7. Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. Why a small bottleneck (`d_low`) is cheap, and how each dream is fine-tuned.
8. Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks.* PNAS 114(13). The classic statement of catastrophic forgetting; EWC is one of the paper's baselines.
9. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex.* Psychological Review 102(3). The fast/slow memory idea that consolidation borrows from neuroscience.
10. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 33. The standard external-memory alternative that Sleep is contrasted with.
11. Brown, T., et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS 33. Defines in-context learning, the fast prompt-level learning the paper starts from.
12. Stickgold, R. (2005). *Sleep-dependent memory consolidation.* Nature 437. The neuroscience behind the sleep metaphor.
13. Behrouz, A., Hashemi, F., & Mirrokni, V. (2025). *Language Models Need Sleep: Learning to Self Modify and Consolidate Memories.* Submission to ICLR 2026, OpenReview. https://openreview.net/forum?id=iiZy6xyVVE. An earlier version of the paper; its public reviews are worth reading before judging the strengths and weaknesses.
