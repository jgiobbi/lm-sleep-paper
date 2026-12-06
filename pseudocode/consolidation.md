# Pseudocode: memory consolidation (Knowledge Seeding)

Source: Behrouz et al. 2026, §3.2–3.3 (pp. 7–9). Notation follows the paper where possible.
Our reading of §3.3 is marked **(our reading)** where the text was ambiguous.

## Setting

The model is a transformer whose MLP layers form a chain of blocks that update at different frequencies (the Continuum Memory System, CMS):

```
y_t = MLP_fk( ... MLP_f2( MLP_f1( attention_out_t ) ) )     f1 >= f2 >= ... >= fk
block l updates its weights every C(l) steps (C(1) < C(2) < ... ; fast blocks first)
```

Each block is a sparse mixture of experts (MoE) with a router. Block `l` holds `s_l` experts.
The fast blocks are fragile; a block's knowledge is lost when its own weights update.
So **before block `l*-1` updates, its knowledge is consolidated into the next slower block `l*`.**

## One sleep step (runs when step count is a multiple of C(l*-1))

```python
def sleep_step(model, l_star):
    """Consolidate fast block (l_star - 1) into slower block l_star."""

    # (a) COMPUTE: the sender's scheduled base-weight update is computed
    #     from accumulated gradients (paper Eq. 2) but NOT applied yet.
    theta_new = theta[l_star - 1] - accumulated_update(l_star - 1)

    # (b) CONSOLIDATE
    # Teacher: model exactly as it is now (old theta[l_star-1] + its low-rank experts).
    teacher = model

    # Student: same model but with the prospective update theta_new in block l_star-1,
    # that block's low-rank experts reset, and ONE NEW low-rank expert in block l_star:
    #   A: (d x d_low), B: (d_low x d), d_low << d   (a small bottleneck FFN)
    A, B = init_low_rank_expert(d, d_low)
    student = model.with_(block[l_star - 1].weights = theta_new,
                          block[l_star - 1].experts = [],
                          block[l_star].experts    += [Expert(A, B)])

    freeze(all parameters of student except A, B)   # old knowledge cannot be overwritten

    D = sample_sequences(teacher)                   # teacher-generated data, no external data
    for step in range(n_steps):
        optimize A, B on the Knowledge Seeding objective (below)

    # (c) UPDATE
    apply(theta_new, to block l_star - 1)
    reset_experts(block l_star - 1)                 # "synaptic pruning": frees capacity
    activate(Expert(A, B), in block l_star)         # knowledge now lives in the slower block
```

**Implementation note from the paper:** instead of changing tensor shapes, allocate the extra experts up front and mask them out of the forward and backward pass until they are activated.

## Knowledge Seeding objective

Knowledge Seeding = "upward distillation": a smaller teacher passes knowledge to a larger-capacity student.
It has two parts.

**1. On-policy distillation (GKD-style).** `F` is a divergence between teacher and student token distributions; `lambda` is the fraction of student-generated outputs.

```
L(theta, theta_exp) = (1 - lambda) * E_{(x,y) ~ D}            [ F(LM_theta || LM_theta_exp)(y|x) ]
                    +      lambda  * E_{x ~ D} E_{y ~ LM_theta_exp(.|x)} [ F(LM_theta || LM_theta_exp)(y|x) ]
```

No backpropagation through the student's sampling distribution.

**2. Learning to Imitate (LTI), an RL reward.** Take a teacher-generated sequence `d`, keep a random prefix, ask the student to continue it, and reward similarity to the teacher's continuation `d`:

```
r(d_hat; d) = gamma * r_sem(d_hat; d) + (1 - gamma) * r_abs(d_hat; d)

r_sem : 1 if a frozen reward model judges d_hat and d to mean the same thing, else 0
r_abs : 1 - z(d_hat, d) / max(|d_hat|, |d|)   if z(d_hat, d) <= z0       (z = Levenshtein distance)
        0                                      otherwise
```

**Combined objective** (`alpha` trades distillation against imitation; the student samples `y`):

```
L_KS(theta, theta_exp) = E_{x ~ D} [ (1 - alpha) * E_{y ~ student}[ r(y) ]
                                    - alpha      * E_{y ~ student}[ D(teacher || student)(y|x) ] ]
```

The paper reports that distillation alone gave a student that held the knowledge but did not use it well when sampling, which motivated the imitation reward. **(our reading)** The ablation in Table 1 (math reasoning) is consistent with this: removing imitation learning costs about 2 points on AIME-24 (Qwen3-8B).

## Where to see the core step as runnable code

The demo implements the same idea at toy scale in `demo/index.html` (function `advance`, `kind === 'sleep'` branch):

| Paper | Demo |
|---|---|
| Fast block holds recent knowledge (in-context) | A buffer of the current task's examples (the "prompt") |
| Teacher = model with the fast knowledge | `promptMix(...)`: prompt lookup blended with the weights' prediction |
| Student = frozen model + new low-rank expert | frozen backbone + older experts + `newExpert(rank)`; only the new expert trains |
| Distillation on self-generated sequences | KL to the teacher on random probe points (no task data) |
| Reset fast block after consolidation | The prompt buffer is cleared |
| RL imitation reward, router, multi-level schedule | **not included** |
