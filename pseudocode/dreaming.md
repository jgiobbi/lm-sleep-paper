# Pseudocode: dreaming (self-improvement)

Source: Behrouz et al. 2026, §3.4 (pp. 9–10). Builds on SEAL (Zweiger et al. 2025) and ReST-EM (Singh et al. 2024).
This part is **not** in the interactive demo.

## Idea

After consolidation, the model practices on synthetic data it writes for itself ("dreams"), and learns **which dreams help**.
This is not ordinary fine-tuning: the thing being trained by RL is the *generator of training data*.

## One dreaming round

```python
def dreaming_round(model, tasks, m, k, b):
    """tasks: list of (C, tau). C = context holding the new knowledge,
       tau = a function that scores the model on the downstream evaluation."""

    good_dreams = []
    for (C, tau) in tasks:

        # 1. GENERATE m dreams from the context.
        #    In every MoE block the router ALSO picks one random expert,
        #    so unrelated knowledge leaks into generation (novel combinations).
        dreams = [sample(model, prompt=C, router="normal + one random expert")
                  for _ in range(m)]

        # 2. SELECT: keep the k dreams with the highest importance score,
        #    plus b random ones for diversity.
        #    Importance is based on the gradient of the SFT loss on the dream:
        #        g_i = grad_theta  L_SFT(dream_i, theta)
        #    (our reading: ranked by a norm of g_i; the paper does not spell this out)
        scored = sorted(dreams, key=lambda d: importance(grad(L_SFT(d, model))), reverse=True)
        chosen = scored[:k] + random.sample(scored[k:], b)

        # 3. ADAPT + 4. SCORE: for each chosen dream, fine-tune an ISOLATED COPY (LoRA)
        for d in chosen:
            model_i = lora_finetune(copy(model), d)          # theta' <- SFT(theta, d)
            reward  = 1 if tau(model_i) > tau(model) else 0  # paper Eq. 5
            if reward == 1:
                good_dreams.append((C, d))

    # 5. REWARD -> update the generator with ReST-EM:
    #    supervised fine-tune the generator on the dreams that earned reward 1.
    model = rest_em_update(model, good_dreams)
    return model
```

## Things worth noticing

- The reward checks a **task score** (`tau`), not whether a fact in the dream is true.
- Each dream gets its own throwaway copy, so a bad dream cannot damage the main model. Only the generator is updated from the dreams that worked.
- SEAL alone has three problems the paper names for use in continual learning: inner-loop SFT is expensive (few dreams per round), iterative self-edits can cause forgetting, and sampling only reaches knowledge the model already has. The random expert targets the third; running consolidation first targets the second.
- Evidence: in Table 3 (knowledge incorporation, no-context SQuAD), removing dreaming drops the four-level model from 46.2% to 36.2% (n = 200 passages). Removing the random expert (44.7) or the gradient-based selection (45.2) costs much less.
