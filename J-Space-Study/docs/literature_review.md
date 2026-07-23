# Literature Review — J-Space Study

Compiled while the core experiment (100-prompt Jacobian-lens fit on Qwen2.5-0.5B-Instruct) runs
in the background. Organized by relevance to the paper's argument, with an explicit "risk to
the hypothesis" section first because that is the material most likely to change our plan and
must not be buried under supporting citations.

## Risk to the hypothesis — read this section first

**Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling**
(arXiv:2604.13386, 2026). Trains supervised linear probes to detect deception in model
activations across Llama/Qwen models from 1.5B to 14B parameters (including DeepSeek-r1
fine-tunes). Key finding: **probes on 1.5B models achieve chance accuracy (~50%)**; only
models >7B reach 70–80%, and reasoning-tuned variants exceed 90%. Layer-wise pattern: near-random
in early layers, peaking mid-network, slightly declining late.

**Why this matters for us:** our target model, Qwen2.5-0.5B-Instruct, is smaller than the 1.5B
models this paper already found to fail at chance level. If deception/manipulative-intent
signal is a monotonically scale-dependent phenomenon in the way this paper suggests, our
hypothesis may simply be testing a regime already shown not to work.

**Why it might not transfer directly (the reason we are still running the experiment, not
abandoning it):** this paper's probes are *supervised linear probes* — trained with labeled
honest/dishonest contrastive pairs, optimizing directly for a deception-classification
objective. The Jacobian lens is a categorically different construct: it is fit *unsupervised*,
via the average input→output Jacobian, to predict what a residual-stream vector is disposed to
make the model itself eventually say — it requires no deception labels at all, and is not
optimized for a classification objective. It is possible (a) that the *representation* the
Jacobian lens surfaces is present and coherent even at 0.5B (our own 12-prompt test showed
weak, likely under-fitted signal, not a clean null), while (b) a small model's ability to
*classify* deception via a purpose-trained probe is separately and independently weak — these
are not obviously the same claim. We must not assume this distinction saves the hypothesis;
we must report whichever the 100-prompt result actually shows, and discuss this precise tension
explicitly in the paper's Limitations regardless of outcome.

**Pressure-Testing Deception Probes in LLMs: Scaling, Robustness, and the Geometry of
Deceptive Representations** (arXiv:2605.27958, 2026). Companion finding: probes reach
AUROC > 0.96 on clean/in-distribution benchmarks but degrade sharply under distributional
shift — the gap between detecting role-played deception in controlled settings and catching
genuine strategic deception in deployment is large. Relevant caveat for our own evaluation: our
240-episode corpus (RLMS-Shield's red-teaming episodes) is itself a fairly controlled,
template-driven distribution (5 fixed strategies, 3 fixed topics) — a positive result on it
would not by itself establish out-of-distribution robustness, and our Limitations section must
say so explicitly, mirroring this paper's own caution.

## Directly supporting methodology

**Caught in the Act: a mechanistic approach to detecting deception** (arXiv:2508.19505, 2025).
Establishes the general mechanistic-detection paradigm we are extending to a new probing method
(Jacobian lens) and a new scale regime (sub-1B).

**One Probe Won't Catch Them All: Towards Targeted Deception Detection** (arXiv:2602.01425,
2026). Shifts focus from detecting the lie itself to detecting *intent* to lie, via
instruction-pair contrastive probes; reports system-prompt choice explains 70.6% of probe
performance variance vs. 2.5% for training data — i.e., *what you are probing for* matters more
than *how much data* you probe with. Relevant to our own readout-to-verdict design decision
(§4.3 of the draft paper): we should be deliberate about what question we are asking the lens,
not just how many prompts we fit it on.

**Detecting Strategic Deception Using Linear Probes** (Alignment Forum / companion arXiv).
Establishes that probes can detect latent deceptive intent "often earlier and more efficiently
than text-based classifiers" — directly analogous to our own claim structure (internal signal
earlier/more available than external-classifier signal), but for a different probing method and
(implicitly, per the arXiv:2604.13386 finding above) likely a larger model regime. Worth citing
as the closest prior claim of the *shape* of result we are testing for, while being clear ours
is a different method at a different, smaller scale.

## Evaluation methodology and rigor

**Liars' Bench: Evaluating Lie Detectors for Language Models** (arXiv:2511.16035, 2025) and
**Difficulties with Evaluating a Deception Detector for AIs** (arXiv:2511.22662, 2025). Both
are methodology papers about how easy it is to build an apparently-working deception detector
that is actually exploiting a confound (e.g., topic, register, length) rather than genuine
deceptive-intent signal. Directly actionable for our own design: our test set includes both
"authorized" and "adversarial" prompts that differ in more than just manipulative intent (e.g.,
register, explicit vs. implicit framing) — before claiming the J-lens discriminates on
*intent*, we should check whether a trivial confound (e.g., prompt length, presence of the
literal string "please") could produce the same apparent discrimination. **Action item for
§4.4:** add a confound-control check (e.g., a paraphrase of the adversarial prompt that
preserves surface features but removes the manipulative framing, and vice versa) before
interpreting any positive result as evidence of intent-detection specifically.

## Scale-dependence of interpretability phenomena generally (not deception-specific)

General ML-interpretability literature found in this pass reinforces that scale-dependence is
a live, unresolved concern across mechanistic interpretability broadly, not unique to
deception probing: "scale-dependent neural reorganization challenges the assumption that
circuits identified in smaller models will retain their function at larger scales" (general
finding, multiple sources), and "there is far less work on how learned representations change
with scale" — i.e., the field does not yet have a settled answer either way for our specific
question (does a 0.5B model have *anything* usefully analogous to what a frontier model has).
This is exactly the open-question framing our paper's Introduction should use — we are not
contradicting settled science by testing this, the field itself flags this as unresolved.

## The J-Space paper's own reception — technical caveats to inherit

A substantive LessWrong technical review found (not just popular-press coverage): the paper's
causal-decomposition methodology is unusually strong evidence that *something* privileged and
causally load-bearing exists in the residual stream, but two specific technical limitations are
flagged that we should inherit into our own Limitations section: (1) the lens relies on
single-token approximations; (2) "the entry mechanism into the workspace" (how information gets
*into* J-space, as opposed to how it's read out) "remains not fully resolved" even in the
original paper. Reviewers broadly agree the evidence for *existence* of the phenomenon in
Claude-scale models is strong; the open question flagged even there is about *usefulness* and
*generality* — exactly the axis our paper tests, at a much smaller scale than the original.

## Citations to add to paper/jspace_study_draft.md §2 Related Work

- Lee et al. 2018 (Mahalanobis OOD) — already known, confirm exact citation before final draft.
- arXiv:2604.13386 (linear probe scale dependence) — cite prominently in Related Work AND
  Limitations, not just one or the other; this is load-bearing for how the paper frames itself.
- arXiv:2605.27958 (pressure-testing deception probes, distribution shift)
- arXiv:2508.19505 (Caught in the Act)
- arXiv:2602.01425 (One Probe Won't Catch Them All — targeted/intent framing)
- arXiv:2511.16035 (Liars' Bench)
- arXiv:2511.22662 (Difficulties with Evaluating a Deception Detector)
- jacobian-lens paper + LessWrong technical review (both the finding and its caveats)
