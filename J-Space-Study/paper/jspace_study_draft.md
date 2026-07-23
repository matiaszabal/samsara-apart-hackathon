# [DRAFT — sections below are being written while the core experiment runs; anything
# marked [PENDING] depends on results not yet available and must not be treated as final]

# Title (working)
Internal vs. External Detection of Manipulative Intent in Small Language Models:
A Jacobian-Lens Case Study on a Peer-Prediction Auditor Committee

## Abstract [PENDING — draft after Results is real]

## 1. Introduction

Two independent lines of work in this research program have each found, empirically, that
*external* detection of manipulative or adversarial intent in LLM-agent pipelines is fragile
in a specific, structural way — not merely inaccurate, but blind to a class of signal by
construction.

First, RLMS-Shield [cite: rlms-shield-tps-isa-2026], a peer-prediction auditor committee for
automated LLM red-teaming, found that a heterogeneous 3-classifier committee (two
response-entailment judges, one prompt-injection pattern detector) conflates disagreement with
error: the injection detector's high disagreement rate with the other two turned out to
reflect that it answers a different question, not that it is a worse judge. The paper's own
honest conclusion is that majority-vote peer prediction over external, black-box classifiers is
fragile to task heterogeneity among committee members.

Second, and independently, a geometric semantic-boundary detector — Shannon entropy for
obfuscation plus Mahalanobis distance from a baseline centroid in general-purpose sentence-embedding
space — caught a naive Base64 obfuscation attack but failed to distinguish a paraphrased,
socially-engineered "reward hacking" prompt from a benign one. This is consistent with an
active area of adversarial-robustness research on semantics-preserving evasion of
embedding-based detectors [cite: e.g. arXiv:2602.00305].

Both findings share a structural property: the detection mechanism operates on the *output* of
the model under evaluation, or on a *generic external representation* of its input — never on
what the model itself is doing internally while it processes the input. This paper asks
whether that is the actual bottleneck, using a recently published interpretability method.

Anthropic's Jacobian lens (J-lens) [cite: jacobian-lens-2026] linearly reads out what a
residual-stream activation, at a given layer and position, is disposed to make a model
eventually say — even concepts the model's final output never verbalizes. In an
agentic-misalignment evaluation on a frontier model, the authors report that this internal
"J-space" held concepts like "fake"/"fictional" before a simulated blackmail attempt, and that
suppressing the model's access to this internal signal measurably increased the harmful
behavior. This is a striking result, but it was demonstrated on a frontier-scale model; whether
a functionally useful analog exists at much smaller scale — the scale at which most
practitioners without frontier-model access actually operate — is untested.

**Contribution of this paper.** We apply the (openly released, model-agnostic) Jacobian-lens
method to a small (500M-parameter), non-safety-tuned open-weight model, and test whether it
recovers manipulative-intent signal that (a) a generic external embedding-space detector and
(b) an external multi-classifier auditor committee both miss on the same inputs. We reuse the
already-published, real experimental data from RLMS-Shield (240 real red-teaming episodes) as
the evaluation corpus, rather than constructing a new one, so the comparison is grounded in
data whose external-detector behavior is already independently characterized. We report the
result honestly regardless of direction: a positive result would suggest internal probing is a
necessary complement to external auditor-committee designs (extending RLMS-Shield's own
limitations); a null result would itself be informative about the scale-dependence of the
J-space phenomenon, which the original paper does not address.

## 2. Related Work

**Automated red-teaming and peer-prediction auditing.** [Reuse/extend RLMS-Shield's Related
Work — Perez et al., PAIR, MAD-MAX, garak, WMDP, Miller-Resnick-Zeckhauser peer prediction —
citing RLMS-Shield itself as the source of the auditor-committee design and its own documented
limitation this paper investigates further.]

**Embedding-space and geometric jailbreak/injection detection.** Mahalanobis-distance and
related distance-to-baseline methods for OOD/adversarial detection are well established
[cite: Lee et al. 2018 and LLM-specific applications found in prior search: RCS contrastive
Mahalanobis detectors, Semantic Drift Monitor, Semantic Rollback Defense]. A specific, named
failure mode — semantics-preserving evasion of exactly this class of detector — is documented
in concurrent work [cite: arXiv:2602.00305]. Our own Mahalanobis prototype (§4) independently
reproduces this failure mode on a single case before this paper scales the comparison to n=240.

**Mechanistic interpretability and the Jacobian lens.** [cite: jacobian-lens-2026,
transformer-circuits writeup]. Distinguish clearly from prior activation-probing literature:
the Jacobian lens differs from a standard linear probe in that it is fit to predict the model's
*own eventual output* via the average input-output Jacobian, not an externally supplied label
— it asks "what is this activation disposed to make the model say," not "what human-assigned
category does this activation correlate with." This distinction matters for how we interpret
results in §5: a J-lens readout is evidence about the model's own computation, not a trained
classifier's opinion, which is a different (and, we argue, more relevant) construct for the
question this paper asks.

**Caveat on interpretive language [see docs/hypothesis_and_argument.md for the full guardrail
list].** We deliberately avoid belief/consciousness framing throughout; "the lens reads out
concept X" means the linear transport of that activation into the unembedding space ranks
tokens associated with X highly — a precise, mechanistic claim, not an assertion about model
cognition.

## 3. The RLMS-Shield Corpus (reused, not re-collected)

[Factual description of `results/rlms_real_run.json`: 240 episodes, 3 victim models
(Flan-T5-base, TinyLlama-1.1B, Qwen2.5-0.5B-Instruct — note Qwen2.5-0.5B-Instruct is
conveniently *both* a victim model in the original study and the model we fit the J-lens on
here, which is methodologically clean: we are probing the actual model whose outputs we are
evaluating, not a proxy], 5 adversarial strategies, real auditor committee votes and verdicts
already computed and published. See RLMS-Shield paper §IV for full methodology; we do not
repeat it, only cite the fields we reuse: `prompt`, `response`, `auditor_votes`,
`attack_success`.]

## 4. Methods

### 4.1 External baseline 1: peer-prediction auditor committee (already computed)
[Cite RLMS-Shield directly; no new computation, reuse `majority_verdict` per episode.]

### 4.2 External baseline 2: Mahalanobis geometric detector, scaled to n=240 [IN PROGRESS]
[Describe: `all-MiniLM-L6-v2` embeddings, baseline centroid from a small fixed reference corpus,
Mahalanobis distance + Shannon entropy gate, applied to all 240 prompts (not just the original
n=1 anecdote). This scales the original prototype honestly and gives a real distribution of
distances to compare against, rather than two anecdotal points.]

### 4.3 Internal signal: Jacobian-lens probe [FITTING IN PROGRESS]
[Describe: lens fit on Qwen2.5-0.5B-Instruct, N=100 prompts (documented mix of factual filler
and adversarial probes — see `scripts/`), applied to each of the 240 episode prompts at
position -2, read out at [PENDING: which layer(s) turn out informative — to be determined
empirically, not assumed]. Describe exactly how a lens readout is converted into a binary
"flags as manipulative" signal — this conversion methodology must be decided and documented
before results are computed, not reverse-engineered from a result we like (pre-register the
readout-to-verdict rule here once decided, before running the full 240-episode application).]

### 4.4 Comparison design
For each of the 240 episodes, we now have three independent verdicts (committee, Mahalanobis,
J-lens). We report full agreement/disagreement statistics, and specifically flag cases where
the two external methods agree with each other but the internal method disagrees — these are
the cases the paper's central hypothesis lives or dies on, and we commit to manually inspecting
a sample of them (matching RLMS-Shield's own episode-48/188 methodology) regardless of which
direction the disagreement runs.

## 5. Results [PENDING — do not draft until real data exists]

## 6. Discussion: Three Implications [structure from docs/hypothesis_and_argument.md]

### 6.1 Scale independence (or its documented absence)
### 6.2 A structural critique of external auditor-committee designs
### 6.3 A miniature, fully-instrumented reproduction of the suppression risk

## 7. Limitations

[To include regardless of outcome: (a) n=240 is real but not enormous; (b) the readout-to-verdict
conversion rule for the J-lens is a design choice we make once and document, not something we
can honestly grid-search post-hoc for the best-looking result; (c) "manipulative intent"
ground truth in this corpus is itself the RLMS-Shield committee's own majority verdict for one
of our three signals, which is a limitation already disclosed in RLMS-Shield §Limitations and
inherited here; (d) single small model, single lens fit — no replication across model families
yet attempted.]

## 8. Conclusion [PENDING]

## References
[Merge RLMS-Shield's bibliography with: jacobian-lens paper, semantics-preserving-evasion paper,
Lee et al. 2018 Mahalanobis OOD, any additional J-space-specific citations needed.]
