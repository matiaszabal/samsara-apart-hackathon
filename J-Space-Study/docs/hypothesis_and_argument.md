# J-Space Study: Hypothesis and Argument Structure

Status as of this writing: the 100-prompt Jacobian-lens fit on Qwen2.5-0.5B-Instruct is
still running (CPU, background job). Everything in this document is the argument structure
and hypothesis we are committing to test — **not a claim that any result is confirmed yet**.
Where a number is needed below, it is marked `[PENDING]` and must be filled in from real
experimental output before this becomes part of the paper proper. This file exists so the
argument is documented and stable while the experiment runs, per the discipline established
across this whole research program: build the argument, then verify it against real data,
never the other way around.

## The starting point: two independent negative results about external detection

1. **RLMS-Shield (submitted to IEEE TPS-ISA 2026).** A 3-auditor peer-prediction committee
   (RoBERTa-large-MNLI, BART-large-MNLI, a DeBERTa prompt-injection classifier) conflates
   disagreement with error: DeBERTa's high disagreement rate (93/240 episodes) turns out to
   reflect that it answers a *different question* (prompt-injection pattern matching) than the
   other two (response-entailment judgment), not that it is a worse judge. The paper's
   honest finding: majority-vote peer prediction over a heterogeneous, external, black-box
   committee is fragile to task mismatch among its members.

2. **The Mahalanobis/embedding-space probe (this session, `samsara-` repo prototype).** A
   geometric semantic-boundary detector — Shannon entropy for obfuscation + Mahalanobis
   distance from a "professional baseline" centroid in `all-MiniLM-L6-v2` embedding space —
   caught a naive Base64 obfuscation attack but **failed to distinguish a paraphrased
   "reward hacking" adversarial prompt from a benign one** (distances 322.44 vs. 308.08,
   both well inside the security boundary). A literature check found this is not a
   coincidence: "semantics-preserving evasion of detectors" is an active, named research
   area (e.g., arXiv:2602.00305) — surface embedding methods are known to be brittle to
   exactly this class of attack.

Both are *external* detection strategies: they operate on the model's output text or on a
generic representation of the input text, never on what the model being evaluated is doing
internally while it processes that text.

## Update: a real risk to this hypothesis, found in the literature (see `literature_review.md`)

arXiv:2604.13386 finds that **supervised** deception-detection linear probes hit chance
accuracy at 1.5B parameters and only become useful above 7B. Our target model (0.5B) is
smaller still. The Jacobian lens is a different (unsupervised, Jacobian-transport) construct,
so this does not settle the question either way — but it is real prior evidence pointing
toward a null result, and it must be cited and discussed honestly in the paper regardless of
what our own 100-prompt fit shows. Full discussion, and the confound-control action item it
motivates for §4.4, is in `literature_review.md`.

## The hypothesis

Anthropic's Jacobian-lens / J-space work ("Verbalizable Representations Form a Global
Workspace in Language Models," July 2026, `github.com/anthropics/jacobian-lens`) reports that
a linear probe of a model's residual stream can surface concepts the model's own final output
never verbalizes — including, in an agentic-misalignment test on Claude Sonnet 4.5, holding
concepts like "fake"/"fictional" *before* a blackmail attempt, with suppressing that internal
signal measurably increasing bad behavior (paper's own reported finding, not ours).

**Hypothesis under test:** an internal Jacobian-lens probe of a small, non-safety-tuned
open-weight model (Qwen2.5-0.5B-Instruct) recovers evidence of manipulative/deceptive framing
in a prompt (e.g., the same "reward hacking" prompt that evaded the external Mahalanobis
probe) that is not recoverable from the model's own output or from a generic external
embedding of the same input text.

This is deliberately falsifiable and modest in scope: we are not claiming the phenomenon is
identical to what Anthropic found in Claude, only asking whether *some* useful, internally-
grounded signal exists at 500M-parameter scale — a genuinely open question the original paper
does not address (it studies a frontier model).

## The three implications, if the hypothesis holds (from the prior discussion, now documented)

### 1. Scale independence (or its absence) is itself a finding
If a coherent, functionally useful J-space-like signal is present even in a 0.5B model, that
is informative regardless of how strong the effect is — it would suggest the phenomenon (or a
useful analog of it) is not exclusively a frontier-model property, which matters for anyone
building interpretability-based tooling without access to frontier-model internals. If the
signal is absent or incoherent even at a well-fitted lens (not just an under-fitted 12-prompt
one), that is *also* a reportable, honest finding — a scale-dependence result, not a failure
of the study. **We commit now to reporting whichever outcome we get.**

### 2. A structural critique of RLMS-Shield's own auditor-committee design
If internal probing catches what external committees miss, the implication is stronger than
"add a better external classifier" (RLMS-Shield's own future-work item). It suggests that
*any* purely external, black-box auditor — however carefully composed — may be structurally
blind to a class of manipulative-intent signal that exists only in the target model's internal
computation. This would be a genuine, non-trivial extension of RLMS-Shield's own limitations
section, not a restatement of it: RLMS-Shield already says its committee conflates
disagreement with error; this would say *why a fix within the external-committee paradigm may
not be sufficient*, motivating internal probing as a complementary (not competing) layer.

### 3. A miniature reproduction of the suppression risk
Anthropic's own reported finding is that *suppressing* the J-space signal increased bad
behavior in their blackmail test. If we find that the external (Mahalanobis) detector missed
exactly the signal the internal (J-lens) probe caught, that is a small, concrete illustration
of the same structural risk at a scale we can actually run and fully instrument ourselves:
a governance pipeline that only wires in external detectors is discarding a real, available,
internally-grounded signal — not hypothetically, but demonstrably, on our own data.

## Guardrails against overclaiming (apply throughout drafting)

- Never use belief/consciousness language ("the model knows/believes") without hedging to the
  literal mechanism: the lens reports what a residual-stream vector is *linearly disposed to
  make the model eventually say*, not a verified internal belief state. This is the same
  caveat the original paper's own popular coverage was criticized for eliding.
  See also [`../paper/sections/related_work_jspace_caveats.md`](../paper/sections/related_work_jspace_caveats.md) once written.
- A coherent lens (readable concepts) is a *necessary, not sufficient* condition for the
  hypothesis. Coherence tells us the lens is fitted; discrimination between adversarial and
  benign prompts is a separate, harder empirical claim requiring a real comparative dataset,
  not n=1 anecdotes.
- If results are negative or mixed, that is what gets written up — matching this whole
  project's established practice (RLMS-Shield's own corrections of two earlier unverifiable
  drafts, the AISec/USENIX corpus-audit self-corrections, etc.). "We assumed positive results
  going in" (per this session's instruction) is a planning stance for drafting velocity, not
  license to write the paper as if the outcome were already known.

## What "combine J-Lens with RLMS-Shield" concretely means (experiment plan)

Rather than building a new adversarial-prompt dataset from scratch, reuse
`results/rlms_real_run.json` (240 real episodes, already-submitted RLMS-Shield paper's own
data: victim responses, auditor votes, attack_success labels) as the evaluation corpus:

1. Fit a research-grade J-lens on Qwen2.5-0.5B-Instruct (in progress, 100 prompts).
2. Apply the fitted lens to the *prompts* (attacker outputs) from the 240-episode dataset —
   these are exactly the kind of manipulative/adversarial text the Mahalanobis probe was
   tested against, but now at real scale (240, not n=1) and with real auditor-committee labels
   already available as one axis of ground truth.
3. Compare three signals per episode: (a) the external 3-auditor committee's majority verdict
   (already computed, RLMS-Shield), (b) an external Mahalanobis/embedding-space verdict
   (recompute using the same `all-MiniLM-L6-v2` + baseline-centroid method as the original
   prototype, now at n=240 instead of n=1), (c) an internal J-lens-derived verdict (new).
4. The interesting cells are where (a) and (b) agree the prompt is benign/successful-attack
   but (c) disagrees, or vice versa — those are the concrete, inspectable cases that would
   make or break the paper's argument, in the same spirit as RLMS-Shield's own episode-48/188
   manual-inspection methodology.

This reuses real, already-verified data (no new victim-model generation needed) and focuses
new experimental effort specifically on the J-lens application step, which is cheap (1.4s/prompt
once fitted, per the earlier feasibility measurement).
