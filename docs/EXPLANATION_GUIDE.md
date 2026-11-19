# Reading explanations — a short guide for clinicians

The score is a probability. The explanation tells you what moved *this*
patient's score relative to the average patient the model was trained on. It is
evidence for a conversation, not a causal claim.

## What you are looking at

| Element | What it means | What it does **not** mean |
| :--- | :--- | :--- |
| Risk percentage | Calibrated probability of readmission within 30 days | A guarantee, or a comparison between patients' worth |
| Risk band (Low/Medium/High) | Presentation thresholds at 35% and 65% | The model's decision threshold (that is 0.138 and is shown separately) |
| SHAP bars | Contribution of each feature to this score, in log-odds, relative to the training average | A cause, an intervention effect, or a treatment recommendation |
| LIME panel | A local linear approximation of the model around this patient | Independent confirmation of SHAP — the two answer different questions |
| Top factors | The three features with the largest absolute SHAP contribution | "The reason" for the readmission |

## How to use them

1. Read the percentage and band first. They are the model's output.
2. Check the top factors against the chart. If they contradict what you see
   clinically, trust the chart and say so in the note — a disagreement is
   information about the model, not an error by the clinician.
3. Compare with the what-if sandbox only for *discussion*: the sandbox re-scores
   the model, it does not predict what an intervention would do.
4. Treat any explanation for a patient far outside the training population as
   unreliable. The model has no way to say "I have never seen this".

## What we measure about explanations

`scripts/evaluate_explanations.py` reports, on held-out patients:

- **SHAP stability** — Spearman rank correlation of mean |SHAP| between two
  background samples. Low stability means the explanation would change if the
  run were repeated.
- **LIME fidelity** — local surrogate R². Low fidelity means the simple
  explanation does not actually reproduce the model in that neighbourhood.
- **Top-5 agreement** — Jaccard overlap between SHAP and LIME top features.
  These methods legitimately disagree; a low value is reported, not tuned away.

Results live in `reports/explanation_quality.json`. If the report is missing or
a threshold fails, per-patient explanations should be treated as illustrative.

## Known failure modes

- Correlated features share credit arbitrarily (e.g. utilisation counts).
- Rare categories (a drug almost never prescribed) produce large, unstable
  contributions.
- LIME output is a local fit: for out-of-distribution inputs it can look
  confident while being meaningless.
- Neither method explains the *patient*; both explain the *model*.
