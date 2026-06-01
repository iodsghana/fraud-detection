# Model Card Template

`python src/train.py` writes the generated model card to `monitoring/model_card.md`.

The model card documents:

- Label semantics and the high-risk proxy limitation.
- Training mode and sample size.
- Two-stage architecture.
- ROC-AUC, average precision, Brier score, and confusion matrix.
- Permutation importance.
- Governance and leakage controls.
