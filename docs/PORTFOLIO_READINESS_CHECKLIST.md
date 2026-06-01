# Portfolio Readiness Checklist

- Real Home Credit Kaggle CSVs replace synthetic data.
- Application, bureau, and previous-application tables are joined on `SK_ID_CURR`.
- Data dictionary is required and documented.
- Validation report covers schema, class balance, missingness, join coverage, and leakage guardrails.
- Two-stage anomaly plus supervised architecture is implemented.
- API exposes single, batch, explain, model info, health, and readiness endpoints.
- Tests cover features, joins, validation, decision tiers, and API contracts.
- Docker and CI are included.
