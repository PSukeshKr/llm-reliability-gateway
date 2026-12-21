# Contributing

Thanks for contributing to `llm-reliability-gateway`.

## Workflow
- Solo maintenance happens directly on `main` using conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`).
- For external contributions, open a pull request describing the change and how you verified it.

## Verification Checklist
Run before committing:
```bash
python -m ruff check src tests eval
python -m ruff format --check src tests eval
python -m mypy src
python -m pytest --cov=gateway --cov-fail-under=80
```

If you modify caching, routing, repair, or safety logic, re-run `python eval/run_eval.py` and keep `eval/results.json` and `README.md` numbers in sync.
