## Summary
- What changed and why:

## Verification
- [ ] `python -m ruff check src tests eval`
- [ ] `python -m ruff format --check src tests eval`
- [ ] `python -m mypy src`
- [ ] `python -m pytest --cov=gateway --cov-fail-under=80`
- [ ] Re-ran `python eval/run_eval.py` (if behavior/perf changed)
