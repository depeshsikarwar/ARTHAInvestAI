# Contributing to ARTHA

Thank you for your interest in contributing to **ARTHA (Autonomous Research, Trading & Human Approval)**!

## Engineering Principles

1. **Deterministic Quant & Risk:** All indicator math, PnL, transaction costs, and risk validations must be deterministic Python code—never delegated to an LLM.
2. **Fail-Closed Safety:** The Independent Risk Guardian must reject any trade with missing risk parameters or limit breaches.
3. **No Fabricated Data:** Never hardcode fake financial metrics as real. Clearly label synthetic/demo data when offline.
4. **White-Box Transparency:** Every strategy compiled from natural language must remain inspectable by the user.

## Local Development

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
pytest -v
uvicorn tradingai.api:app --reload --port 8000
```

## Pull Request Checklist

- [ ] Added unit/integration tests in `tests/`
- [ ] All tests pass (`pytest -v`)
- [ ] No secrets or API keys committed
- [ ] Updated `README.md` or docstrings if public APIs changed
