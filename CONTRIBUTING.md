# Contributing to OcuCycle

Thank you for your interest in contributing to **OcuCycle**!

## License & Pure Apache-2.0 Policy

OcuCycle is licensed strictly under the **Apache License 2.0**. All contributions and runtime dependencies MUST remain permissively licensed (**Apache-2.0, MIT, BSD, ISC, or CC0**). Do **not** add `AGPL-3.0`, `GPL`, or `SSPL` runtime packages.

## Development Setup

### Prerequisites
- Python 3.12+ (recommended: [`uv`](https://docs.astral.sh/uv/) for lockfile-reproducible installs)
- Node.js 20+
- FFmpeg & FFprobe on your `PATH`

### 1. Backend
```bash
# Using uv (recommended — matches uv.lock)
uv sync --extra dev --extra ai --extra team
.venv/bin/pytest -q backend/tests

# Or standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q backend/tests
```

### 2. Frontend
```bash
cd frontend
npm ci
npm run dev      # Hot-reload dev server on :5173
npm run build    # Production build served by FastAPI
```

### 3. Security & License Pre-PR Checks
```bash
.venv/bin/python scripts/check_licenses.py
gitleaks detect --source . --verbose
uv run --with bandit bandit -r backend/src plugins scripts -lll -iii --exclude backend/tests
npm --prefix frontend audit --omit=dev --audit-level=high
```

## Pull Request Guidelines
1. Keep changes focused and modular — pure CV/data logic belongs under `backend/src/visionops/core/` (re-exported via `backend/src/ocucycle/`) with no HTTP/UI imports.
2. Add or update unit/integration tests in `backend/tests/` for every new feature, bug fix, or security control.
3. Ensure `pytest -q backend/tests`, `scripts/check_licenses.py`, `alembic heads`, and `npm --prefix frontend run build` pass cleanly before opening a PR.
4. Never commit `.env` files, local media datasets (`data/`), SQLite databases (`var/`), model weights (`models/`), or local security scan dumps (`docs/security/`).
