# Contributing to OcuCycle

Thank you for your interest in contributing to **OcuCycle**!

## License & Pure Apache-2.0 Policy

OcuCycle is licensed strictly under the **Apache License 2.0**. All contributions and runtime dependencies MUST remain permissively licensed (**Apache-2.0, MIT, BSD, ISC, or CC0**). Do **not** add `AGPL-3.0`, `GPL`, or `SSPL` runtime packages.

## Development Setup

### Prerequisites
- Python 3.12+
- Node.js 20+
- FFmpeg & FFprobe on your `PATH`

### 1. Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q backend/tests
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev      # Hot-reload dev server on :5173
npm run build    # Production build served by FastAPI
```

## Pull Request Guidelines
1. Keep changes focused and modular — pure CV/data logic belongs under `backend/src/visionops/core/` (re-exported via `backend/src/ocucycle/`) with no HTTP/UI imports.
2. Add or update unit/integration tests in `backend/tests/` for every new feature or bug fix.
3. Ensure `pytest -q backend/tests`, `alembic heads`, and `npm --prefix frontend run build` pass cleanly before opening a PR.
4. Never commit `.env` files, local media datasets (`data/`), SQLite databases (`var/`), or model weights (`models/`).
