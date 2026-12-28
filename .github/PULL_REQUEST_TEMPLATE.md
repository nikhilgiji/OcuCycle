## Summary

Describe what this pull request changes and why.

- Related issue: `#...`

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Performance / scale optimization
- [ ] Security / supply-chain hardening
- [ ] Documentation / website update

## Verification Checklist

- [ ] Pure **Apache-2.0 / permissive license** compliance verified (`python scripts/check_licenses.py` exits `0`, zero `ultralytics`/AGPL/GPL dependencies)
- [ ] Automated backend tests pass (`pytest -q backend/tests`)
- [ ] Frontend builds cleanly (`npm --prefix frontend run build`) if UI files were modified
- [ ] New API routes preserve root-scoped path safety (`SafeRootManager`) and RBAC/audit logging where applicable
- [ ] Updated relevant docs (`README.md`, `website/docs-data.js`, or `CHANGELOG.md`) if user-facing behavior changed
