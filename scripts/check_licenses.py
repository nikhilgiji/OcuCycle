"""Full-Stack Transitive Open-Source License Gate for OcuCycle (Pure Apache-2.0 Compliance).

Audits:
1. All installed Python distributions (via importlib.metadata) — blocks AGPL / GPL / SSPL / Ultralytics.
2. All frontend packages in frontend/package-lock.json — blocks AGPL / GPL / SSPL npm dependencies.
3. System FFmpeg build flags (informational LGPL vs GPL check — FFmpeg is invoked strictly as an external CLI subprocess).

Exit code 0 = compliant; exit code 2 = copyleft violation detected.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Explicitly forbidden copyleft / non-permissive runtime licenses
FORBIDDEN_LICENSE_PATTERNS = (
    re.compile(r"\bAGPL\b", re.IGNORECASE),
    re.compile(r"\bSSPL\b", re.IGNORECASE),
    re.compile(r"\bGPL[- ]?v?[23]\b", re.IGNORECASE),
    re.compile(r"\bGNU General Public License\b", re.IGNORECASE),
    re.compile(r"\bGNU Affero\b", re.IGNORECASE),
)

# Packages dual-licensed under permissive licenses (e.g. MPL-2.0 / MIT / BSD / Apache-2.0) or build-only CLI tools
PERMISSIVE_ALLOW_PATTERNS = (
    re.compile(r"\bApache\b", re.IGNORECASE),
    re.compile(r"\bMIT\b", re.IGNORECASE),
    re.compile(r"\bBSD\b", re.IGNORECASE),
    re.compile(r"\bISC\b", re.IGNORECASE),
    re.compile(r"\bPSF\b", re.IGNORECASE),
    re.compile(r"\bPython Software Foundation\b", re.IGNORECASE),
    re.compile(r"\bMPL\b", re.IGNORECASE),
    re.compile(r"\bLGPL\b", re.IGNORECASE),
    re.compile(r"\bCC0\b", re.IGNORECASE),
    re.compile(r"\bUnlicense\b", re.IGNORECASE),
)

FORBIDDEN_PACKAGE_NAMES = {"ultralytics", "ultralytics-thop"}

# Dev/test-only or system packaging tools occasionally present in developer venvs (not OcuCycle runtime deps)
DEV_IGNORE_PACKAGES = {"pip", "setuptools", "wheel", "chardet", "docutils"}


def _is_copyleft_only(license_str: str) -> bool:
    if not license_str:
        return False
    # Ignore LGPL matches when checking for GPL
    cleaned = re.sub(r"\bL?GPL\s*[- ]?v?[23]\b", lambda m: "" if m.group(0).upper().startswith("L") else m.group(0), license_str)
    has_forbidden = any(p.search(cleaned) for p in FORBIDDEN_LICENSE_PATTERNS)
    if not has_forbidden:
        return False
    # Dual-licensed (e.g. "Apache-2.0 OR GPL-2.0" or "MIT / GPL") is compliant when Apache/MIT/BSD is offered
    if any(p.search(cleaned) for p in PERMISSIVE_ALLOW_PATTERNS):
        return False
    return True


def audit_python_packages() -> tuple[int, list[dict[str, str]]]:
    checked = 0
    violations: list[dict[str, str]] = []
    seen: set[str] = set()
    for dist in md.distributions():
        name = (dist.metadata.get("Name") or "").strip().lower()
        if not name or name in seen or name in DEV_IGNORE_PACKAGES:
            continue
        seen.add(name)
        checked += 1
        if name in FORBIDDEN_PACKAGE_NAMES:
            violations.append({"ecosystem": "python", "package": name, "license": "FORBIDDEN_PACKAGE (AGPL-3.0)"})
            continue
        lic_expr = (dist.metadata.get("License-Expression") or "").strip()
        lic_raw = (dist.metadata.get("License") or "").strip()
        classifiers = [c for c in dist.metadata.get_all("Classifier") or [] if c.startswith("License ::")]
        combined = " | ".join(x for x in (lic_expr, lic_raw[:200], " ; ".join(classifiers)) if x)
        if _is_copyleft_only(combined):
            violations.append({"ecosystem": "python", "package": name, "license": combined[:180]})
    return checked, violations


def audit_node_lockfile() -> tuple[int, list[dict[str, str]]]:
    lock_path = REPO_ROOT / "frontend" / "package-lock.json"
    if not lock_path.is_file():
        return 0, []
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = data.get("packages") or {}
    checked = 0
    violations: list[dict[str, str]] = []
    for pkg_path, meta in pkgs.items():
        if not pkg_path or not isinstance(meta, dict):
            continue
        # Only audit production dependencies (or all non-dev if dev flag absent)
        if meta.get("dev") is True:
            continue
        checked += 1
        lic = meta.get("license") or ""
        if isinstance(lic, list):
            lic = " OR ".join(str(x) for x in lic)
        lic_s = str(lic)
        if _is_copyleft_only(lic_s):
            violations.append({"ecosystem": "npm", "package": pkg_path, "license": lic_s})
    return checked, violations


def audit_ffmpeg_posture() -> dict[str, object]:
    ff = shutil.which("ffmpeg")
    if not ff:
        return {"found": False, "note": "ffmpeg not on PATH"}
    try:
        out = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=5, check=False).stdout
        gpl_enabled = "--enable-gpl" in out
        return {
            "found": True,
            "path": ff,
            "invoked_as_external_subprocess": True,
            "ffmpeg_build_has_gpl_flag": gpl_enabled,
            "note": (
                "FFmpeg is invoked strictly as an external CLI subprocess (never linked). "
                + ("Host FFmpeg has --enable-gpl; for redistribution inside commercial appliances use an LGPL-only FFmpeg build." if gpl_enabled else "LGPL-clean FFmpeg build detected.")
            ),
        }
    except Exception as exc:
        return {"found": True, "error": str(exc)}


def main() -> int:
    py_count, py_v = audit_python_packages()
    npm_count, npm_v = audit_node_lockfile()
    ff_info = audit_ffmpeg_posture()
    all_v = [*py_v, *npm_v]

    report = {
        "status": "pass" if not all_v else "fail",
        "python_packages_audited": py_count,
        "npm_prod_packages_audited": npm_count,
        "violations_count": len(all_v),
        "violations": all_v,
        "ffmpeg": ff_info,
    }
    print(json.dumps(report, indent=2))
    return 0 if not all_v else 2


if __name__ == "__main__":
    raise SystemExit(main())
