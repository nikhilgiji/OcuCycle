"""F132 — Pairwise Model-A vs. Model-B Preference Capture Arena, Elo/Bradley-Terry, Bias Audits & RLHF Exporters.

Supports:
  - Blind randomized A/B position tracking (`displayed_left_model`, `blind_mode`, `rater_id`)
  - Iterative Elo leaderboard ranking across 3+ model checkpoints alongside win-rates
  - Preference Quality & Bias Auditor: position bias, verbosity/length bias (Pearson r),
    multi-rater Inter-Annotator Agreement (raw agreement % + Cohen's kappa), and transitivity cycles
  - Multi-framework exporters: VisionOps DPO, TRL Chat-DPO, KTO (binary desirable/undesirable
    including `both_bad` recovery), and Reward-Model JSONL.
"""

from __future__ import annotations

import json
import math
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _output_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    return json.dumps(val, sort_keys=True, ensure_ascii=False)


class PreferenceArenaStore:
    """Project-scoped append/query store for Model A vs. Model B visual preference judgments."""

    def __init__(self, store_file: Path) -> None:
        self.store_file = store_file.resolve()
        self.store_file.parent.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> list[dict[str, Any]]:
        if not self.store_file.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.store_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
        return rows

    def _save_all(self, rows: list[dict[str, Any]]) -> None:
        self.store_file.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        self.store_file.write_text(content, encoding="utf-8")

    def add_preference(
        self,
        *,
        project_id: str,
        image_root_alias: str,
        image_relative_path: str,
        prompt: str,
        model_a_name: str,
        model_b_name: str,
        model_a_output: Any,
        model_b_output: Any,
        winner: Literal["model_a", "model_b", "tie", "both_bad"],
        reason_tags: list[str] | None = None,
        notes: str = "",
        rater_id: str = "default_rater",
        displayed_left_model: str | None = None,
        blind_mode: bool = False,
    ) -> dict[str, Any]:
        if winner not in {"model_a", "model_b", "tie", "both_bad"}:
            raise ValueError(f"Unsupported winner value: {winner!r}")
        ma = model_a_name.strip()
        mb = model_b_name.strip()
        rec = {
            "id": f"pref_{uuid.uuid4().hex[:10]}",
            "created_at_utc": _utcnow_iso(),
            "project_id": project_id,
            "image_root_alias": image_root_alias,
            "image_relative_path": image_relative_path.replace("\\", "/"),
            "prompt": prompt.strip(),
            "model_a_name": ma,
            "model_b_name": mb,
            "model_a_output": model_a_output,
            "model_b_output": model_b_output,
            "winner": winner,
            "reason_tags": [str(t).strip() for t in (reason_tags or []) if str(t).strip()],
            "notes": notes.strip(),
            "rater_id": rater_id.strip() or "default_rater",
            "displayed_left_model": displayed_left_model.strip() if displayed_left_model else ma,
            "blind_mode": bool(blind_mode),
        }
        with self.store_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def delete_preference(self, pref_id: str) -> bool:
        rows = self._load_all()
        kept = [r for r in rows if r.get("id") != pref_id]
        if len(kept) == len(rows):
            return False
        self._save_all(kept)
        return True

    @staticmethod
    def _compute_elo_ratings(rows: list[dict[str, Any]], k_factor: float = 32.0, initial_elo: float = 1200.0) -> dict[str, float]:
        elo: dict[str, float] = {}
        for r in rows:
            ma = str(r.get("model_a_name") or "model_a")
            mb = str(r.get("model_b_name") or "model_b")
            w = str(r.get("winner") or "tie")
            elo.setdefault(ma, initial_elo)
            elo.setdefault(mb, initial_elo)
            if w == "both_bad":
                continue
            ra, rb = elo[ma], elo[mb]
            ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            eb = 1.0 - ea
            sa = 1.0 if w == "model_a" else (0.0 if w == "model_b" else 0.5)
            sb = 1.0 - sa
            elo[ma] = ra + k_factor * (sa - ea)
            elo[mb] = rb + k_factor * (sb - eb)
        return {m: round(v, 1) for m, v in elo.items()}

    def audit_preference_quality(self) -> dict[str, Any]:
        """Audit RLHF preference dataset for position bias, verbosity bias, IAA Cohen's kappa, and cycles."""
        rows = self._load_all()
        decisive = [r for r in rows if r.get("winner") in {"model_a", "model_b"}]

        # 1. Position bias (Left vs Right card selection)
        left_wins = 0
        right_wins = 0
        # 2. Length / verbosity bias
        longer_wins = 0
        length_compared = 0
        xs: list[float] = []  # length delta (len_a - len_b)
        ys: list[float] = []  # 1 if model_a won else -1

        # 3. Pairwise dominance graph for cycle detection
        h2h: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [wins_0, wins_1]

        for r in decisive:
            ma = str(r.get("model_a_name") or "model_a")
            mb = str(r.get("model_b_name") or "model_b")
            w = str(r.get("winner"))
            winner_model = ma if w == "model_a" else mb
            left_model = str(r.get("displayed_left_model") or ma)
            if winner_model == left_model:
                left_wins += 1
            else:
                right_wins += 1

            la = len(_output_text(r.get("model_a_output")))
            lb = len(_output_text(r.get("model_b_output")))
            if la != lb:
                length_compared += 1
                if (w == "model_a" and la > lb) or (w == "model_b" and lb > la):
                    longer_wins += 1
            xs.append(float(la - lb))
            ys.append(1.0 if w == "model_a" else -1.0)

            pair = tuple(sorted((ma, mb)))
            if winner_model == pair[0]:
                h2h[pair][0] += 1
            else:
                h2h[pair][1] += 1

        dec_n = len(decisive)
        left_rate = round((left_wins / dec_n) * 100.0, 1) if dec_n else 50.0
        pos_skew = round(abs(left_rate - 50.0), 1)
        pos_flag = "WARN" if (dec_n >= 6 and pos_skew >= 15.0) else "OK"

        longer_win_rate = round((longer_wins / length_compared) * 100.0, 1) if length_compared else 50.0
        pearson_r = 0.0
        if len(xs) >= 2:
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
            sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
            sy = math.sqrt(sum((y - my) ** 2 for y in ys))
            if sx > 0 and sy > 0:
                pearson_r = round(cov / (sx * sy), 4)
        verbosity_flag = "WARN" if (length_compared >= 6 and longer_win_rate >= 75.0) else "OK"

        # 4. Multi-rater Inter-Annotator Agreement (Cohen's kappa across shared items)
        by_item: dict[tuple[str, str, str, str], dict[str, str]] = defaultdict(dict)
        for r in rows:
            ma = str(r.get("model_a_name") or "model_a")
            mb = str(r.get("model_b_name") or "model_b")
            w = str(r.get("winner") or "tie")
            # Canonicalize pair order so swapped displays align
            if ma <= mb:
                key = (str(r.get("image_relative_path", "")), str(r.get("prompt", "")), ma, mb)
                verdict = ma if w == "model_a" else (mb if w == "model_b" else w)
            else:
                key = (str(r.get("image_relative_path", "")), str(r.get("prompt", "")), mb, ma)
                verdict = ma if w == "model_a" else (mb if w == "model_b" else w)
            rater = str(r.get("rater_id") or "default_rater")
            by_item[key][rater] = verdict

        rater_pairs_total = 0
        rater_pairs_agree = 0
        c1: Counter[str] = Counter()
        c2: Counter[str] = Counter()
        for rater_map in by_item.values():
            raters = sorted(rater_map.keys())
            if len(raters) < 2:
                continue
            for i in range(len(raters)):
                for j in range(i + 1, len(raters)):
                    v1 = rater_map[raters[i]]
                    v2 = rater_map[raters[j]]
                    rater_pairs_total += 1
                    c1[v1] += 1
                    c2[v2] += 1
                    if v1 == v2:
                        rater_pairs_agree += 1

        iaa_agreement_pct: float | None = None
        cohens_kappa: float | None = None
        if rater_pairs_total > 0:
            po = rater_pairs_agree / rater_pairs_total
            iaa_agreement_pct = round(po * 100.0, 1)
            all_labels = set(c1.keys()) | set(c2.keys())
            pe = sum((c1[lb] / rater_pairs_total) * (c2[lb] / rater_pairs_total) for lb in all_labels)
            cohens_kappa = round((po - pe) / (1.0 - pe), 4) if (1.0 - pe) > 1e-9 else (1.0 if po == 1.0 else 0.0)

        # 5. Preference Transitivity Cycles (A > B > C > A)
        adj: dict[str, set[str]] = defaultdict(set)
        for (m0, m1), (w0, w1) in h2h.items():
            if w0 > w1:
                adj[m0].add(m1)
            elif w1 > w0:
                adj[m1].add(m0)
        cycles: list[list[str]] = []
        nodes = sorted(adj.keys())
        for a in nodes:
            for b in sorted(adj[a]):
                for c in sorted(adj.get(b, set())):
                    if a in adj.get(c, set()) and a < b and a < c:
                        cycles.append([a, b, c, a])

        overall_health = (
            "WARN"
            if (pos_flag == "WARN" or verbosity_flag == "WARN" or len(cycles) > 0 or (cohens_kappa is not None and cohens_kappa < 0.4))
            else "HEALTHY"
        )
        return {
            "overall_health": overall_health,
            "total_votes": len(rows),
            "decisive_pairs": dec_n,
            "position_bias": {
                "left_wins": left_wins,
                "right_wins": right_wins,
                "left_win_rate_pct": left_rate,
                "skew_pct": pos_skew,
                "status": pos_flag,
            },
            "verbosity_bias": {
                "pairs_compared": length_compared,
                "longer_response_win_rate_pct": longer_win_rate,
                "length_win_pearson_r": pearson_r,
                "status": verbosity_flag,
            },
            "inter_annotator_agreement": {
                "shared_rater_pairs": rater_pairs_total,
                "raw_agreement_pct": iaa_agreement_pct,
                "cohens_kappa": cohens_kappa,
            },
            "preference_cycles": cycles[:10],
        }

    def list_preferences_with_leaderboard(self, *, limit: int = 200) -> dict[str, Any]:
        rows = self._load_all()
        stats: dict[str, dict[str, int]] = defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0, "both_bad": 0, "matches": 0})
        tag_counts: Counter[str] = Counter()

        for r in rows:
            ma = str(r.get("model_a_name") or "model_a")
            mb = str(r.get("model_b_name") or "model_b")
            w = str(r.get("winner") or "tie")
            stats[ma]["matches"] += 1
            stats[mb]["matches"] += 1
            if w == "model_a":
                stats[ma]["wins"] += 1
                stats[mb]["losses"] += 1
            elif w == "model_b":
                stats[mb]["wins"] += 1
                stats[ma]["losses"] += 1
            elif w == "tie":
                stats[ma]["ties"] += 1
                stats[mb]["ties"] += 1
            else:
                stats[ma]["both_bad"] += 1
                stats[mb]["both_bad"] += 1
            for tag in r.get("reason_tags") or []:
                tag_counts[str(tag)] += 1

        elo_map = self._compute_elo_ratings(rows)
        leaderboard = []
        for model, st in stats.items():
            decided = st["wins"] + st["losses"]
            win_rate = round((st["wins"] / decided) * 100.0, 1) if decided > 0 else 0.0
            leaderboard.append(
                {
                    "model": model,
                    "elo_rating": elo_map.get(model, 1200.0),
                    "matches": st["matches"],
                    "wins": st["wins"],
                    "losses": st["losses"],
                    "ties": st["ties"],
                    "both_bad": st["both_bad"],
                    "win_rate_pct": win_rate,
                }
            )
        leaderboard.sort(key=lambda x: (x["elo_rating"], x["win_rate_pct"], x["wins"]), reverse=True)

        decisive_pairs = sum(1 for r in rows if r.get("winner") in {"model_a", "model_b"})
        return {
            "total_votes": len(rows),
            "decisive_dpo_pairs": decisive_pairs,
            "leaderboard": leaderboard,
            "top_reason_tags": dict(tag_counts.most_common(20)),
            "quality_audit": self.audit_preference_quality(),
            "items": list(reversed(rows))[:limit],
        }

    def export_dpo_jsonl(
        self,
        output_dir: Path,
        *,
        include_ties: bool = False,
        filename: str = "dpo_preferences.jsonl",
        export_format: Literal["visionops_dpo", "trl_dpo", "kto", "reward_model"] = "visionops_dpo",
    ) -> dict[str, Any]:
        """Export preference judgments to VisionOps DPO, TRL Chat-DPO, KTO (binary), or Reward-Model JSONL."""
        rows = self._load_all()
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / filename

        exported = 0
        skipped = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                w = str(r.get("winner") or "")
                img = str(r.get("image_relative_path") or "")
                prompt = str(r.get("prompt") or "")

                if export_format == "kto":
                    # KTO recovers both decisive wins AND `both_bad` negative signals!
                    kto_items: list[tuple[Any, str, bool]] = []
                    if w == "model_a":
                        kto_items = [(r["model_a_output"], r["model_a_name"], True), (r["model_b_output"], r["model_b_name"], False)]
                    elif w == "model_b":
                        kto_items = [(r["model_b_output"], r["model_b_name"], True), (r["model_a_output"], r["model_a_name"], False)]
                    elif w == "both_bad":
                        kto_items = [(r["model_a_output"], r["model_a_name"], False), (r["model_b_output"], r["model_b_name"], False)]
                    elif include_ties and w == "tie":
                        kto_items = [(r["model_a_output"], r["model_a_name"], True), (r["model_b_output"], r["model_b_name"], True)]
                    else:
                        skipped += 1
                        continue
                    for comp, mname, desirable in kto_items:
                        fh.write(
                            json.dumps(
                                {
                                    "id": r["id"],
                                    "images": [img],
                                    "prompt": [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}],
                                    "completion": [{"role": "assistant", "content": _output_text(comp)}],
                                    "label": desirable,
                                    "model": mname,
                                    "reason_tags": r.get("reason_tags") or [],
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        exported += 1
                    continue

                if w == "model_a":
                    chosen, rejected = r["model_a_output"], r["model_b_output"]
                    chosen_model, rejected_model = r["model_a_name"], r["model_b_name"]
                elif w == "model_b":
                    chosen, rejected = r["model_b_output"], r["model_a_output"]
                    chosen_model, rejected_model = r["model_b_name"], r["model_a_name"]
                elif include_ties and w == "tie":
                    chosen, rejected = r["model_a_output"], r["model_b_output"]
                    chosen_model, rejected_model = r["model_a_name"], r["model_b_name"]
                else:
                    skipped += 1
                    continue

                if export_format == "trl_dpo":
                    out_row: dict[str, Any] = {
                        "id": r["id"],
                        "images": [img],
                        "prompt": [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}],
                        "chosen": [{"role": "assistant", "content": _output_text(chosen)}],
                        "rejected": [{"role": "assistant", "content": _output_text(rejected)}],
                        "chosen_model": chosen_model,
                        "rejected_model": rejected_model,
                        "reason_tags": r.get("reason_tags") or [],
                    }
                elif export_format == "reward_model":
                    out_row = {
                        "id": r["id"],
                        "images": [img],
                        "prompt": prompt,
                        "chosen": _output_text(chosen),
                        "rejected": _output_text(rejected),
                        "margin": 0.0 if w == "tie" else 1.0,
                        "chosen_model": chosen_model,
                        "rejected_model": rejected_model,
                        "rater_id": r.get("rater_id", "default_rater"),
                    }
                else:
                    out_row = {
                        "id": r["id"],
                        "image": img,
                        "root_alias": r.get("image_root_alias", "output"),
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "chosen_model": chosen_model,
                        "rejected_model": rejected_model,
                        "is_tie": w == "tie",
                        "reason_tags": r.get("reason_tags") or [],
                        "notes": r.get("notes") or "",
                        "created_at_utc": r.get("created_at_utc"),
                    }
                fh.write(json.dumps(out_row, sort_keys=True) + "\n")
                exported += 1

        schema_map = {
            "visionops_dpo": "visionops.dpo_rlhfv.v1",
            "trl_dpo": "trl.chat_dpo.v1",
            "kto": "trl.kto_binary.v1",
            "reward_model": "trl.reward_model_pair.v1",
        }
        return {
            "output_file": str(out_path),
            "exported_pairs": exported,
            "skipped_pairs": skipped,
            "export_format": export_format,
            "schema": schema_map[export_format],
        }
