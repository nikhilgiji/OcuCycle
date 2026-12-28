"""V3.0 Phase 3C — FiftyOne-Grade Embedding Similarity, Duplicate Clustering & Cross-Split Leakage Engine.

Engineered to scale from laptop CPUs to 1,000,000+ images:
- Compact float32 BLOB vector store + exact SHA-256 + 64-bit dHash indexes in SQLite WAL / PostgreSQL
- Pluggable embedder backends: local DINOv2 / CLIP / SigLIP (when present in ./models/) +
  always-available deterministic 128-dim Multi-Scale Spatial/Color/Edge/Frequency embedder
- Chunked BLAS matrix-vector similarity search (constant O(block_size) RAM, optional FAISS fast path)
- Exact duplicate detection (SQL GROUP BY sha256) + adjustable-threshold near-duplicate Union-Find clusters
- Cross-split data leakage audit matrix (train <-> val <-> test) directly on V3 Dataset Snapshots
- Deterministic NumPy SVD 2D PCA projection for interactive embedding scatter exploration
"""

from __future__ import annotations

import hashlib
import heapq
import importlib.util
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image, ImageOps
from sqlalchemy import (
    BigInteger,
    DateTime,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    func,
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Mapped, Session, mapped_column

from visionops.config import Settings
from visionops.core.similarity.vector_index import PersistentVectorIndexManager
from visionops.storage.analytics_models import SamplePredictionRow, SampleQualityRow
from visionops.storage.catalog import (
    DEFAULT_PROJECT_ID,
    AssetQueryFilter,
    MediaCatalog,
    V3Base,
    configure_sqlite_pragmas,
)
from visionops.storage.versioning import DatasetSnapshotRow, SplitItemRow, VersioningStore


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AssetEmbeddingRow(V3Base):
    __tablename__ = "v3_asset_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_PROJECT_ID, nullable=False)
    root_alias: Mapped[str] = mapped_column(String(32), default="output", nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    embedder_id: Mapped[str] = mapped_column(String(64), default="visionops-spatial-v1", nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    dhash_64: Mapped[str] = mapped_column(String(16), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    mtime_ns: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("project_id", "root_alias", "relative_path", "embedder_id", name="uq_v3_emb_asset"),
        Index("ix_v3_emb_scan", "project_id", "embedder_id", "id"),
        Index("ix_v3_emb_sha256", "project_id", "embedder_id", "sha256_hash"),
        Index("ix_v3_emb_dhash", "project_id", "embedder_id", "dhash_64"),
    )


@dataclass(frozen=True)
class EmbedderCapability:
    embedder_id: str
    display_name: str
    dim: int
    available: bool
    unavailable_reason: str | None = None
    backend_type: str = "cpu_builtin"


def _find_local_hf_embedder(models_dir: Path, keywords: tuple[str, ...]) -> Path | None:
    try:
        if not models_dir.exists():
            return None
        entries = sorted(models_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        try:
            lname = entry.name.lower()
            if entry.is_dir() and any(k in lname for k in keywords) and (entry / "config.json").exists():
                if any(entry.glob("*.safetensors")) or any(entry.glob("*.bin")):
                    return entry
        except OSError:
            continue
    return None


def get_embedder_registry(models_dir: Path | None = None) -> list[dict[str, Any]]:
    mdir = (models_dir or Path("./models")).resolve()
    torch_ok = importlib.util.find_spec("torch") is not None
    tf_ok = importlib.util.find_spec("transformers") is not None
    dino_dir = _find_local_hf_embedder(mdir, ("dinov2", "dinov3"))
    clip_dir = _find_local_hf_embedder(mdir, ("clip", "siglip"))

    items = [
        EmbedderCapability(
            embedder_id="visionops-spatial-v1",
            display_name="VisionOps Spatial-Chromatic Pyramid (128-d · Fast CPU)",
            dim=128,
            available=True,
            unavailable_reason=None,
            backend_type="deterministic_builtin",
        ),
        EmbedderCapability(
            embedder_id="dinov2-local",
            display_name="DINOv2 / DINOv3 ViT Embeddings (Local HF)",
            dim=768,
            available=bool(torch_ok and tf_ok and dino_dir is not None),
            unavailable_reason=None
            if (torch_ok and tf_ok and dino_dir is not None)
            else "Requires PyTorch, transformers, and a local DINOv2/DINOv3 HF directory in ./models/.",
            backend_type="neural_hf",
        ),
        EmbedderCapability(
            embedder_id="clip-local",
            display_name="CLIP / SigLIP Semantic Embeddings (Local HF)",
            dim=512,
            available=bool(torch_ok and tf_ok and clip_dir is not None),
            unavailable_reason=None
            if (torch_ok and tf_ok and clip_dir is not None)
            else "Requires PyTorch, transformers, and a local CLIP/SigLIP HF directory in ./models/.",
            backend_type="neural_hf",
        ),
    ]
    return [asdict(i) for i in items]


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(pil_img: Image.Image) -> str:
    """64-bit perceptual difference hash (resilient to minor resize/JPEG recompression)."""
    gray = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def compute_spatial_embedding_128(pil_img: Image.Image) -> np.ndarray:
    """Deterministic 128-dim L2-normalized visual descriptor (spatial color + HSV + edge orientation + grid)."""
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (64, 64, 3)

    # 1) 4x4 spatial grid mean RGB (48 dims)
    grid = arr.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)).reshape(-1)  # 48

    # 2) Smoothed global RGB histograms (12 bins x 3 = 36 dims; resilient to small JPEG/lighting shifts)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    hists = []
    for c in range(3):
        hc, _ = np.histogram(arr[:, :, c], bins=12, range=(0.0, 1.0))
        hc_f = np.convolve(hc.astype(np.float32) / (64.0 * 64.0), kernel, mode="same")
        hists.append(hc_f)
    rgb_hist = np.concatenate(hists)  # 36

    # 3) Smoothed HSV chromatic + saturation histogram (16 Hue + 8 Sat = 24 dims)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=16, range=(0.0, 1.0))
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=8, range=(0.0, 1.0))
    h_smooth = np.convolve(h_hist.astype(np.float32) / (64.0 * 64.0), kernel, mode="same")
    s_smooth = np.convolve(s_hist.astype(np.float32) / (64.0 * 64.0), kernel, mode="same")
    hsv_feat = np.concatenate([h_smooth, s_smooth])  # 24

    # 4) Gradient orientation & spatial edge energy (12 orient bins + 8 spatial edge cells = 20 dims)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.diff(gray, axis=1, append=gray[:, -1:])
    gy = np.diff(gray, axis=0, append=gray[-1:, :])
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)  # [0, 1]
    ori_hist, _ = np.histogram(ang, bins=12, range=(0.0, 1.0), weights=mag)
    ori_hist = ori_hist.astype(np.float32) / (float(mag.sum()) + 1e-6)  # 12
    edge_grid = mag.reshape(2, 32, 4, 16).mean(axis=(1, 3)).reshape(-1).astype(np.float32)  # 8

    vec = np.concatenate([grid * 1.4, rgb_hist * 1.1, hsv_feat * 1.2, ori_hist * 1.3, edge_grid * 1.0]).astype(np.float32)
    assert vec.shape == (128,)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


compute_spatial_descriptor_128 = compute_spatial_embedding_128


class VisionEmbedder:
    """Loads requested local HF embedder (DINOv2/CLIP) or falls back cleanly to visionops-spatial-v1."""

    def __init__(self, embedder_id: str, models_dir: Path) -> None:
        self.requested_id = embedder_id
        self.models_dir = models_dir.resolve()
        self.embedder_id = embedder_id
        self.dim = 128
        self._hf_model: Any | None = None
        self._hf_processor: Any | None = None
        self._device = "cpu"

        if embedder_id in {"dinov2-local", "clip-local"}:
            kws = ("dinov2", "dinov3") if embedder_id == "dinov2-local" else ("clip", "siglip")
            model_dir = _find_local_hf_embedder(self.models_dir, kws)
            if model_dir is not None:
                try:
                    import torch  # type: ignore[import-not-found]
                    from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

                    self._hf_processor = AutoImageProcessor.from_pretrained(str(model_dir))
                    self._hf_model = AutoModel.from_pretrained(str(model_dir))
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                    self._hf_model.to(self._device).eval()
                    self.dim = int(getattr(self._hf_model.config, "hidden_size", 512))
                    return
                except Exception:
                    self._hf_model = None
            raise RuntimeError(
                f"Embedder {embedder_id!r} requires PyTorch, transformers, and local weights in {self.models_dir}."
            )
        elif embedder_id == "auto":
            self.embedder_id = "visionops-spatial-v1"
            self.dim = 128
        elif embedder_id != "visionops-spatial-v1":
            raise ValueError(f"Unknown embedder_id: {embedder_id!r}")

    def embed_pil(self, pil_img: Image.Image) -> np.ndarray:
        if self._hf_model is not None and self._hf_processor is not None:
            import torch  # type: ignore[import-not-found]

            inputs = self._hf_processor(images=pil_img.convert("RGB"), return_tensors="pt").to(self._device)
            with torch.no_grad():
                out = self._hf_model(**inputs)
                if hasattr(out, "image_embeds") and out.image_embeds is not None:
                    feat = out.image_embeds[0]
                elif hasattr(out, "pooler_output") and out.pooler_output is not None:
                    feat = out.pooler_output[0]
                else:
                    feat = out.last_hidden_state[0, 0]
                vec = feat.detach().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-8 else vec
        return compute_spatial_embedding_128(pil_img)

    def embed_text(self, text: str) -> tuple[np.ndarray | None, str]:
        """Encode natural-language text via local CLIP/SigLIP or open_clip if available."""
        q = text.strip()
        if not q:
            return None, "empty"
        # 1) Local HF CLIP/SigLIP text encoder
        clip_dir = _find_local_hf_embedder(self.models_dir, ("clip", "siglip"))
        if clip_dir is not None and importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
            try:
                import torch  # type: ignore[import-not-found]
                from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

                tok = AutoTokenizer.from_pretrained(str(clip_dir))
                mdl = AutoModel.from_pretrained(str(clip_dir))
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                mdl.to(dev).eval()
                inputs = tok([q], padding=True, truncation=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    if hasattr(mdl, "get_text_features"):
                        feat = mdl.get_text_features(**inputs)[0]
                    else:
                        out = mdl(**inputs)
                        feat = out.pooler_output[0] if hasattr(out, "pooler_output") else out.last_hidden_state[0, 0]
                    vec = feat.detach().cpu().numpy().astype(np.float32)
                norm = float(np.linalg.norm(vec))
                return (vec / norm if norm > 1e-8 else vec), "clip_hf"
            except Exception:
                pass
        return None, "hybrid_visual_lexical"


_COLOR_RGB_MAP: dict[str, tuple[int, int, int]] = {
    "red": (220, 38, 38),
    "crimson": (190, 24, 52),
    "orange": (234, 88, 12),
    "yellow": (234, 179, 8),
    "gold": (217, 165, 32),
    "green": (34, 165, 74),
    "emerald": (16, 185, 129),
    "cyan": (6, 182, 212),
    "teal": (20, 148, 138),
    "blue": (37, 99, 235),
    "navy": (24, 48, 115),
    "purple": (139, 92, 246),
    "violet": (124, 58, 237),
    "pink": (236, 72, 153),
    "white": (240, 240, 240),
    "bright": (235, 235, 230),
    "sunny": (238, 224, 180),
    "black": (20, 20, 24),
    "dark": (26, 28, 36),
    "night": (18, 24, 46),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "brown": (135, 86, 48),
    "warm": (215, 135, 75),
    "cool": (75, 145, 215),
    "sky": (110, 175, 238),
    "grass": (60, 155, 65),
    "forest": (35, 105, 50),
    "road": (76, 78, 84),
    "snow": (238, 242, 248),
}


def _synthesize_visual_probe_128(query_text: str) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build a synthetic 128-d chromatic/lighting visual cue probe vector from natural-language text."""
    tokens = re.findall(r"[a-z0-9_]+", query_text.lower())
    matched_colors = [_COLOR_RGB_MAP[t] for t in tokens if t in _COLOR_RGB_MAP]
    cues: dict[str, Any] = {
        "tokens": tokens,
        "colors": [t for t in tokens if t in _COLOR_RGB_MAP],
        "want_dark": any(t in {"dark", "night", "dim", "shadow", "lowlight", "black"} for t in tokens),
        "want_bright": any(t in {"bright", "sunny", "daylight", "overexposed", "white", "snow"} for t in tokens),
        "want_blur": any(t in {"blur", "blurry", "unfocused", "motion", "hazy"} for t in tokens),
        "want_sharp": any(t in {"sharp", "crisp", "detailed", "focused", "clear"} for t in tokens),
    }
    if not matched_colors:
        return None, cues
    r = int(round(sum(c[0] for c in matched_colors) / len(matched_colors)))
    g = int(round(sum(c[1] for c in matched_colors) / len(matched_colors)))
    b = int(round(sum(c[2] for c in matched_colors) / len(matched_colors)))
    # Build a soft-textured synthetic swatch so chromatic + edge channels stay well-conditioned
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :, 0] = np.clip(r, 0, 255)
    arr[:, :, 1] = np.clip(g, 0, 255)
    arr[:, :, 2] = np.clip(b, 0, 255)
    if cues["want_sharp"]:
        arr[::4, :, :] = np.clip(arr[::4, :, :].astype(np.int16) - 25, 0, 255).astype(np.uint8)
    probe = compute_spatial_embedding_128(Image.fromarray(arr, mode="RGB"))
    return probe, cues


def _project_pca_2d(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized 2D PCA via covariance eigen-decomposition (O(N * D^2), <100ms for 100k x 128)."""
    n = mat.shape[0]
    if n <= 1:
        return np.zeros((n, 2), dtype=np.float32)
    centered = mat - mat.mean(axis=0, keepdims=True)
    if mat.shape[1] <= 512 and n > mat.shape[1]:
        cov = (centered.T @ centered) / max(1, n - 1)
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        top2 = eigvecs[:, -2:][:, ::-1].astype(np.float32)
        proj = centered @ top2
    else:
        u, s, _vt = np.linalg.svd(centered, full_matrices=False)
        k = min(2, u.shape[1])
        proj = u[:, :k] * s[:k]
        if k == 1:
            proj = np.hstack([proj, np.zeros((n, 1), dtype=np.float32)])
    max_abs = np.max(np.abs(proj), axis=0, keepdims=True)
    max_abs = np.where(max_abs < 1e-8, 1.0, max_abs)
    return (proj / max_abs).astype(np.float32)


def _project_umap_2d(mat: np.ndarray) -> tuple[np.ndarray, str]:
    """2D UMAP projection via umap-learn if installed, else pure-NumPy Spectral Manifold Landmark embedding."""
    n = mat.shape[0]
    if n <= 3:
        return _project_pca_2d(mat), "pca_small_n"
    if importlib.util.find_spec("umap") is not None:
        try:
            import umap  # type: ignore[import-not-found]

            n_neighbors = min(15, max(2, n - 1))
            reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.1, random_state=42, metric="cosine")
            emb = np.asarray(reducer.fit_transform(mat), dtype=np.float32)
            emb -= emb.mean(axis=0, keepdims=True)
            max_abs = np.max(np.abs(emb), axis=0, keepdims=True)
            max_abs = np.where(max_abs < 1e-8, 1.0, max_abs)
            return (emb / max_abs).astype(np.float32), "umap-learn"
        except Exception:
            pass

    # Pure-NumPy Spectral Graph-Laplacian Landmark Manifold (UMAP spectral initialization + kNN Nyström extension)
    rng = np.random.default_rng(42)
    m = min(n, 600)
    if n > m:
        lm_idx = np.sort(rng.choice(n, size=m, replace=False))
        lm = mat[lm_idx]
    else:
        lm_idx = np.arange(n)
        lm = mat

    # Cosine similarity affinity graph with adaptive local sigma (k-NN symmetric fuzzy simplicial weights)
    sim = np.clip(lm @ lm.T, -1.0, 1.0)
    np.fill_diagonal(sim, -2.0)
    k = min(15, max(2, m - 1))
    # Keep top-k neighbors per landmark
    part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows_i = np.repeat(np.arange(m), k)
    cols_j = part.reshape(-1)
    top_sims = sim[rows_i, cols_j].reshape(m, k)
    dist = np.maximum(0.0, 1.0 - top_sims)
    rho = np.min(dist, axis=1, keepdims=True)
    sigma = np.maximum(np.mean(dist - rho, axis=1, keepdims=True), 1e-4)
    weights = np.exp(-np.maximum(0.0, dist - rho) / sigma)

    W = np.zeros((m, m), dtype=np.float64)
    W[rows_i, cols_j] = weights.reshape(-1)
    # Fuzzy set union symmetrization (exact UMAP formula: A + A^T - A * A^T)
    W = W + W.T - W * W.T
    deg = np.sum(W, axis=1)
    inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(deg), 0.0)
    L_norm = np.eye(m, dtype=np.float64) - (inv_sqrt_deg[:, None] * W * inv_sqrt_deg[None, :])
    eigvals, eigvecs = np.linalg.eigh(L_norm)
    # Skip trivial 0-th eigenvector; take 1st & 2nd non-trivial manifold coordinates
    c_start = 1 if m >= 3 else 0
    lm_coords = eigvecs[:, c_start : c_start + 2].astype(np.float32)
    if lm_coords.shape[1] < 2:
        lm_coords = _project_pca_2d(lm)

    if n > m:
        # Nyström k-NN barycentric projection of all remaining points onto landmark manifold
        out_coords = np.zeros((n, 2), dtype=np.float32)
        k_proj = min(8, m)
        blk = 4096
        for start in range(0, n, blk):
            end = min(n, start + blk)
            s_blk = mat[start:end] @ lm.T
            idx_k = np.argpartition(-s_blk, k_proj - 1, axis=1)[:, :k_proj]
            s_k = np.take_along_axis(s_blk, idx_k, axis=1)
            w_k = np.exp(np.maximum(-10.0, (s_k - np.max(s_k, axis=1, keepdims=True)) * 8.0))
            w_k /= np.maximum(w_k.sum(axis=1, keepdims=True), 1e-8)
            out_coords[start:end] = np.einsum("ij,ijk->ik", w_k, lm_coords[idx_k])
    else:
        out_coords = lm_coords

    out_coords -= out_coords.mean(axis=0, keepdims=True)
    max_abs = np.max(np.abs(out_coords), axis=0, keepdims=True)
    max_abs = np.where(max_abs < 1e-8, 1.0, max_abs)
    return (out_coords / max_abs).astype(np.float32), "numpy_spectral_manifold"


def _project_tsne_2d(mat: np.ndarray) -> tuple[np.ndarray, str]:
    """2D t-SNE projection via scikit-learn if installed, else pure-NumPy Landmark Student-t SNE."""
    n = mat.shape[0]
    if n <= 3:
        return _project_pca_2d(mat), "pca_small_n"
    if importlib.util.find_spec("sklearn") is not None and n <= 5000:
        try:
            from sklearn.manifold import TSNE  # type: ignore[import-not-found]

            perp = min(30.0, max(2.0, float(n - 1) / 3.0))
            tsne = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42, max_iter=300)
            emb = np.asarray(tsne.fit_transform(mat), dtype=np.float32)
            emb -= emb.mean(axis=0, keepdims=True)
            max_abs = np.max(np.abs(emb), axis=0, keepdims=True)
            max_abs = np.where(max_abs < 1e-8, 1.0, max_abs)
            return (emb / max_abs).astype(np.float32), "sklearn_tsne"
        except Exception:
            pass

    # Pure-NumPy Landmark Student-t SNE (PCA-initialized, 90 momentum steps on up to 400 landmarks + kNN extension)
    rng = np.random.default_rng(42)
    m = min(n, 400)
    if n > m:
        lm_idx = np.sort(rng.choice(n, size=m, replace=False))
        lm = mat[lm_idx]
    else:
        lm = mat

    # Squared Euclidean distance on unit-normalized vectors: 2 - 2 cos(u,v)
    d2 = np.maximum(0.0, 2.0 - 2.0 * (lm @ lm.T)).astype(np.float64)
    np.fill_diagonal(d2, np.inf)
    # Local Gaussian affinities with adaptive bandwidth targeting perplexity ~ min(20, m/3)
    target_k = min(20, max(2, m // 3))
    kth_dist = np.partition(d2, target_k - 1, axis=1)[:, target_k - 1 : target_k]
    sigma2 = np.maximum(kth_dist / 2.0, 1e-4)
    P_cond = np.exp(-d2 / (2.0 * sigma2))
    np.fill_diagonal(P_cond, 0.0)
    P_cond /= np.maximum(P_cond.sum(axis=1, keepdims=True), 1e-12)
    P = (P_cond + P_cond.T) / (2.0 * m)
    P = np.maximum(P, 1e-12)

    Y = _project_pca_2d(lm).astype(np.float64) * 0.5
    velocity = np.zeros_like(Y)
    lr = 45.0
    for step in range(90):
        exag = 4.0 if step < 25 else 1.0
        sum_y = np.sum(Y * Y, axis=1)
        num = 1.0 / (1.0 + np.maximum(0.0, sum_y[:, None] + sum_y[None, :] - 2.0 * (Y @ Y.T)))
        np.fill_diagonal(num, 0.0)
        Q = np.maximum(num / np.maximum(num.sum(), 1e-12), 1e-12)
        PQ = (exag * P - Q) * num
        grad = 4.0 * (np.diag(PQ.sum(axis=1)) - PQ) @ Y
        momentum = 0.5 if step < 25 else 0.8
        velocity = momentum * velocity - lr * grad
        Y += velocity
        Y -= Y.mean(axis=0, keepdims=True)

    lm_coords = Y.astype(np.float32)
    if n > m:
        out_coords = np.zeros((n, 2), dtype=np.float32)
        k_proj = min(8, m)
        blk = 4096
        for start in range(0, n, blk):
            end = min(n, start + blk)
            s_blk = mat[start:end] @ lm.T
            idx_k = np.argpartition(-s_blk, k_proj - 1, axis=1)[:, :k_proj]
            s_k = np.take_along_axis(s_blk, idx_k, axis=1)
            w_k = np.exp(np.maximum(-10.0, (s_k - np.max(s_k, axis=1, keepdims=True)) * 8.0))
            w_k /= np.maximum(w_k.sum(axis=1, keepdims=True), 1e-8)
            out_coords[start:end] = np.einsum("ij,ijk->ik", w_k, lm_coords[idx_k])
    else:
        out_coords = lm_coords

    out_coords -= out_coords.mean(axis=0, keepdims=True)
    max_abs = np.max(np.abs(out_coords), axis=0, keepdims=True)
    max_abs = np.where(max_abs < 1e-8, 1.0, max_abs)
    return (out_coords / max_abs).astype(np.float32), "numpy_student_t_sne"


class SimilarityEngine:
    """FiftyOne-grade embedding index, similarity search, near-duplicate clustering & leakage audit."""

    def __init__(self, settings: Settings, catalog: MediaCatalog, versioning: VersioningStore | None = None) -> None:
        self.settings = settings
        self.catalog = catalog
        self.versioning = versioning or VersioningStore(settings, catalog)
        self.engine = catalog.engine
        self.vector_indexes = PersistentVectorIndexManager()
        configure_sqlite_pragmas(self.engine)
        V3Base.metadata.create_all(self.engine)

    def _project_artifacts_dir(self, project_id: str) -> Path:
        if project_id == DEFAULT_PROJECT_ID:
            d = self.settings.state_dir.resolve()
        else:
            proj = self.catalog.get_project(project_id)
            if proj and proj.get("artifacts_root_path"):
                d = Path(str(proj["artifacts_root_path"])).resolve()
            else:
                d = (self.settings.state_dir.resolve() / "projects" / project_id).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _compute_vector_signature(self, project_id: str, embedder_id: str) -> tuple[str, int]:
        with Session(self.engine) as session:
            row = session.execute(
                select(
                    func.count(AssetEmbeddingRow.id),
                    func.coalesce(func.max(AssetEmbeddingRow.id), 0),
                    func.max(AssetEmbeddingRow.updated_at),
                ).where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.embedder_id == embedder_id,
                )
            ).one()
        cnt = int(row[0] or 0)
        max_id = int(row[1] or 0)
        max_ts = row[2].isoformat() if row[2] is not None else "none"
        return PersistentVectorIndexManager.compute_signature(cnt, max_id, max_ts), cnt

    def ensure_persistent_index(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        embedder_id: str = "visionops-spatial-v1",
        force_rebuild: bool = False,
    ) -> tuple[Any, bool]:
        """Return (LoadedVectorIndex, warm_hit) backed by persistent FAISS or mmap-IVF on disk."""
        artifacts_dir = self._project_artifacts_dir(project_id)
        sig, _cnt = self._compute_vector_signature(project_id, embedder_id)
        if not force_rebuild:
            warm = self.vector_indexes.try_load_warm(
                project_id=project_id,
                embedder_id=embedder_id,
                artifacts_dir=artifacts_dir,
                expected_signature=sig,
            )
            if warm is not None:
                return warm, True

        with Session(self.engine) as session:
            rows = session.execute(
                select(
                    AssetEmbeddingRow.id,
                    AssetEmbeddingRow.root_alias,
                    AssetEmbeddingRow.relative_path,
                    AssetEmbeddingRow.vector_blob,
                    AssetEmbeddingRow.dim,
                )
                .where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.embedder_id == embedder_id,
                )
                .order_by(AssetEmbeddingRow.id.asc())
            ).all()

        if not rows:
            loaded = self.vector_indexes.build_and_persist(
                project_id=project_id,
                embedder_id=embedder_id,
                artifacts_dir=artifacts_dir,
                signature=sig,
                ids=[],
                root_aliases=[],
                relative_paths=[],
                vectors=np.zeros((0, 0), dtype=np.float32),
            )
            return loaded, False

        dim = int(rows[0][4])
        valid = [r for r in rows if int(r[4]) == dim]
        ids = [int(r[0]) for r in valid]
        aliases = [str(r[1]) for r in valid]
        rels = [str(r[2]) for r in valid]
        mat = np.frombuffer(b"".join(r[3] for r in valid), dtype=np.float32).reshape(len(valid), dim).copy()
        loaded = self.vector_indexes.build_and_persist(
            project_id=project_id,
            embedder_id=embedder_id,
            artifacts_dir=artifacts_dir,
            signature=sig,
            ids=ids,
            root_aliases=aliases,
            relative_paths=rels,
            vectors=mat,
        )
        return loaded, False

    def get_vector_index_status(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        embedder_id: str = "visionops-spatial-v1",
    ) -> dict[str, Any]:
        loaded, warm_hit = self.ensure_persistent_index(project_id=project_id, embedder_id=embedder_id)
        return {
            "project_id": project_id,
            "embedder_id": embedder_id,
            "backend": loaded.backend,
            "vector_count": loaded.count,
            "dim": loaded.dim,
            "disk_bytes": loaded.disk_bytes,
            "disk_dir": loaded.disk_dir,
            "warm_hit": warm_hit,
            "signature": loaded.signature,
            "faiss_available": importlib.util.find_spec("faiss") is not None,
        }

    @property
    def _is_sqlite(self) -> bool:
        return str(self.engine.url).startswith("sqlite")

    def _upsert_embeddings_batch(self, session: Session, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._is_sqlite:
            stmt = sqlite_insert(AssetEmbeddingRow).values(rows)
            stmt = stmt.on_conflict_do_update(
                index_elements=["project_id", "root_alias", "relative_path", "embedder_id"],
                set_={
                    "dim": stmt.excluded.dim,
                    "vector_blob": stmt.excluded.vector_blob,
                    "sha256_hash": stmt.excluded.sha256_hash,
                    "dhash_64": stmt.excluded.dhash_64,
                    "size_bytes": stmt.excluded.size_bytes,
                    "mtime_ns": stmt.excluded.mtime_ns,
                    "updated_at": stmt.excluded.updated_at,
                },
            )
            session.execute(stmt)
        else:
            for r in rows:
                ex = session.scalar(
                    select(AssetEmbeddingRow).where(
                        AssetEmbeddingRow.project_id == r["project_id"],
                        AssetEmbeddingRow.root_alias == r["root_alias"],
                        AssetEmbeddingRow.relative_path == r["relative_path"],
                        AssetEmbeddingRow.embedder_id == r["embedder_id"],
                    )
                )
                if ex is None:
                    session.add(AssetEmbeddingRow(**r))
                else:
                    for k in ("dim", "vector_blob", "sha256_hash", "dhash_64", "size_bytes", "mtime_ns", "updated_at"):
                        setattr(ex, k, r[k])

    def index_catalog_embeddings(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        parent_dir: str = "",
        q: str = "",
        embedder_id: str = "visionops-spatial-v1",
        chunk_size: int = 250,
        force_recompute: bool = False,
        on_progress: Callable[[int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Stream-compute & persist L2-normalized embeddings across a catalog slice in O(chunk_size) RAM."""
        embedder = VisionEmbedder(embedder_id, self.settings.models_dir)
        roots = self.catalog.get_root_manager(project_id)
        flt = AssetQueryFilter(
            project_id=project_id,
            root_alias=root_alias,
            media_type="image",
            parent_dir=parent_dir,
            q=q,
        )
        total_matched = self.catalog.count_matching(flt)
        t0 = time.perf_counter()
        computed = 0
        skipped_cached = 0
        failed = 0
        now = _utcnow()

        for chunk in self.catalog.iter_asset_chunks(flt, chunk_size=chunk_size):
            if is_cancelled and is_cancelled():
                break
            rel_paths = [str(it["relative_path"]) for it in chunk]
            existing_map: dict[str, tuple[int, int]] = {}
            if not force_recompute:
                with Session(self.engine) as session:
                    ex_rows = session.execute(
                        select(
                            AssetEmbeddingRow.relative_path,
                            AssetEmbeddingRow.mtime_ns,
                            AssetEmbeddingRow.size_bytes,
                        ).where(
                            AssetEmbeddingRow.project_id == project_id,
                            AssetEmbeddingRow.root_alias == root_alias,
                            AssetEmbeddingRow.embedder_id == embedder.embedder_id,
                            AssetEmbeddingRow.relative_path.in_(rel_paths),
                        )
                    ).all()
                    existing_map = {str(r[0]): (int(r[1]), int(r[2])) for r in ex_rows}

            batch_rows: list[dict[str, Any]] = []
            for item in chunk:
                rel = str(item["relative_path"])
                mtime_ns = int(item["mtime_ns"])
                size_bytes = int(item["size_bytes"])
                if not force_recompute and existing_map.get(rel) == (mtime_ns, size_bytes):
                    skipped_cached += 1
                    continue
                try:
                    img_path = roots.resolve(root_alias, rel, require_writable=False)
                    if not img_path.exists() or not img_path.is_file():
                        failed += 1
                        continue
                    sha = compute_file_sha256(img_path)
                    with Image.open(img_path) as im:
                        dhash = compute_dhash64(im)
                        vec = embedder.embed_pil(im)
                    batch_rows.append(
                        {
                            "project_id": project_id,
                            "root_alias": root_alias,
                            "relative_path": rel,
                            "embedder_id": embedder.embedder_id,
                            "dim": int(vec.shape[0]),
                            "vector_blob": vec.astype(np.float32).tobytes(),
                            "sha256_hash": sha,
                            "dhash_64": dhash,
                            "size_bytes": size_bytes,
                            "mtime_ns": mtime_ns,
                            "updated_at": now,
                        }
                    )
                    computed += 1
                except Exception:
                    failed += 1
                    continue

            if batch_rows:
                with Session(self.engine) as session:
                    self._upsert_embeddings_batch(session, batch_rows)
                    session.commit()

            if on_progress:
                on_progress(computed + skipped_cached, total_matched)

        # Persist/refresh disk-backed vector index (FAISS or mmap IVF-BLAS) for <15 ms warm-start queries
        self.vector_indexes.invalidate(project_id, embedder.embedder_id)
        loaded_idx, _ = self.ensure_persistent_index(
            project_id=project_id,
            embedder_id=embedder.embedder_id,
            force_rebuild=True,
        )

        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "project_id": project_id,
            "root_alias": root_alias,
            "embedder_id": embedder.embedder_id,
            "dim": embedder.dim,
            "total_matched": total_matched,
            "computed": computed,
            "skipped_cached": skipped_cached,
            "failed": failed,
            "vector_index_backend": loaded_idx.backend,
            "vector_index_disk_bytes": loaded_idx.disk_bytes,
            "elapsed_seconds": elapsed,
            "rate_images_per_sec": round((computed + skipped_cached) / elapsed, 1) if elapsed > 0 else 0.0,
        }

    def _ensure_single_embedding(
        self,
        project_id: str,
        root_alias: str,
        relative_path: str,
        embedder: VisionEmbedder,
    ) -> np.ndarray:
        rel = relative_path.replace("\\", "/")
        with Session(self.engine) as session:
            row = session.scalar(
                select(AssetEmbeddingRow).where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.root_alias == root_alias,
                    AssetEmbeddingRow.relative_path == rel,
                    AssetEmbeddingRow.embedder_id == embedder.embedder_id,
                )
            )
            if row is not None:
                return np.frombuffer(row.vector_blob, dtype=np.float32).copy()

        roots = self.catalog.get_root_manager(project_id)
        img_path = roots.resolve(root_alias, rel, require_writable=False)
        if not img_path.exists() or not img_path.is_file():
            raise FileNotFoundError(f"Query image not found: {relative_path}")
        with Image.open(img_path) as im:
            return embedder.embed_pil(im)

    def search_similar(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        query_root_alias: str = "output",
        query_relative_path: str,
        embedder_id: str = "visionops-spatial-v1",
        top_k: int = 12,
        min_score: float = 0.0,
        block_size: int = 10_000,
    ) -> dict[str, Any]:
        """Warm-start persistent disk-backed FAISS / mmap-IVF cosine similarity search (< 15 ms)."""
        t0 = time.perf_counter()
        embedder = VisionEmbedder(embedder_id, self.settings.models_dir)
        q_vec = self._ensure_single_embedding(project_id, query_root_alias, query_relative_path, embedder)
        q_rel_norm = query_relative_path.replace("\\", "/")

        loaded, warm_hit = self.ensure_persistent_index(
            project_id=project_id,
            embedder_id=embedder.embedder_id,
        )
        results = PersistentVectorIndexManager.search(
            loaded,
            q_vec,
            top_k=top_k,
            min_score=min_score,
            exclude_path=(query_root_alias, q_rel_norm),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "project_id": project_id,
            "embedder_id": embedder.embedder_id,
            "index_backend": loaded.backend,
            "warm_hit": warm_hit,
            "query": {"root_alias": query_root_alias, "relative_path": q_rel_norm},
            "vectors_searched": loaded.count,
            "search_ms": elapsed_ms,
            "results": results,
        }

    def search_by_text(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        query_text: str,
        embedder_id: str = "visionops-spatial-v1",
        top_k: int = 24,
        min_score: float = 0.0,
    ) -> dict[str, Any]:
        """Zero-shot CLIP/SigLIP text-to-image search with transparent hybrid visual+lexical fallback."""
        t0 = time.perf_counter()
        q_clean = query_text.strip()
        if not q_clean:
            raise ValueError("query_text cannot be empty")

        embedder = VisionEmbedder(embedder_id, self.settings.models_dir)
        text_vec, text_backend = embedder.embed_text(q_clean)

        # Tier 1: True Neural CLIP / SigLIP text-to-image search when text & image share embedding dim
        if text_vec is not None and text_backend == "clip_hf":
            # Prefer clip-local persistent index if vectors exist
            target_emb = "clip-local"
            loaded, warm_hit = self.ensure_persistent_index(project_id=project_id, embedder_id=target_emb)
            if loaded.count > 0 and loaded.dim == int(text_vec.shape[0]):
                hits = PersistentVectorIndexManager.search(loaded, text_vec, top_k=top_k, min_score=min_score)
                return {
                    "project_id": project_id,
                    "query_text": q_clean,
                    "backend_used": "clip_hf",
                    "index_backend": loaded.backend,
                    "warm_hit": warm_hit,
                    "vectors_searched": loaded.count,
                    "search_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "results": [
                        {**h, "score": h["cosine_similarity"], "match_reason": "CLIP/SigLIP semantic cosine"}
                        for h in hits
                    ],
                }

        # Tier 2: Offline Zero-Dependency Hybrid Visual-Cue + Metadata Semantic Search
        loaded, warm_hit = self.ensure_persistent_index(project_id=project_id, embedder_id=embedder.embedder_id)
        if loaded.count == 0:
            # Auto-index quickly if catalog has images so text search works out of the box!
            self.index_catalog_embeddings(project_id=project_id, root_alias="output", embedder_id=embedder.embedder_id)
            loaded, warm_hit = self.ensure_persistent_index(project_id=project_id, embedder_id=embedder.embedder_id)

        probe_vec, cues = _synthesize_visual_probe_128(q_clean)
        tokens = [t for t in cues["tokens"] if len(t) >= 2]

        # Pull quality, class & lasso tag metadata in one SQL query for hybrid semantic scoring
        tags_path = self._project_artifacts_dir(project_id) / "sample_tags.json"
        tags_by_path: dict[str, list[str]] = {}
        if tags_path.exists():
            try:
                tags_by_path = json.loads(tags_path.read_text(encoding="utf-8"))
            except Exception:
                tags_by_path = {}

        qual_by_path: dict[str, dict[str, Any]] = {}
        with Session(self.engine) as session:
            qrows = session.execute(
                select(
                    SampleQualityRow.relative_path,
                    SampleQualityRow.classes_json,
                    SampleQualityRow.split,
                    SampleQualityRow.blur_score,
                    SampleQualityRow.brightness,
                ).where(SampleQualityRow.project_id == project_id)
            ).all()
            for rel, cls_j, sp, blur, bright in qrows:
                try:
                    cls_list = [str(c).lower() for c in json.loads(cls_j or "[]")]
                except Exception:
                    cls_list = []
                rel_s = str(rel)
                tag_list = [str(tg).lower() for tg in tags_by_path.get(rel_s, [])]
                qual_by_path[rel_s] = {
                    "classes": cls_list,
                    "tags": tag_list,
                    "split": str(sp or "").lower(),
                    "blur": float(blur) if blur is not None else None,
                    "brightness": float(bright) if bright is not None else None,
                }

        visual_scores: dict[int, float] = {}
        if probe_vec is not None and loaded.count > 0 and loaded.dim == 128 and loaded.vectors_mmap is not None:
            raw_v = np.asarray(loaded.vectors_mmap, dtype=np.float32) @ probe_vec
            for i in range(loaded.count):
                visual_scores[i] = float(raw_v[i])

        scored: list[tuple[float, int, str]] = []
        for idx in range(loaded.count):
            rel = loaded.relative_paths[idx]
            rel_low = rel.lower()
            qmeta = qual_by_path.get(rel, {})
            cls_list = qmeta.get("classes", [])
            tag_list = qmeta.get("tags", [])
            split_v = qmeta.get("split", "")
            reasons: list[str] = []

            lex_hits = 0
            non_color_tokens = [t for t in tokens if t not in _COLOR_RGB_MAP and t not in {"dark", "night", "bright", "sunny", "blur", "blurry", "sharp", "image", "images", "photo", "with", "and", "the", "of", "in"}]
            for tok in non_color_tokens:
                if any(tok in c or c in tok for c in cls_list):
                    lex_hits += 2
                    reasons.append(f"class:{tok}")
                elif any(tok in tg for tg in tag_list):
                    lex_hits += 2
                    reasons.append(f"tag:{tok}")
                elif tok == split_v:
                    lex_hits += 1
                    reasons.append(f"split:{tok}")
                elif tok in rel_low:
                    lex_hits += 1
                    reasons.append(f"path:{tok}")
            lex_score = min(1.0, lex_hits / max(1, len(non_color_tokens) * 1.5)) if non_color_tokens else 0.0

            vis_score = max(0.0, visual_scores.get(idx, 0.0))
            if vis_score > 0.5 and cues["colors"]:
                reasons.append(f"color:{','.join(cues['colors'][:2])}")

            attr_bonus = 0.0
            bright = qmeta.get("brightness")
            blur = qmeta.get("blur")
            if cues["want_dark"] and bright is not None:
                attr_bonus += max(0.0, (110.0 - bright) / 110.0) * 0.45
                if bright < 90:
                    reasons.append(f"dark(luma={bright:.0f})")
            if cues["want_bright"] and bright is not None:
                attr_bonus += max(0.0, (bright - 130.0) / 125.0) * 0.45
                if bright > 150:
                    reasons.append(f"bright(luma={bright:.0f})")
            if cues["want_blur"] and blur is not None:
                attr_bonus += max(0.0, (60.0 - blur) / 60.0) * 0.45
                if blur < 40:
                    reasons.append(f"blur({blur:.1f})")
            if cues["want_sharp"] and blur is not None:
                attr_bonus += min(0.45, blur / 220.0)
                if blur > 80:
                    reasons.append(f"sharp({blur:.0f})")

            # Blend weights dynamically based on which cues exist in query
            if probe_vec is not None and non_color_tokens:
                total = 0.45 * vis_score + 0.45 * lex_score + attr_bonus
            elif probe_vec is not None:
                total = 0.75 * vis_score + attr_bonus
            elif non_color_tokens:
                total = 0.80 * lex_score + attr_bonus
            else:
                total = attr_bonus + 0.2 * vis_score

            total = min(1.0, round(float(total), 5))
            if total >= max(min_score, 0.01):
                scored.append((total, idx, " · ".join(dict.fromkeys(reasons)) or "visual cue match"))

        scored.sort(key=lambda x: x[0], reverse=True)
        out_hits = [
            {
                "id": loaded.ids[idx],
                "root_alias": loaded.root_aliases[idx],
                "relative_path": loaded.relative_paths[idx],
                "cosine_similarity": sc,
                "score": sc,
                "match_reason": reason,
            }
            for sc, idx, reason in scored[:top_k]
        ]
        return {
            "project_id": project_id,
            "query_text": q_clean,
            "backend_used": "hybrid_visual_lexical",
            "hint": "Drop a local CLIP or SigLIP HuggingFace directory into ./models/ for full neural zero-shot text embeddings.",
            "index_backend": loaded.backend,
            "warm_hit": warm_hit,
            "vectors_searched": loaded.count,
            "search_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": out_hits,
        }

    def search_by_patch(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        root_alias: str = "output",
        relative_path: str,
        box_xyxy: list[float],
        embedder_id: str = "visionops-spatial-v1",
        top_k: int = 12,
        min_score: float = 0.0,
        search_scope: Literal["patches_and_images", "patches_only", "images_only"] = "patches_and_images",
    ) -> dict[str, Any]:
        """Crop a bounding box object patch and find visually similar object crops & images across the project."""
        t0 = time.perf_counter()
        if len(box_xyxy) != 4:
            raise ValueError("box_xyxy must contain 4 numbers: [x1, y1, x2, y2]")
        embedder = VisionEmbedder(embedder_id, self.settings.models_dir)
        roots = self.catalog.get_root_manager(project_id)
        rel_norm = relative_path.replace("\\", "/")
        img_path = roots.resolve(root_alias, rel_norm, require_writable=False)
        if not img_path.exists() or not img_path.is_file():
            raise FileNotFoundError(f"Source image not found: {relative_path}")

        with Image.open(img_path) as im:
            w, h = im.size
            x1 = max(0, min(w - 1, int(round(box_xyxy[0]))))
            y1 = max(0, min(h - 1, int(round(box_xyxy[1]))))
            x2 = max(x1 + 2, min(w, int(round(box_xyxy[2]))))
            y2 = max(y1 + 2, min(h, int(round(box_xyxy[3]))))
            crop = im.crop((x1, y1, x2, y2))
            q_vec = embedder.embed_pil(crop)

        results: list[dict[str, Any]] = []
        patches_searched = 0
        images_searched = 0

        # 1) Search stored object crop boxes across v3_sample_predictions (GT & Preds)
        if search_scope in {"patches_and_images", "patches_only"}:
            patch_meta: list[dict[str, Any]] = []
            patch_vecs: list[np.ndarray] = []
            with Session(self.engine) as session:
                prows = session.execute(
                    select(
                        SamplePredictionRow.root_alias,
                        SamplePredictionRow.relative_path,
                        SamplePredictionRow.gt_json,
                        SamplePredictionRow.predictions_json,
                    )
                    .where(SamplePredictionRow.project_id == project_id)
                    .limit(1500)
                ).all()

            seen_boxes: set[tuple[str, int, int, int, int]] = set()
            for r_alias, r_path, gt_j, pred_j in prows:
                try:
                    src = roots.resolve(str(r_alias), str(r_path), require_writable=False)
                except Exception:
                    continue
                if not src.exists() or not src.is_file():
                    continue
                boxes: list[tuple[str, dict[str, Any]]] = []
                for src_kind, raw_j in (("gt", gt_j), ("pred", pred_j)):
                    try:
                        parsed = json.loads(raw_j or "[]")
                    except Exception:
                        parsed = []
                    for b in parsed:
                        if isinstance(b, dict) and isinstance(b.get("box_xyxy"), list) and len(b["box_xyxy"]) == 4:
                            boxes.append((src_kind, b))
                if not boxes:
                    continue
                try:
                    with Image.open(src) as cand_im:
                        cw, ch = cand_im.size
                        for src_kind, b in boxes:
                            bx = b["box_xyxy"]
                            cx1 = max(0, min(cw - 1, int(round(float(bx[0])))))
                            cy1 = max(0, min(ch - 1, int(round(float(bx[1])))))
                            cx2 = max(cx1 + 2, min(cw, int(round(float(bx[2])))))
                            cy2 = max(cy1 + 2, min(ch, int(round(float(bx[3])))))
                            dedup_k = (str(r_path), cx1, cy1, cx2, cy2)
                            if dedup_k in seen_boxes:
                                continue
                            seen_boxes.add(dedup_k)
                            # Skip exact query box itself
                            if str(r_path) == rel_norm and abs(cx1 - x1) <= 2 and abs(cy1 - y1) <= 2 and abs(cx2 - x2) <= 2 and abs(cy2 - y2) <= 2:
                                continue
                            pv = embedder.embed_pil(cand_im.crop((cx1, cy1, cx2, cy2)))
                            patch_vecs.append(pv)
                            patch_meta.append(
                                {
                                    "match_type": "object_patch",
                                    "source_kind": src_kind,
                                    "root_alias": str(r_alias),
                                    "relative_path": str(r_path),
                                    "label": str(b.get("label") or "object"),
                                    "box_xyxy": [cx1, cy1, cx2, cy2],
                                }
                            )
                except Exception:
                    continue

            if patch_vecs:
                pmat = np.vstack(patch_vecs).astype(np.float32)
                pscores = pmat @ q_vec
                patches_searched = len(patch_vecs)
                order = np.argsort(-pscores)
                for oi in order[:top_k].tolist():
                    sc = float(pscores[oi])
                    if sc >= min_score:
                        results.append({**patch_meta[oi], "cosine_similarity": round(sc, 5)})

        # 2) Search full-image persistent vector index
        if search_scope in {"patches_and_images", "images_only"}:
            loaded, _ = self.ensure_persistent_index(project_id=project_id, embedder_id=embedder.embedder_id)
            images_searched = loaded.count
            img_hits = PersistentVectorIndexManager.search(
                loaded,
                q_vec,
                top_k=top_k,
                min_score=min_score,
            )
            for h in img_hits:
                results.append(
                    {
                        "match_type": "image",
                        "id": h["id"],
                        "root_alias": h["root_alias"],
                        "relative_path": h["relative_path"],
                        "label": "full_image",
                        "box_xyxy": None,
                        "cosine_similarity": h["cosine_similarity"],
                    }
                )

        results.sort(key=lambda r: float(r["cosine_similarity"]), reverse=True)
        return {
            "project_id": project_id,
            "embedder_id": embedder.embedder_id,
            "query": {"root_alias": root_alias, "relative_path": rel_norm, "box_xyxy": [x1, y1, x2, y2]},
            "search_scope": search_scope,
            "patches_searched": patches_searched,
            "images_searched": images_searched,
            "search_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": results[:top_k],
        }

    def find_duplicate_clusters(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        embedder_id: str = "visionops-spatial-v1",
        near_threshold: float = 0.96,
        max_near_scan: int = 5000,
    ) -> dict[str, Any]:
        """Find exact SHA-256 duplicate clusters (SQL-native) + cosine near-duplicate clusters (Union-Find)."""
        t0 = time.perf_counter()

        # 1) Exact duplicates via indexed SQL GROUP BY (scales to millions of rows!)
        exact_clusters: list[dict[str, Any]] = []
        with Session(self.engine) as session:
            dup_hashes = session.execute(
                select(AssetEmbeddingRow.sha256_hash, func.count(AssetEmbeddingRow.id))
                .where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.embedder_id == embedder_id,
                )
                .group_by(AssetEmbeddingRow.sha256_hash)
                .having(func.count(AssetEmbeddingRow.id) > 1)
                .order_by(func.count(AssetEmbeddingRow.id).desc())
                .limit(200)
            ).all()
            for sha, cnt in dup_hashes:
                members = session.execute(
                    select(AssetEmbeddingRow.root_alias, AssetEmbeddingRow.relative_path, AssetEmbeddingRow.size_bytes)
                    .where(
                        AssetEmbeddingRow.project_id == project_id,
                        AssetEmbeddingRow.embedder_id == embedder_id,
                        AssetEmbeddingRow.sha256_hash == sha,
                    )
                    .limit(50)
                ).all()
                exact_clusters.append(
                    {
                        "sha256": str(sha),
                        "count": int(cnt),
                        "members": [
                            {"root_alias": str(m[0]), "relative_path": str(m[1]), "size_bytes": int(m[2])}
                            for m in members
                        ],
                    }
                )

            # 2) Near-duplicate clusters over normalized vectors via blockwise BLAS + Union-Find
            vec_rows = session.execute(
                select(
                    AssetEmbeddingRow.id,
                    AssetEmbeddingRow.root_alias,
                    AssetEmbeddingRow.relative_path,
                    AssetEmbeddingRow.sha256_hash,
                    AssetEmbeddingRow.vector_blob,
                    AssetEmbeddingRow.dim,
                )
                .where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.embedder_id == embedder_id,
                )
                .order_by(AssetEmbeddingRow.id.asc())
                .limit(max_near_scan)
            ).all()

        near_clusters: list[dict[str, Any]] = []
        if len(vec_rows) >= 2:
            dim = int(vec_rows[0][5])
            mat = np.frombuffer(b"".join(r[4] for r in vec_rows), dtype=np.float32).reshape(len(vec_rows), dim)
            n = len(vec_rows)
            parent = list(range(n))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[rb] = ra

            # Blockwise cosine matrix multiplication (bounded RAM!)
            blk = 512
            pair_scores: dict[tuple[int, int], float] = {}
            for i0 in range(0, n, blk):
                i1 = min(n, i0 + blk)
                sims = mat[i0:i1] @ mat[i0:].T  # (blk, n - i0)
                rows_idx, cols_idx = np.where(sims >= near_threshold)
                for r_off, c_off in zip(rows_idx.tolist(), cols_idx.tolist()):
                    gi = i0 + r_off
                    gj = i0 + c_off
                    if gj <= gi:
                        continue
                    _union(gi, gj)
                    pair_scores[(gi, gj)] = float(sims[r_off, c_off])

            groups: dict[int, list[int]] = {}
            for idx in range(n):
                groups.setdefault(_find(idx), []).append(idx)

            cid = 1
            for indices in sorted(groups.values(), key=len, reverse=True):
                if len(indices) < 2:
                    continue
                shas = {str(vec_rows[k][3]) for k in indices}
                # Compute min/max similarity inside cluster
                sc_vals = [
                    pair_scores[(min(a, b), max(a, b))]
                    for idx_a, a in enumerate(indices)
                    for b in indices[idx_a + 1 :]
                    if (min(a, b), max(a, b)) in pair_scores
                ]
                near_clusters.append(
                    {
                        "cluster_id": f"nd-{cid:04d}",
                        "size": len(indices),
                        "is_exact_only": len(shas) == 1,
                        "mean_similarity": round(sum(sc_vals) / len(sc_vals), 4) if sc_vals else near_threshold,
                        "members": [
                            {
                                "root_alias": str(vec_rows[k][1]),
                                "relative_path": str(vec_rows[k][2]),
                                "sha256": str(vec_rows[k][3]),
                            }
                            for k in indices[:30]
                        ],
                    }
                )
                cid += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "project_id": project_id,
            "embedder_id": embedder_id,
            "near_threshold": near_threshold,
            "vectors_analyzed": len(vec_rows),
            "exact_duplicate_clusters": exact_clusters,
            "exact_duplicate_groups_count": len(exact_clusters),
            "near_duplicate_clusters": near_clusters[:200],
            "near_duplicate_groups_count": len(near_clusters),
            "elapsed_ms": elapsed_ms,
        }

    def compute_cross_split_leakage(
        self,
        *,
        snapshot_id: str,
        embedder_id: str = "visionops-spatial-v1",
        near_threshold: float = 0.96,
        top_pairs_limit: int = 50,
    ) -> dict[str, Any]:
        """Audit exact + near-duplicate data leakage across train / val / test of a V3 Dataset Snapshot."""
        t0 = time.perf_counter()
        with Session(self.engine) as session:
            snap = session.get(DatasetSnapshotRow, snapshot_id)
            if not snap:
                raise ValueError(f"Dataset snapshot {snapshot_id!r} not found")
            ds = self.versioning.get_dataset(snap.dataset_id)
            assert ds is not None
            project_id = ds["project_id"]

            split_paths: dict[str, list[tuple[str, str]]] = {}
            for sname, sid in (
                ("train", snap.train_split_version_id),
                ("val", snap.val_split_version_id),
                ("test", snap.test_split_version_id),
            ):
                if not sid:
                    split_paths[sname] = []
                    continue
                rows = session.execute(
                    select(SplitItemRow.root_alias, SplitItemRow.relative_path).where(
                        SplitItemRow.split_version_id == sid
                    )
                ).all()
                split_paths[sname] = [(str(r[0]), str(r[1])) for r in rows]

        # Ensure all items in the snapshot have embeddings cached
        embedder = VisionEmbedder(embedder_id, self.settings.models_dir)
        roots = self.catalog.get_root_manager(project_id)

        def _load_split_vectors(items: list[tuple[str, str]]) -> tuple[list[dict[str, str]], np.ndarray]:
            if not items:
                return [], np.zeros((0, embedder.dim), dtype=np.float32)
            rels = [p for _, p in items]
            emb_map: dict[tuple[str, str], tuple[str, np.ndarray]] = {}
            with Session(self.engine) as session:
                for i in range(0, len(rels), 500):
                    sub = session.execute(
                        select(
                            AssetEmbeddingRow.root_alias,
                            AssetEmbeddingRow.relative_path,
                            AssetEmbeddingRow.sha256_hash,
                            AssetEmbeddingRow.vector_blob,
                        ).where(
                            AssetEmbeddingRow.project_id == project_id,
                            AssetEmbeddingRow.embedder_id == embedder.embedder_id,
                            AssetEmbeddingRow.relative_path.in_(rels[i : i + 500]),
                        )
                    ).all()
                    for r in sub:
                        emb_map[(str(r[0]), str(r[1]))] = (
                            str(r[2]),
                            np.frombuffer(r[3], dtype=np.float32).copy(),
                        )

            meta_list: list[dict[str, str]] = []
            vecs: list[np.ndarray] = []
            new_rows: list[dict[str, Any]] = []
            now = _utcnow()
            for alias, rel in items:
                hit = emb_map.get((alias, rel))
                if hit is not None:
                    sha, v = hit
                else:
                    try:
                        p = roots.resolve(alias, rel, require_writable=False)
                        if not p.exists():
                            continue
                        st = p.stat()
                        sha = compute_file_sha256(p)
                        with Image.open(p) as im:
                            dhash = compute_dhash64(im)
                            v = embedder.embed_pil(im)
                        new_rows.append(
                            {
                                "project_id": project_id,
                                "root_alias": alias,
                                "relative_path": rel,
                                "embedder_id": embedder.embedder_id,
                                "dim": int(v.shape[0]),
                                "vector_blob": v.astype(np.float32).tobytes(),
                                "sha256_hash": sha,
                                "dhash_64": dhash,
                                "size_bytes": st.st_size,
                                "mtime_ns": st.st_mtime_ns,
                                "updated_at": now,
                            }
                        )
                    except Exception:
                        continue
                meta_list.append({"root_alias": alias, "relative_path": rel, "sha256": sha})
                vecs.append(v)

            if new_rows:
                with Session(self.engine) as session:
                    self._upsert_embeddings_batch(session, new_rows)
                    session.commit()
            if not vecs:
                return [], np.zeros((0, embedder.dim), dtype=np.float32)
            return meta_list, np.vstack(vecs).astype(np.float32)

        loaded = {s: _load_split_vectors(split_paths[s]) for s in ("train", "val", "test")}

        pairs_to_audit = [("train", "val"), ("train", "test"), ("val", "test")]
        matrix: dict[str, dict[str, Any]] = {}
        all_leaks: list[dict[str, Any]] = []

        for sa, sb in pairs_to_audit:
            ma, va = loaded[sa]
            mb, vb = loaded[sb]
            key = f"{sa}_vs_{sb}"
            if len(ma) == 0 or len(mb) == 0:
                matrix[key] = {
                    "split_a": sa,
                    "split_b": sb,
                    "exact_leak_count": 0,
                    "near_leak_count": 0,
                    "total_leak_pairs": 0,
                    "severity": "clean",
                }
                continue

            exact_count = 0
            near_count = 0
            blk = 512
            for i0 in range(0, len(ma), blk):
                i1 = min(len(ma), i0 + blk)
                sims = va[i0:i1] @ vb.T
                ri, ci = np.where(sims >= near_threshold)
                for r_off, c_idx in zip(ri.tolist(), ci.tolist()):
                    a_item = ma[i0 + r_off]
                    b_item = mb[c_idx]
                    sc = float(sims[r_off, c_idx])
                    is_exact = (a_item["sha256"] == b_item["sha256"]) or (
                        a_item["relative_path"] == b_item["relative_path"]
                    )
                    if is_exact:
                        exact_count += 1
                    else:
                        near_count += 1
                    all_leaks.append(
                        {
                            "pair": key,
                            "type": "exact" if is_exact else "near_duplicate",
                            "cosine_similarity": round(sc, 5),
                            "split_a": sa,
                            "path_a": a_item["relative_path"],
                            "split_b": sb,
                            "path_b": b_item["relative_path"],
                        }
                    )

            total_l = exact_count + near_count
            sev = "critical" if exact_count > 0 else ("warning" if near_count > 0 else "clean")
            matrix[key] = {
                "split_a": sa,
                "split_b": sb,
                "split_a_count": len(ma),
                "split_b_count": len(mb),
                "exact_leak_count": exact_count,
                "near_leak_count": near_count,
                "total_leak_pairs": total_l,
                "severity": sev,
            }

        all_leaks.sort(key=lambda x: (x["type"] == "exact", x["cosine_similarity"]), reverse=True)
        total_leaks = sum(v["total_leak_pairs"] for v in matrix.values())
        return {
            "snapshot_id": snapshot_id,
            "project_id": project_id,
            "embedder_id": embedder.embedder_id,
            "near_threshold": near_threshold,
            "has_leakage": total_leaks > 0,
            "total_leak_pairs": total_leaks,
            "matrix": matrix,
            "top_leaking_pairs": all_leaks[:top_pairs_limit],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def load_project_vectors(
        self,
        project_id: str = DEFAULT_PROJECT_ID,
        embedder_id: str = "visionops-spatial-v1",
        *,
        limit: int = 50000,
    ) -> list[dict[str, Any]]:
        """Load indexed float32 embedding vectors + metadata for a project (for SemDeDup / coreset sampling)."""
        with Session(self.engine) as session:
            rows = session.execute(
                select(
                    AssetEmbeddingRow.id,
                    AssetEmbeddingRow.root_alias,
                    AssetEmbeddingRow.relative_path,
                    AssetEmbeddingRow.sha256_hash,
                    AssetEmbeddingRow.vector_blob,
                    AssetEmbeddingRow.dim,
                )
                .where(
                    AssetEmbeddingRow.project_id == project_id,
                    AssetEmbeddingRow.embedder_id == embedder_id,
                )
                .order_by(AssetEmbeddingRow.id.asc())
                .limit(max(1, min(limit, 100000)))
            ).all()
        out: list[dict[str, Any]] = []
        for aid, r_alias, rel, sha, blob, dim in rows:
            vec = np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy()
            out.append(
                {
                    "asset_id": int(aid),
                    "root_alias": str(r_alias),
                    "relative_path": str(rel),
                    "sha256": str(sha or ""),
                    "vector": vec,
                }
            )
        return out

    def compute_2d_scatter(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        embedder_id: str = "visionops-spatial-v1",
        method: Literal["pca", "umap", "tsne"] = "pca",
        color_by: Literal["folder", "split", "class", "uniqueness", "hardness"] = "folder",
        limit: int = 50000,
        force_recompute: bool = False,
    ) -> dict[str, Any]:
        """High-scale 2D embedding projection (PCA / UMAP / t-SNE) with disk caching & unlimited classes."""
        t0 = time.perf_counter()
        limit = max(2, min(limit, 200_000))
        loaded, _ = self.ensure_persistent_index(project_id=project_id, embedder_id=embedder_id)

        if loaded.count == 0 or loaded.vectors_mmap is None:
            return {
                "project_id": project_id,
                "embedder_id": embedder_id,
                "method": method,
                "color_by": color_by,
                "backend_used": "empty",
                "cached": False,
                "count": 0,
                "unique_groups": 0,
                "elapsed_ms": 0.0,
                "points": [],
            }

        n_use = min(loaded.count, limit)
        proj_dir = self._project_artifacts_dir(project_id) / "projections"
        proj_dir.mkdir(parents=True, exist_ok=True)
        safe_emb = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in embedder_id)
        cache_path = proj_dir / f"{safe_emb}_{method}_{loaded.signature}_{n_use}.npz"

        coords: np.ndarray | None = None
        backend_used = method
        cached = False

        if not force_recompute and cache_path.exists():
            try:
                npz = np.load(cache_path, allow_pickle=False)
                coords = np.asarray(npz["coords"], dtype=np.float32)
                backend_used = str(npz["backend"].item()) if "backend" in npz else method
                cached = coords.shape == (n_use, 2)
            except Exception:
                coords = None

        if coords is None or not cached:
            mat = np.asarray(loaded.vectors_mmap[:n_use], dtype=np.float32)
            if method == "umap":
                coords, backend_used = _project_umap_2d(mat)
            elif method == "tsne":
                coords, backend_used = _project_tsne_2d(mat)
            else:
                coords = _project_pca_2d(mat)
                backend_used = "numpy_cov_pca"
            try:
                np.savez(cache_path, coords=coords, backend=np.array(backend_used))
            except Exception:
                pass

        # Enrich with optional quality/split/class metadata (unlimited distinct groups - no 100-class cap!)
        qual_map: dict[str, tuple[str, str, float | None, float | None]] = {}
        if color_by in {"split", "class", "uniqueness", "hardness"}:
            with Session(self.engine) as session:
                qrows = session.execute(
                    select(
                        SampleQualityRow.relative_path,
                        SampleQualityRow.split,
                        SampleQualityRow.classes_json,
                        SampleQualityRow.uniqueness,
                        SampleQualityRow.hardness,
                    ).where(SampleQualityRow.project_id == project_id)
                ).all()
            for rel, sp, cls_j, uniq, hard in qrows:
                first_cls = "unlabeled"
                try:
                    cl = json.loads(cls_j or "[]")
                    if cl:
                        first_cls = str(cl[0])
                except Exception:
                    pass
                qual_map[str(rel)] = (
                    str(sp or "unassigned"),
                    first_cls,
                    float(uniq) if uniq is not None else None,
                    float(hard) if hard is not None else None,
                )

        groups_seen: set[str] = set()
        points = []
        for idx in range(n_use):
            rel = loaded.relative_paths[idx]
            folder = rel.rsplit("/", 1)[0] if "/" in rel else "/"
            qm = qual_map.get(rel)
            score_val: float | None = None
            if color_by == "split":
                grp = qm[0] if qm else "unassigned"
            elif color_by == "class":
                grp = qm[1] if qm else "unlabeled"
            elif color_by == "uniqueness":
                score_val = qm[2] if qm else None
                grp = f"uniq_{int((score_val or 0.0) * 5)}" if score_val is not None else "unscored"
            elif color_by == "hardness":
                score_val = qm[3] if qm else None
                grp = f"hard_{int((score_val or 0.0) * 5)}" if score_val is not None else "unscored"
            else:
                grp = folder
            groups_seen.add(grp)
            points.append(
                {
                    "id": loaded.ids[idx],
                    "root_alias": loaded.root_aliases[idx],
                    "relative_path": rel,
                    "folder": folder,
                    "group": grp,
                    "score": round(score_val, 4) if score_val is not None else None,
                    "x": round(float(coords[idx, 0]), 5),
                    "y": round(float(coords[idx, 1]), 5),
                }
            )
        return {
            "project_id": project_id,
            "embedder_id": embedder_id,
            "method": method,
            "color_by": color_by,
            "backend_used": backend_used,
            "cached": cached,
            "count": len(points),
            "total_indexed": loaded.count,
            "unique_groups": len(groups_seen),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "points": points,
        }

    def execute_lasso_action(
        self,
        *,
        project_id: str = DEFAULT_PROJECT_ID,
        relative_paths: list[str],
        action: Literal["tag_outliers", "cut_vcs_branch", "export_json"],
        tag_name: str = "lasso_selection",
        branch_name: str = "",
        output_relative_dir: str = "lasso_exports",
    ) -> dict[str, Any]:
        """Apply a downstream curation action directly to a lasso-selected embedding cluster."""
        cleaned = list(dict.fromkeys(p.replace("\\", "/").strip() for p in relative_paths if p.strip()))
        if not cleaned:
            raise ValueError("No relative_paths supplied for lasso action")

        if action == "tag_outliers":
            tag = tag_name.strip() or "lasso_selection"
            tags_path = self._project_artifacts_dir(project_id) / "sample_tags.json"
            tags_map: dict[str, list[str]] = {}
            if tags_path.exists():
                try:
                    tags_map = json.loads(tags_path.read_text(encoding="utf-8"))
                except Exception:
                    tags_map = {}
            updated = 0
            for rel in cleaned:
                cur = list(tags_map.get(rel, []))
                if tag not in cur:
                    cur.append(tag)
                tags_map[rel] = cur
                updated += 1
            tags_path.write_text(json.dumps(tags_map, indent=2), encoding="utf-8")
            return {
                "action": "tag_outliers",
                "project_id": project_id,
                "tag": tag,
                "tagged_count": updated,
                "tags_file": str(tags_path),
            }

        if action == "cut_vcs_branch":
            from visionops.storage.sharding import ContentAddressedBlobStore
            from visionops.storage.vcs import VisionVCSRepo

            base = self._project_artifacts_dir(project_id)
            vcs = VisionVCSRepo(base / "visionvcs", blob_store=ContentAddressedBlobStore(base / "blob_store"))
            bname = re.sub(r"[^a-zA-Z0-9._/-]+", "-", (branch_name or f"lasso-{int(time.time())}")).strip("-")
            if not bname:
                bname = f"lasso-{int(time.time())}"
            existing_names = {b["name"] for b in vcs.list_branches()}
            if vcs.head_commit_id() is not None:
                if bname not in existing_names:
                    vcs.create_branch(bname)
                vcs.switch_branch(bname)
            else:
                # Fresh repo with zero commits yet: point symbolic HEAD directly to the new branch
                vcs._atomic_write_bytes(vcs.head_file, f"ref: refs/heads/{bname}\n".encode("utf-8"))
            roots = self.catalog.get_root_manager(project_id)
            samples_payload: list[dict[str, Any]] = []
            for rel in cleaned:
                try:
                    p = roots.resolve("output", rel, require_writable=False)
                except Exception:
                    continue
                if p.exists() and p.is_file():
                    samples_payload.append(
                        {
                            "sample_id": rel,
                            "source_path": str(p),
                            "split": None,
                            "label_state": "unlabeled",
                            "annotations": [],
                        }
                    )
            if not samples_payload:
                raise ValueError("None of the lassoed paths exist on disk under output/")
            vcs.stage_samples(samples_payload)
            commit = vcs.commit(message=f"Lasso embedding cluster ({len(samples_payload)} samples)", author="ocucycle-lasso")
            return {
                "action": "cut_vcs_branch",
                "project_id": project_id,
                "branch": bname,
                "staged_count": len(samples_payload),
                "commit_id": commit.get("commit_id"),
            }

        # export_json
        roots = self.catalog.get_root_manager(project_id)
        out_dir = roots.resolve("output", output_relative_dir.strip("/") or "lasso_exports", require_writable=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"lasso_{re.sub(r'[^a-zA-Z0-9_-]+', '_', tag_name or 'cluster')}_{int(time.time())}.json"
        out_path = out_dir / fname
        payload = {
            "project_id": project_id,
            "tag": tag_name,
            "count": len(cleaned),
            "relative_paths": cleaned,
            "exported_at": _utcnow().isoformat(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "action": "export_json",
            "project_id": project_id,
            "count": len(cleaned),
            "output_path": str(out_path),
            "relative_output_path": f"{(output_relative_dir.strip('/') or 'lasso_exports')}/{fname}",
        }
