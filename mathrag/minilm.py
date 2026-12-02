from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .index import _topk
from .utils import get_logger

log = get_logger("minilm")

# 环境里的 transformers 安装不完整（缺 version.py），优先用随仓库解压的 pylibs
_PYLIB = Path(__file__).resolve().parents[1] / "diagnosis_out" / "pylibs"
if _PYLIB.exists() and str(_PYLIB) not in sys.path:
    sys.path.insert(0, str(_PYLIB))

MODEL_GLOB = "models--sentence-transformers--all-MiniLM-L6-v2"


def find_model_dir(model_dir: str | None = None) -> Path:
    """定位本地 MiniLM snapshot；不联网。"""
    if model_dir:
        p = Path(model_dir).expanduser()
        if p.exists():
            return p
    hub = Path.home() / ".cache" / "huggingface" / "hub" / MODEL_GLOB / "snapshots"
    snaps = sorted(p for p in hub.iterdir() if p.is_dir()) if hub.exists() else []
    if not snaps:
        raise FileNotFoundError(f"找不到 MiniLM 缓存：{hub}；请设置 dense.minilm_dir")
    return snaps[-1]


class MinilmIndex:
    """用本地 MiniLM 句向量替代 LSA dense。

    文档向量在 scripts/23_dense_minilm.py 里离线算好（int8 量化、max_length=256），
    查询向量在线编码；接口与 DenseIndex.search 兼容。
    """

    def __init__(self, embeddings: np.ndarray, doc_ids: list[str],
                 model_dir: str | None = None, max_length: int = 256,
                 quantize: bool = True):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.doc_ids = list(doc_ids)
        self.model_dir = find_model_dir(model_dir)
        self.max_length = max_length
        self.quantize = quantize
        self._tok = None
        self._model = None

    @classmethod
    def load(cls, index_dir: Path, model_dir: str | None = None,
             max_length: int = 256) -> "MinilmIndex":
        emb_path = index_dir / "dense_minilm.npy"
        ids_path = index_dir / "dense_minilm_ids.json"
        if not emb_path.exists() or not ids_path.exists():
            raise FileNotFoundError(
                f"缺少 MiniLM 向量 {emb_path} 或 {ids_path}；请先运行 scripts/23_dense_minilm.py 并导出"
            )
        embeddings = np.load(emb_path)
        doc_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        log.info("MiniLM 索引: %d 文档 × %d 维", *embeddings.shape)
        return cls(embeddings, doc_ids, model_dir, max_length)

    def _ensure_encoder(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True).eval()
        if self.quantize:
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self._model = model

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        import torch

        self._ensure_encoder()
        out = np.zeros((len(texts), self.embeddings.shape[1]), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = self._tok(batch, padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt")
                hidden = self._model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                emb = torch.nn.functional.normalize(emb, dim=-1)
                out[start:start + len(batch)] = emb.numpy()
        return out

    def search(self, text: str, k: int) -> list[tuple[str, float]]:
        q = self.encode([text])[0]
        scores = self.embeddings @ q
        idx = _topk(scores, k)
        return [(self.doc_ids[i], float(scores[i])) for i in idx]
