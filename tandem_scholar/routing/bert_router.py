"""
BertRouter — 专用 BERT 分类器做路由决策。

Phase 2 核心：用微调后的轻量 BERT 模型替代 LLMJudgeRouter，
实现快速（<20ms CPU）、低成本的路由决策。

模型架构::

    prompt → Tokenizer → BERT Encoder → [CLS] → Linear → Sigmoid → strong_win_rate
                                                                     (P(cloud | prompt))

未训练时 (冷启动): 返回 0.5（不确定），由 CascadeRouter 兜底到 LLMJudgeRouter。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from tandem_scholar.routing.router_base import Router

logger = logging.getLogger(__name__)

# 默认模型路径（相对于项目根目录）
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "bert_router"


class BertRouter(Router):
    """基于微调 BERT 的专用路由模型。

    使用 HuggingFace transformers 加载模型 + 分词器进行推理。

    Usage::

        router = BertRouter(model_path="tandem_scholar/routing/models/bert_router")
        score = router.calculate_strong_win_rate("帮我写一段摘要")
        # score > 0.5 → cloud, score < 0.5 → local
    """

    def __init__(
        self,
        model_path: str = "",
        device: str = "cpu",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._model_path = str(model_path) if model_path else str(DEFAULT_MODEL_DIR)
        self._device = device
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False

        self._try_load()

    # ------------------------------------------------------------------
    def _try_load(self) -> None:
        """尝试加载模型，失败则保持未加载状态（冷启动兼容）。"""
        model_dir = Path(self._model_path)
        if not model_dir.exists() or not (model_dir / "config.json").exists():
            logger.info(
                "BertRouter: 模型未找到 (%s)，将返回 neutral 分数 0.5。" "运行 train_router.py 训练模型。",
                self._model_path,
            )
            return

        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch

            self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._model_path,
                num_labels=1,  # 单 logit → sigmoid → P(cloud)
            )
            # 选择设备
            if self._device == "cuda" and torch.cuda.is_available():
                self._model = self._model.to("cuda")
            else:
                self._model = self._model.to("cpu")
            self._model.eval()
            self._loaded = True
            logger.info("BertRouter: 模型加载成功 (%s)", self._model_path)
        except ImportError:
            logger.warning("BertRouter: transformers 未安装，无法加载模型。" "运行: pip install transformers torch")
        except Exception as exc:
            logger.warning("BertRouter: 模型加载失败 (%s): %s", self._model_path, exc)

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    def calculate_strong_win_rate(self, prompt: str) -> float:
        """推理：返回 P(cloud | prompt) ∈ [0, 1]。

        未加载模型时返回 0.5（不确定）。
        """
        if not self._loaded:
            return 0.5

        try:
            import torch

            inputs = self._tokenizer(
                prompt,
                truncation=True,
                max_length=512,
                padding="max_length",
                return_tensors="pt",
            )
            # 移到模型所在设备
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits  # shape: (1, 1)
                score = float(torch.sigmoid(logits).squeeze().cpu().item())

            return score

        except Exception as exc:
            logger.warning("BertRouter: 推理失败: %s，回退到 0.5", exc)
            return 0.5

    # ------------------------------------------------------------------
    def reload(self) -> None:
        """重新加载模型（训练后热更新）。"""
        self._loaded = False
        self._model = None
        self._tokenizer = None
        self._try_load()

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return f"BertRouter({self._model_path}, {status})"


# ---------------------------------------------------------------------------
# EmbeddingRouter — BGE 嵌入 + 轻量分类器（无需下载新模型）
# ---------------------------------------------------------------------------
_EMBEDDING_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "paper_kg" / "Models" / "BAAI" / "bge-large-en-v1.5"


class EmbeddingRouter(Router):
    """基于 BGE 嵌入 + sklearn 分类器的轻量路由。

    适用于无法下载 BERT 模型的网络受限环境。
    使用本地已有的 BGE 模型编码 prompt，再用逻辑回归/MLP 分类。

    Usage::

        router = EmbeddingRouter(model_path="tandem_scholar/routing/models/embedding_router.pkl")
        score = router.calculate_strong_win_rate("帮我写摘要")
    """

    def __init__(
        self,
        model_path: str = "",
        embedding_model: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._model_path = str(model_path) if model_path else str(Path(__file__).resolve().parent / "models" / "embedding_router.pkl")
        self._embedding_model_path = str(embedding_model) if embedding_model else str(_EMBEDDING_MODEL_DIR)

        self._embedder: Any = None
        self._classifier: Any = None
        self._loaded = False
        self._try_load()

    def _try_load(self) -> None:
        model_path = Path(self._model_path)
        if not model_path.exists():
            logger.info(
                "EmbeddingRouter: 模型未找到 (%s)，返回 neutral 分数 0.5。",
                self._model_path,
            )
            return

        try:
            import pickle
            import sentence_transformers

            self._embedder = sentence_transformers.SentenceTransformer(self._embedding_model_path, device="cpu")
            with open(self._model_path, "rb") as f:
                self._classifier = pickle.load(f)
            self._loaded = True
            logger.info("EmbeddingRouter: 模型加载成功 (%s)", self._model_path)
        except ImportError:
            logger.warning("EmbeddingRouter: 缺少依赖 (sentence-transformers)")
        except Exception as exc:
            logger.warning("EmbeddingRouter: 加载失败 (%s): %s", self._model_path, exc)

    @property
    def available(self) -> bool:
        return self._loaded

    def calculate_strong_win_rate(self, prompt: str) -> float:
        if not self._loaded:
            return 0.5

        try:
            emb = self._embedder.encode([prompt], show_progress_bar=False)
            # sklearn classifier: predict_proba returns (n_samples, n_classes)
            proba = self._classifier.predict_proba(emb)
            # class 0=local, class 1=cloud → P(cloud)
            if proba.shape[1] == 2:
                score = float(proba[0, 1])
            else:
                score = float(proba[0, 0])
            return score
        except Exception as exc:
            logger.warning("EmbeddingRouter: 推理失败: %s", exc)
            return 0.5

    def reload(self) -> None:
        self._loaded = False
        self._embedder = None
        self._classifier = None
        self._try_load()

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        return f"EmbeddingRouter({self._model_path}, {status})"
