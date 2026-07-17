#!/usr/bin/env python3
"""
训练专用 BERT 路由模型 (Phase 2)。

用法::

    # 1. 先用 LLM Judge 引导标注种子 prompt（冷启动）
    python tandem_scholar/scripts/train_router.py bootstrap \\
        --seed-prompts seeds.txt --output models/bert_router

    # 2. 从偏好数据训练
    python tandem_scholar/scripts/train_router.py train \\
        --data logs/routing_preferences.jsonl \\
        --output tandem_scholar/routing/models/bert_router \\
        --base-model bert-base-chinese \\
        --epochs 3

    # 3. 仅导出 ONNX（已有 HF 模型）
    python tandem_scholar/scripts/train_router.py export-onnx \\
        --model tandem_scholar/routing/models/bert_router
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Optional

# 确保项目根路径
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 训练核心
# ---------------------------------------------------------------------------
def train_router(
    data_path: str,
    output_dir: str,
    base_model: str = "bert-base-chinese",
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    val_split: float = 0.1,
    seed: int = 42,
    export_onnx: bool = False,
    freeze_base: bool = False,
) -> None:
    """从 JSONL 偏好数据训练 BERT 分类器。

    Args:
        data_path: JSONL 偏好数据路径
        output_dir: 模型输出目录
        base_model: HuggingFace 基础模型名
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        max_length: 最大 token 长度
        val_split: 验证集比例
        seed: 随机种子
        export_onnx: 是否同时导出 ONNX
    """
    try:
        import numpy as np
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            Trainer,
            TrainingArguments,
            EarlyStoppingCallback,
        )
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError as e:
        logger.error("缺少依赖: %s。运行: pip install transformers torch scikit-learn", e)
        sys.exit(1)

    # ── 1. 加载数据 ──
    data_file = Path(data_path)
    if not data_file.exists():
        logger.error("数据文件不存在: %s", data_path)
        sys.exit(1)

    records: list[dict] = []
    for line in data_file.read_text(encoding="utf-8").strip().split("\n"):
        if not line:
            continue
        try:
            rec = json.loads(line)
            records.append(rec)
        except json.JSONDecodeError:
            continue

    if len(records) < 10:
        logger.error(
            "训练数据不足（仅 %d 条，最少需要 10 条）。" "请先运行 bootstrap 命令生成种子数据。",
            len(records),
        )
        sys.exit(1)

    logger.info("加载 %d 条偏好记录", len(records))

    # 标签分布统计
    n_cloud = sum(1 for r in records if r.get("label") == 1)
    n_local = sum(1 for r in records if r.get("label") == 0)
    logger.info("标签分布: cloud=%d, local=%d", n_cloud, n_local)

    # ── 2. 划分数据集 ──
    random.seed(seed)
    random.shuffle(records)
    split_idx = max(1, int(len(records) * (1 - val_split)))
    train_records = records[:split_idx]
    val_records = records[split_idx:]
    logger.info("训练集: %d, 验证集: %d", len(train_records), len(val_records))

    # ── 3. Dataset ──
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    class RouteDataset(Dataset):
        def __init__(self, recs, tok, max_len):
            self.recs = recs
            self.tok = tok
            self.max_len = max_len

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, idx):
            r = self.recs[idx]
            encoded = self.tok(
                r["prompt"],
                truncation=True,
                max_length=self.max_len,
                padding="max_length",
                return_tensors="pt",
            )
            return {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": encoded["attention_mask"].squeeze(0),
                "labels": torch.tensor(float(r["label"]), dtype=torch.float),
            }

    train_dataset = RouteDataset(train_records, tokenizer, max_length)
    val_dataset = RouteDataset(val_records, tokenizer, max_length)

    # ── 4. 模型 ──
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("使用设备: %s", device)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=1,  # 回归头 → sigmoid → P(cloud)
    )

    # 可选：冻结基座，只训练分类头（小数据集推荐）
    if freeze_base:
        for name, param in model.bert.named_parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info("冻结 BERT 基座，仅训练分类头 (可训练: %d / %d = %.1f%%)", trainable, total, 100 * trainable / total)

    # ── 5. 训练 ──
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    has_val = len(val_records) > 0
    training_args = TrainingArguments(
        output_dir=str(output_path / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=max(1, len(train_dataset) // (batch_size * 5)),
        eval_strategy="steps" if has_val else "no",
        eval_steps=max(1, len(train_dataset) // (batch_size * 3)) if has_val else None,
        save_strategy="steps",
        save_steps=max(1, len(train_dataset) // (batch_size * 3)),
        save_total_limit=2,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        greater_is_better=False,
        report_to="none",
        seed=seed,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = (1 / (1 + np.exp(-logits)) > 0.5).astype(int).flatten()
        labels = labels.astype(int).flatten()
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, zero_division=0),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)] if len(val_records) >= 10 else [],
    )

    logger.info("开始训练...")
    trainer.train()

    # ── 6. 评估 ──
    if has_val:
        eval_results = trainer.evaluate()
        logger.info("验证集结果: %s", json.dumps(eval_results, indent=2))
    else:
        logger.info("无验证集，跳过评估")

    # ── 7. 保存 ──
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    logger.info("模型已保存到: %s", output_path)

    # ── 8. 测试推理 ──
    _test_inference(output_path)

    # ── 9. ONNX 导出（可选） ──
    if export_onnx:
        _export_onnx(str(output_path), str(output_path / "model.onnx"), max_length)


# ---------------------------------------------------------------------------
# 引导标注（冷启动）
# ---------------------------------------------------------------------------
def bootstrap_seed_data(
    seed_prompts_path: str,
    output_dir: str,
    base_model: str = "bert-base-chinese",
) -> None:
    """用 LLMJudgeRouter 批量标注种子 prompt。

    从文本文件（每行一个 prompt）或 JSONL 读取种子 prompt，
    调用 LLMJudgeRouter 自动标注，生成训练数据。
    """
    from tandem_scholar.routing.preference_store import PreferenceStore
    from tandem_scholar.routing.routers import LLMJudgeRouter

    # ── 读取种子 prompt ──
    seed_path = Path(seed_prompts_path)
    if not seed_path.exists():
        logger.error("种子文件不存在: %s", seed_prompts_path)
        sys.exit(1)

    prompts: list[str] = []
    raw = seed_path.read_text(encoding="utf-8")
    if seed_path.suffix == ".jsonl":
        for line in raw.strip().split("\n"):
            if not line:
                continue
            try:
                prompts.append(json.loads(line)["prompt"])
            except (json.JSONDecodeError, KeyError):
                continue
    else:
        # 纯文本，每行一个 prompt
        prompts = [line.strip() for line in raw.strip().split("\n") if line.strip()]

    if not prompts:
        logger.error("未找到任何种子 prompt")
        sys.exit(1)

    logger.info("读取 %d 个种子 prompt，开始 LLM Judge 标注...", len(prompts))

    # ── 用 LLMJudge 标注 ──
    judge = LLMJudgeRouter()
    if not judge.available:
        logger.error("LLMJudgeRouter 不可用（本地模型未配置）。" "请确保 LOCAL_BASE_URL 和 LOCAL_MODEL 环境变量正确设置。")
        sys.exit(1)

    store = PreferenceStore()

    def label_fn(prompt: str):
        score = judge.calculate_strong_win_rate(prompt)
        # score > 0.5 → cloud, score < 0.5 → local
        label = 1 if score >= 0.5 else 0
        confidence = abs(score - 0.5) * 2  # 映射到 [0, 1]
        return label, confidence

    count = store.bootstrap_from_prompts(prompts, label_fn, source="bootstrap_llm_judge")
    logger.info("成功标注 %d/%d 条 prompt", count, len(prompts))

    # 统计
    stats = store.count()
    logger.info("偏好存储统计: %s", stats)

    # ── 导出训练数据 ──
    output_path = Path(output_dir) / "bootstrap_train.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = store.export_training_data()
    with open(output_path, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    logger.info("训练数据已导出到: %s (%d 条)", output_path, len(data))

    print(f"\n✅ 引导标注完成！下一步：")
    print(f"   python tandem_scholar/scripts/train_router.py train \\")
    print(f"       --data {store.path} \\")
    print(f"       --output tandem_scholar/routing/models/bert_router \\")
    print(f"       --base-model {base_model}")


# ---------------------------------------------------------------------------
# ONNX 导出
# ---------------------------------------------------------------------------
def _export_onnx(model_dir: str, onnx_path: str, max_length: int = 256) -> None:
    """将 HF 模型导出为 ONNX 格式（需安装 optimum）。"""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer

        logger.info("导出 ONNX 模型...")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = ORTModelForSequenceClassification.from_pretrained(model_dir, export=True)
        model.save_pretrained(str(Path(onnx_path).parent / "onnx"))
        tokenizer.save_pretrained(str(Path(onnx_path).parent / "onnx"))
        logger.info("ONNX 模型已保存到: %s/onnx/", Path(onnx_path).parent)
    except ImportError:
        logger.warning("未安装 optimum[onnxruntime]，跳过 ONNX 导出。" "安装: pip install optimum[onnxruntime]")
    except Exception as exc:
        logger.warning("ONNX 导出失败: %s", exc)


# ---------------------------------------------------------------------------
# 测试推理
# ---------------------------------------------------------------------------
def _test_inference(model_dir: Path) -> None:
    """快速验证模型推理是否正常。"""
    from tandem_scholar.routing.bert_router import BertRouter

    test_prompts = [
        "帮我打开论文",
        "对比这两篇论文的创新点和实验设计",
        "写一段500字的文献综述",
        "帮我查看ref.bib",
    ]

    router = BertRouter(model_path=str(model_dir))
    if not router.available:
        logger.warning("推理测试跳过：模型未成功加载")
        return

    logger.info("── 推理测试 ──")
    for p in test_prompts:
        score = router.calculate_strong_win_rate(p)
        decision = "☁️ cloud" if score >= 0.5 else "💻 local"
        logger.info("  [%.3f → %s] %s", score, decision, p)


# ---------------------------------------------------------------------------
# 嵌入分类器训练（无需下载 BERT，用本地 BGE 模型）
# ---------------------------------------------------------------------------
def train_embedding_router(
    data_path: str,
    output_path: str,
    embedding_model: str = "",
    classifier: str = "logistic",
    seed: int = 42,
) -> None:
    """用 BGE 嵌入 + sklearn 分类器训练轻量路由模型。"""
    import pickle

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    try:
        import sentence_transformers
    except ImportError:
        logger.error("缺少 sentence-transformers.")
        sys.exit(1)

    data_file = Path(data_path)
    if not data_file.exists():
        logger.error("数据文件不存在: %s", data_path)
        sys.exit(1)

    records: list[dict] = []
    for line in data_file.read_text(encoding="utf-8").strip().split("\n"):
        if not line:
            continue
        try:
            rec = json.loads(line)
            if not rec["prompt"].startswith("#"):
                records.append(rec)
        except (json.JSONDecodeError, KeyError):
            continue

    if len(records) < 5:
        logger.error("训练数据不足（仅 %d 条）。", len(records))
        sys.exit(1)

    logger.info("加载 %d 条偏好记录", len(records))
    prompts = [r["prompt"] for r in records]
    labels = np.array([r["label"] for r in records])
    n_cloud = int(labels.sum())
    logger.info("标签分布: cloud=%d, local=%d", n_cloud, len(labels) - n_cloud)

    emb_path = str(embedding_model) if embedding_model else str(_PROJECT_ROOT / "paper_kg" / "Models" / "BAAI" / "bge-large-en-v1.5")
    logger.info("加载嵌入模型: %s", emb_path)
    embedder = sentence_transformers.SentenceTransformer(emb_path, device="cpu")
    logger.info("编码 %d 条 prompt...", len(prompts))
    X = embedder.encode(prompts, show_progress_bar=True)
    logger.info("嵌入维度: %d", X.shape[1])

    if classifier == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.2,
        )
    else:
        clf = LogisticRegression(max_iter=500, random_state=seed, class_weight="balanced")

    clf.fit(X, labels)
    preds = clf.predict(X)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    logger.info("训练集准确率: %.3f, F1: %.3f", acc, f1)
    logger.info("\n%s", classification_report(labels, preds, target_names=["local", "cloud"], zero_division=0))

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "wb") as f:
        pickle.dump(clf, f)
    logger.info("模型已保存到: %s", output_file)

    logger.info("── 推理测试 ──")
    for p in ["帮我打开论文", "对比两篇论文的创新点", "写一段文献综述", "查看ref.bib"]:
        emb = embedder.encode([p], show_progress_bar=False)
        proba = clf.predict_proba(emb)
        score = float(proba[0, 1]) if proba.shape[1] == 2 else float(proba[0, 0])
        logger.info("  [%.3f → %s] %s", score, "cloud" if score >= 0.5 else "local", p)

    print(f"\n✅ 嵌入路由模型训练完成！输出: {output_file}  准确率: {acc:.1%}  F1: {f1:.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="训练 BERT 路由模型 (Phase 2)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="从偏好数据训练模型")
    p_train.add_argument("--data", required=True, help="JSONL 偏好数据路径")
    p_train.add_argument("--output", required=True, help="模型输出目录")
    p_train.add_argument("--base-model", default="bert-base-chinese", help="基础模型 (默认: bert-base-chinese)")
    p_train.add_argument("--epochs", type=int, default=3, help="训练轮数 (默认: 3)")
    p_train.add_argument("--batch-size", type=int, default=8, help="批次大小 (默认: 8)")
    p_train.add_argument("--lr", type=float, default=2e-5, help="学习率 (默认: 2e-5)")
    p_train.add_argument("--max-length", type=int, default=256, help="最大 token 长度 (默认: 256)")
    p_train.add_argument("--val-split", type=float, default=0.1, help="验证集比例 (默认: 0.1)")
    p_train.add_argument("--seed", type=int, default=42, help="随机种子")
    p_train.add_argument("--export-onnx", action="store_true", help="同时导出 ONNX 模型")
    p_train.add_argument("--freeze-base", action="store_true", help="冻结 BERT 基座，仅训练分类头（小数据集推荐）")

    # bootstrap
    p_boot = sub.add_parser("bootstrap", help="用 LLM Judge 引导标注种子数据")
    p_boot.add_argument("--seed-prompts", required=True, help="种子 prompt 文件（每行一个或 JSONL）")
    p_boot.add_argument("--output", default="tandem_scholar/routing/models/bert_router", help="输出目录")
    p_boot.add_argument("--base-model", default="bert-base-chinese", help="用于后续训练的基础模型")

    # export-onnx
    p_onnx = sub.add_parser("export-onnx", help="将已有 HF 模型导出为 ONNX")
    p_onnx.add_argument("--model", required=True, help="HF 模型目录")
    p_onnx.add_argument("--max-length", type=int, default=256)

    # train-embedding (无需下载 BERT，用本地 BGE 嵌入)
    p_emb = sub.add_parser("train-embedding", help="用本地 BGE 嵌入 + sklearn 训练轻量路由")
    p_emb.add_argument("--data", required=True, help="JSONL 偏好数据路径")
    p_emb.add_argument("--output", required=True, help="输出 .pkl 文件路径")
    p_emb.add_argument("--embedding-model", default="", help="BGE 模型路径（默认 paper_kg 中的）")
    p_emb.add_argument("--classifier", default="logistic", choices=["logistic", "mlp"])
    p_emb.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "train":
        train_router(
            data_path=args.data,
            output_dir=args.output,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            max_length=args.max_length,
            val_split=args.val_split,
            seed=args.seed,
            export_onnx=args.export_onnx,
            freeze_base=args.freeze_base,
        )
    elif args.command == "bootstrap":
        bootstrap_seed_data(
            seed_prompts_path=args.seed_prompts,
            output_dir=args.output,
            base_model=args.base_model,
        )
    elif args.command == "export-onnx":
        _export_onnx(args.model, args.model + "/model.onnx", args.max_length)
    elif args.command == "train-embedding":
        train_embedding_router(
            data_path=args.data,
            output_path=args.output,
            embedding_model=args.embedding_model,
            classifier=args.classifier,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
