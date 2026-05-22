"""
Multi-Task Training Script
===========================
Fine-tunes AraBERT jointly on:
  Task A — Dialect Identification  (MADAR / QADI)
  Task B — Sentiment Classification (ArSentD-LEV / AJGT)

Multi-task learning shares the encoder and adds separate classification heads.

Usage:
    python -m training.train \
        --dialect_dataset  CAMeL-Lab/madar \
        --sentiment_dataset ramybaly/arsentd_lev \
        --base_model       aubmindlab/bert-base-arabertv02-twitter \
        --output_dir       ./models/multitask_v1 \
        --epochs           5 \
        --batch_size       32
"""

from __future__ import annotations
import argparse
import logging
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


# ─────────────────────────────────────────────
# Label Maps
# ─────────────────────────────────────────────

DIALECT_LABELS = ["JOR", "EGY", "GLF", "NOR", "SOU", "MSA", "MGH", "TUN", "LYB", "IRQ"]
SENTIMENT_LABELS = ["positive", "negative", "neutral"]

DIALECT2ID  = {l: i for i, l in enumerate(DIALECT_LABELS)}
SENTIMENT2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}


# ─────────────────────────────────────────────
# Multi-Task Model
# ─────────────────────────────────────────────

class MultiTaskArabicModel(nn.Module):
    """
    Shared AraBERT encoder + two classification heads:
      - dialect_head  : N_dialect classes
      - sentiment_head: 3 classes (pos / neg / neu)
    """

    def __init__(
        self,
        base_model: str,
        n_dialects: int,
        n_sentiments: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.dialect_head  = nn.Linear(hidden, n_dialects)
        self.sentiment_head = nn.Linear(hidden, n_sentiments)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "dialect",          # "dialect" | "sentiment"
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])  # [CLS] token

        if task == "dialect":
            return self.dialect_head(cls)
        return self.sentiment_head(cls)


# ─────────────────────────────────────────────
# Dataset Utilities
# ─────────────────────────────────────────────

def load_dialect_data(dataset_name: str, tokenizer, max_length: int = 128):
    """Load and tokenise MADAR-style dialect dataset from HuggingFace."""
    logger.info("Loading dialect dataset: %s", dataset_name)
    ds = load_dataset(dataset_name)

    def tokenise(batch):
        return tokenizer(
            batch["text"], truncation=True, padding="max_length", max_length=max_length
        )

    def encode_label(batch):
        batch["labels"] = [DIALECT2ID.get(l, 0) for l in batch["dialect"]]
        return batch

    ds = ds.map(tokenise, batched=True)
    ds = ds.map(encode_label, batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


def load_sentiment_data(dataset_name: str, tokenizer, max_length: int = 128):
    """Load and tokenise ArSentD-LEV style sentiment dataset."""
    logger.info("Loading sentiment dataset: %s", dataset_name)
    ds = load_dataset(dataset_name)

    def tokenise(batch):
        return tokenizer(
            batch["text"], truncation=True, padding="max_length", max_length=max_length
        )

    def encode_label(batch):
        batch["labels"] = [SENTIMENT2ID.get(l.lower(), 2) for l in batch["sentiment"]]
        return batch

    ds = ds.map(tokenise, batched=True)
    ds = ds.map(encode_label, batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────

@dataclass
class TrainConfig:
    base_model:        str   = "aubmindlab/bert-base-arabertv02-twitter"
    dialect_dataset:   str   = "CAMeL-Lab/madar"
    sentiment_dataset: str   = "ramybaly/arsentd_lev"
    output_dir:        str   = "./models/multitask_v1"
    epochs:            int   = 5
    batch_size:        int   = 32
    lr:                float = 2e-5
    max_length:        int   = 128
    warmup_ratio:      float = 0.1
    weight_decay:      float = 0.01
    dialect_weight:    float = 0.5   # loss = 0.5 * L_dialect + 0.5 * L_sentiment
    seed:              int   = 42


class MultiTaskTrainer:

    def __init__(self, config: TrainConfig):
        self.cfg = config
        torch.manual_seed(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Device: %s", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.model = MultiTaskArabicModel(
            base_model=config.base_model,
            n_dialects=len(DIALECT_LABELS),
        ).to(self.device)

        # Datasets
        dialect_ds  = load_dialect_data(config.dialect_dataset, self.tokenizer, config.max_length)
        sentiment_ds = load_sentiment_data(config.sentiment_dataset, self.tokenizer, config.max_length)

        self.dial_train = DataLoader(dialect_ds["train"],   batch_size=config.batch_size, shuffle=True)
        self.dial_eval  = DataLoader(dialect_ds["test"],    batch_size=config.batch_size)
        self.sent_train = DataLoader(sentiment_ds["train"], batch_size=config.batch_size, shuffle=True)
        self.sent_eval  = DataLoader(sentiment_ds["test"],  batch_size=config.batch_size)

        # Optimiser
        total_steps = max(len(self.dial_train), len(self.sent_train)) * config.epochs
        warmup_steps = int(total_steps * config.warmup_ratio)

        self.optimiser = AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = get_linear_schedule_with_warmup(self.optimiser, warmup_steps, total_steps)
        self.criterion = nn.CrossEntropyLoss()

    def train(self):
        logger.info("Starting multi-task training for %d epochs", self.cfg.epochs)

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            dial_iter = iter(self.dial_train)
            sent_iter = iter(self.sent_train)
            total_loss = 0.0
            steps = max(len(self.dial_train), len(self.sent_train))

            for step in range(steps):
                self.optimiser.zero_grad()
                loss = torch.tensor(0.0, device=self.device)

                # ── Dialect batch ──
                try:
                    batch = next(dial_iter)
                except StopIteration:
                    dial_iter = iter(self.dial_train)
                    batch = next(dial_iter)

                logits = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                    task="dialect",
                )
                loss += self.cfg.dialect_weight * self.criterion(logits, batch["labels"].to(self.device))

                # ── Sentiment batch ──
                try:
                    batch = next(sent_iter)
                except StopIteration:
                    sent_iter = iter(self.sent_train)
                    batch = next(sent_iter)

                logits = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                    task="sentiment",
                )
                loss += (1 - self.cfg.dialect_weight) * self.criterion(logits, batch["labels"].to(self.device))

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimiser.step()
                self.scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / steps
            dial_f1, sent_f1 = self._evaluate()
            logger.info(
                "Epoch %d/%d  loss=%.4f  dialect_F1=%.4f  sentiment_F1=%.4f",
                epoch, self.cfg.epochs, avg_loss, dial_f1, sent_f1,
            )

        self._save()

    @torch.no_grad()
    def _evaluate(self) -> tuple[float, float]:
        self.model.eval()

        def eval_task(loader, task):
            preds, labels_all = [], []
            for batch in loader:
                logits = self.model(
                    batch["input_ids"].to(self.device),
                    batch["attention_mask"].to(self.device),
                    task=task,
                )
                preds.extend(logits.argmax(-1).cpu().numpy())
                labels_all.extend(batch["labels"].numpy())
            return f1_score(labels_all, preds, average="macro", zero_division=0)

        dial_f1 = eval_task(self.dial_eval, "dialect")
        sent_f1 = eval_task(self.sent_eval, "sentiment")
        return dial_f1, sent_f1

    def _save(self):
        out = Path(self.cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / "model.pt")
        self.tokenizer.save_pretrained(str(out))
        logger.info("Model saved to %s", out)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Multi-task Arabic NLP trainer")
    parser.add_argument("--base_model",        default="aubmindlab/bert-base-arabertv02-twitter")
    parser.add_argument("--dialect_dataset",   default="CAMeL-Lab/madar")
    parser.add_argument("--sentiment_dataset", default="ramybaly/arsentd_lev")
    parser.add_argument("--output_dir",        default="./models/multitask_v1")
    parser.add_argument("--epochs",            type=int,   default=5)
    parser.add_argument("--batch_size",        type=int,   default=32)
    parser.add_argument("--lr",                type=float, default=2e-5)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    cfg = parse_args()
    trainer = MultiTaskTrainer(cfg)
    trainer.train()