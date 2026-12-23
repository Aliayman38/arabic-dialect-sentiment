"""
Multi-Task Training Script
==========================
Fine-tunes AraBERT jointly on:
  Task A — Dialect Identification  (drelhaj/Arabic-Dialects - full_text)
  Task B — Sentiment Classification (komari6/ajgt_twitter_ar)

Macro-F1 is reported on validation data after each epoch and on held-out test
data once, at the end.
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import ClassLabel, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

DIALECT_LABELS = ['EGY', 'GLF', 'LAV', 'MSA', 'NOR']
SENTIMENT_LABELS = ["positive", "negative"]

DIALECT2ID  = {l: i for i, l in enumerate(DIALECT_LABELS)}
SENTIMENT2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}

class MultiTaskArabicModel(nn.Module):
    def __init__(
        self,
        base_model: str,
        n_dialects: int,
        n_sentiments: int = 2,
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
        task: str = "dialect",
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])

        if task == "dialect":
            return self.dialect_head(cls)
        return self.sentiment_head(cls)


def load_dialect_data(dataset_name: str, tokenizer, max_length: int = 128):
    logger.info("Loading dialect dataset: %s", dataset_name)
    ds = load_dataset(dataset_name, "full_text")

    def tokenise(batch):
        texts = [str(t) for t in batch["sentence"]]
        return tokenizer(
            texts, truncation=True, padding="max_length", max_length=max_length
        )

    def encode_label(batch):
        batch["labels"] = [DIALECT2ID.get(str(l).upper(), 0) for l in batch["dialect"]]
        return batch

    ds = ds.map(tokenise, batched=True)
    ds = ds.map(encode_label, batched=True)
    
    cols_to_keep = ["input_ids", "attention_mask", "labels"]
    cols_to_remove = [c for c in ds["train"].column_names if c not in cols_to_keep]
    ds = ds.remove_columns(cols_to_remove)
    
    ds.set_format(type="torch", columns=cols_to_keep)
    return ds


def ensure_eval_splits(ds, seed: int):
    """Hold out 10% each for test and validation when the dataset lacks them."""
    for name, fraction in (("test", 0.10), ("validation", 1 / 9)):
        if name not in ds:
            parts = ds["train"].train_test_split(
                test_size=fraction, seed=seed, stratify_by_column="labels"
            )
            ds["train"], ds[name] = parts["train"], parts["test"]
    return ds


def load_sentiment_data(dataset_name: str, tokenizer, max_length: int = 128, seed: int = 42):
    logger.info("Loading sentiment dataset: %s", dataset_name)
    ds = load_dataset(dataset_name)

    col_names = ds["train"].column_names
    text_col = "text" if "text" in col_names else col_names[0]
    label_col = "label" if "label" in col_names else col_names[1]

    def tokenise(batch):
        texts = [str(t) for t in batch[text_col]]
        return tokenizer(
            texts, truncation=True, padding="max_length", max_length=max_length
        )

    def encode_label(batch):
        labels = []
        for l in batch[label_col]:
            val = str(l).strip().lower()
            if val in ['positive', 'pos', '1']:
                labels.append(0)
            else:
                labels.append(1)
        batch["labels"] = labels
        return batch

    ds = ds.map(tokenise, batched=True)
    ds = ds.map(encode_label, batched=True)
    ds = ds.cast_column("labels", ClassLabel(names=SENTIMENT_LABELS))
    ds = ensure_eval_splits(ds, seed)
    
    cols_to_keep = ["input_ids", "attention_mask", "labels"]
    cols_to_remove = [c for c in ds["train"].column_names if c not in cols_to_keep]
    ds = ds.remove_columns(cols_to_remove)

    ds.set_format(type="torch", columns=cols_to_keep)
    return ds


@dataclass
class TrainConfig:
    base_model:        str   = "aubmindlab/bert-base-arabertv02-twitter"
    dialect_dataset:   str   = "drelhaj/Arabic-Dialects"
    sentiment_dataset: str   = "komari6/ajgt_twitter_ar"
    output_dir:        str   = "./models/multitask_v2"
    epochs:            int   = 5
    batch_size:        int   = 32
    lr:                float = 2e-5
    max_length:        int   = 128
    warmup_ratio:      float = 0.1
    weight_decay:      float = 0.01
    dialect_weight:    float = 0.5
    seed:              int   = 42


class MultiTaskTrainer:
    def __init__(self, config: TrainConfig):
        self.cfg = config
        torch.manual_seed(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        self.model = MultiTaskArabicModel(
            base_model=config.base_model,
            n_dialects=len(DIALECT_LABELS),
            n_sentiments=len(SENTIMENT_LABELS)
        ).to(self.device)

        dialect_ds   = load_dialect_data(config.dialect_dataset, self.tokenizer, config.max_length)
        sentiment_ds = load_sentiment_data(config.sentiment_dataset, self.tokenizer, config.max_length, config.seed)

        self.dial_train = DataLoader(dialect_ds["train"], batch_size=config.batch_size, shuffle=True)
        self.sent_train = DataLoader(sentiment_ds["train"], batch_size=config.batch_size, shuffle=True)
        self.eval_loaders = {
            split: {
                "dialect": DataLoader(dialect_ds[split], batch_size=config.batch_size),
                "sentiment": DataLoader(sentiment_ds[split], batch_size=config.batch_size),
            }
            for split in ("validation", "test")
        }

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
            dial_f1, sent_f1 = self._evaluate("validation")
            logger.info(
                "Epoch %d/%d  loss=%.4f  dialect_F1=%.4f  sentiment_F1=%.4f",
                epoch, self.cfg.epochs, avg_loss, dial_f1, sent_f1,
            )

        dial_f1, sent_f1 = self._evaluate("test")
        logger.info("Test  dialect_F1=%.4f  sentiment_F1=%.4f", dial_f1, sent_f1)
        self._save()

    @torch.no_grad()
    def _evaluate(self, split: str) -> tuple[float, float]:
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

        dial_f1 = eval_task(self.eval_loaders[split]["dialect"], "dialect")
        sent_f1 = eval_task(self.eval_loaders[split]["sentiment"], "sentiment")
        return dial_f1, sent_f1

    def _save(self):
        out = Path(self.cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / "model.pt")
        self.tokenizer.save_pretrained(str(out))
        logger.info("Model saved to %s", out)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Multi-task Arabic NLP trainer")
    parser.add_argument("--base_model",        default="aubmindlab/bert-base-arabertv02-twitter")
    parser.add_argument("--dialect_dataset",   default="drelhaj/Arabic-Dialects")
    parser.add_argument("--sentiment_dataset", default="komari6/ajgt_twitter_ar")
    parser.add_argument("--output_dir",        default="./models/multitask_v2")
    parser.add_argument("--epochs",            type=int,   default=5)
    parser.add_argument("--batch_size",        type=int,   default=32)
    parser.add_argument("--lr",                type=float, default=2e-5)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    cfg = parse_args()
    trainer = MultiTaskTrainer(cfg)
    trainer.train()
