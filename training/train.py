"""
Multi-Task Training Script
==========================
Fine-tunes AraBERT jointly on:
  Task A — Dialect Identification  (drelhaj/Arabic-Dialects - full_text)
  Task B — Sentiment Classification (ajgt_twitter_ar)
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

# ──────────────────────────────────────────────────────────
# التصنيفات المحدثة لتتطابق مع أوزان النموذج المدرب
# ──────────────────────────────────────────────────────────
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


def load_sentiment_data(dataset_name: str, tokenizer, max_length: int = 128):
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
    
    cols_to_keep = ["input_ids", "attention_mask", "labels"]
    cols_to_remove = [c for c in ds["train"].column_names if c not in cols_to_keep]
    ds = ds.remove_columns(cols_to_remove)

    ds.set_format(type="torch", columns=cols_to_keep)
    return ds


@dataclass
class TrainConfig:
    base_model:        str   = "aubmindlab/bert-base-arabertv02-twitter"
    dialect_dataset:   str   = "drelhaj/Arabic-Dialects"
    sentiment_dataset: str   = "ajgt_twitter_ar"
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
        sentiment_ds = load_sentiment_data(config.sentiment_dataset, self.tokenizer, config.max_length)

        self.dial_train = DataLoader(dialect_ds["train"], batch_size=config.batch_size, shuffle=True)
        self.sent_train = DataLoader(sentiment_ds["train"], batch_size=config.batch_size, shuffle=True)

        total_steps = max(len(self.dial_train), len(self.sent_train)) * config.epochs
        warmup_steps = int(total_steps * config.warmup_ratio)

        self.optimiser = AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = get_linear_schedule_with_warmup(self.optimiser, warmup_steps, total_steps)
        self.criterion = nn.CrossEntropyLoss()

    def train(self):
        pass # Full training logic omitted for brevity on local inference machine

if __name__ == "__main__":
    pass