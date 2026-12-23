"""
Runs the real training loop on a tiny random model and synthetic data.
No downloads and no GPU needed.
"""

import pytest
import torch
from datasets import ClassLabel, Dataset, DatasetDict
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from training import train as training

WORDS = ["زين", "كويس", "منيح", "سيء", "وايد", "ده", "هيك", "بزاف"]


def _dialect_split(repeat):
    labels = training.DIALECT_LABELS * repeat
    return Dataset.from_dict({
        "sentence": [WORDS[training.DIALECT2ID[l]] for l in labels],
        "dialect": labels,
    })


def _fake_load_dataset(name, *args, **kwargs):
    if name == "dialects":
        return DatasetDict(
            train=_dialect_split(8), validation=_dialect_split(2), test=_dialect_split(2)
        )
    labels = [0, 1] * 50  # like AJGT: 0 = Negative, 1 = Positive, train split only
    texts = [f"{'منيح' if l else 'سيء'} {i}" for i, l in enumerate(labels)]
    ds = Dataset.from_dict({"text": texts, "label": labels})
    return DatasetDict(train=ds.cast_column("label", ClassLabel(names=["Negative", "Positive"])))


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "load_dataset", _fake_load_dataset)
    path = tmp_path / "base"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + WORDS + [str(i) for i in range(100)]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]",
    ).save_pretrained(path)
    BertModel(BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=64,
    )).save_pretrained(path)
    return str(path)


def _config(base, out, **overrides):
    return training.TrainConfig(
        base_model=base, dialect_dataset="dialects", sentiment_dataset="sentiment",
        output_dir=str(out), batch_size=8, max_length=8, **overrides,
    )


def test_sentiment_splits_are_separate_and_labels_correct(tiny_model):
    tokenizer = training.AutoTokenizer.from_pretrained(tiny_model)
    ds = training.load_sentiment_data("sentiment", tokenizer, max_length=8)
    assert {k: len(v) for k, v in ds.items()} == {"train": 80, "validation": 10, "test": 10}

    rows = {k: {tuple(r.tolist()) for r in v["input_ids"]} for k, v in ds.items()}
    assert not rows["train"] & rows["test"]
    assert not rows["train"] & rows["validation"]
    assert not rows["validation"] & rows["test"]

    good = tokenizer.convert_tokens_to_ids("منيح")
    for row in ds["test"]:
        expected = "positive" if good in row["input_ids"].tolist() else "negative"
        assert training.SENTIMENT_LABELS[int(row["labels"])] == expected


def test_training_learns_and_saves_a_loadable_model(tiny_model, tmp_path):
    out = tmp_path / "out"
    trainer = training.MultiTaskTrainer(_config(tiny_model, out, epochs=6, lr=5e-3))
    trainer.train()

    dialect_f1, sentiment_f1 = trainer._evaluate("test")
    assert dialect_f1 > 0.9
    assert sentiment_f1 > 0.9

    reloaded = training.MultiTaskArabicModel(tiny_model, n_dialects=5, n_sentiments=2)
    reloaded.load_state_dict(torch.load(out / "model.pt"))
    assert (out / "tokenizer_config.json").exists()
