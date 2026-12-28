"""
03_train_roberta.py

Fine-tune the support strategy classifier (SSP-BERT) on the full ESConv dataset with a RoBERTa-large backbone, inverse-frequency class weighting, up to five epochs, and model selection by validation macro-F1.
"""

import json
import numpy as np
import torch
from pathlib import Path
from collections import Counter
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch.nn as nn

DATA_DIR = Path("../data")
OUTPUT_DIR = Path("../outputs")
MODEL_NAME = "roberta-large"

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

train_data = load_json(DATA_DIR / "train.json")
valid_data = load_json(DATA_DIR / "valid.json")
test_data = load_json(DATA_DIR / "test.json")

strategies = sorted(set(d["strategy"] for d in train_data))
label2id = {s: i for i, s in enumerate(strategies)}
id2label = {i: s for s, i in label2id.items()}
print(f"Label set: {label2id}")

train_labels = [label2id[d["strategy"]] for d in train_data]
label_counts = Counter(train_labels)
total = len(train_labels)
num_classes = len(strategies)

class_weights = torch.tensor(
    [total / (num_classes * label_counts[i]) for i in range(num_classes)],
    dtype=torch.float
)
print(f"Class weights: {class_weights}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class StrategyDataset(Dataset):
    def __init__(self, data, tokenizer, label2id, max_length=128):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.label2id[item["strategy"]], dtype=torch.long),
        }

train_dataset = StrategyDataset(train_data, tokenizer, label2id)
valid_dataset = StrategyDataset(valid_data, tokenizer, label2id)
test_dataset = StrategyDataset(test_data, tokenizer, label2id)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_classes,
    id2label=id2label,
    label2id=label2id,
)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        loss_fct = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "macro_f1": f1,
        "macro_precision": precision,
        "macro_recall": recall,
    }

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR / "checkpoints"),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    weight_decay=0.01,
    max_grad_norm=1.0,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    logging_steps=50,
    save_total_limit=2,
    report_to="none",
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    compute_metrics=compute_metrics,
)

print("\nTraining...")
trainer.train()

print("\nEvaluating on the test set...")
test_results = trainer.predict(test_dataset)
test_preds = np.argmax(test_results.predictions, axis=1)
test_labels = test_results.label_ids

print("\n=== Overall test set metrics ===")
print(f"Accuracy: {accuracy_score(test_labels, test_preds):.4f}")

precision, recall, f1, support = precision_recall_fscore_support(
    test_labels, test_preds, average=None, zero_division=0
)

print("\n=== Metrics by class ===")
print(f"{'Strategy':<35}{'Precision':<12}{'Recall':<12}{'F1':<12}{'N':<8}")
for i in range(num_classes):
    print(f"{id2label[i]:<35}{precision[i]:<12.3f}{recall[i]:<12.3f}{f1[i]:<12.3f}{support[i]:<8}")

cm = confusion_matrix(test_labels, test_preds)
print("\n=== Confusion matrix ===")
print("rows = true labels, columns = predicted labels")
header = "".join([f"{id2label[i][:8]:<10}" for i in range(num_classes)])
print(f"{'':35}{header}")
for i in range(num_classes):
    row = "".join([f"{cm[i][j]:<10}" for j in range(num_classes)])
    print(f"{id2label[i]:<35}{row}")

model.save_pretrained(OUTPUT_DIR / "final_model")
tokenizer.save_pretrained(OUTPUT_DIR / "final_model")
print(f"\nModel saved to: {OUTPUT_DIR / 'final_model'}")

results_summary = {
    "accuracy": float(accuracy_score(test_labels, test_preds)),
    "per_class": {
        id2label[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(num_classes)
    },
    "confusion_matrix": cm.tolist(),
    "label2id": label2id,
}
with open(OUTPUT_DIR / "test_results.json", "w") as f:
    json.dump(results_summary, f, indent=2)
print(f"Test results saved to: {OUTPUT_DIR / 'test_results.json'}")