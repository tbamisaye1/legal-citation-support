"""
 Prepare CaseFacts for DistilBERT training (v0 baseline).

What this file does so far:
  Load CaseFacts, build one input string per row, map labels to ints.
  We are NOT loading DistilBERT yet. That is Block 2–4.

v0 input = claim + case names + overruling field.
NOT full opinion text. v1 adds retrieved passages.
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
# ---------------------------------------------------------------------------
# Label maps
# The model / loss need integer class ids, not the strings "Supported" etc.
# These must match the dataset exactly (capital letters matter).
# ---------------------------------------------------------------------------
label2id = {
    "Supported": 0,
    "Refuted": 1,
    "Overruled": 2,
}

# Reverse map: after prediction we turn 0/1/2 back into words for humans.
id2label = {v: k for k, v in label2id.items()}


def build_input_text(example):
    """
    Turn one CaseFacts row into a single string for the tokenizer later.

    CaseFacts has no full opinion passage, so we use:
      claim + case_name list + overruling_case
    """
    claim = example["claim"]

    # case_name is a list like ["Turner v. Murray"]; join into one string.
    cases = ", ".join(example["case_name"])

    # overruling_case is often None; write "none" so the text is consistent.
    if example["overruling_case"] is None:
        overruling = "none"
    else:
        overruling = str(example["overruling_case"])

    return f"""Claim: {claim}
Cases: {cases}
Overruling: {overruling}"""


def add_text_and_labels(example):
    """
    We call this func once per row by dataset.map(...).

    Hugging Face Trainer needs  a column named "labels" 
    as the integer target for classification.
    We also add "text" for the tokenizer.
    """
    return {
        "text": build_input_text(example),
        "labels": label2id[example["label"]],
    }


# ---------------------------------------------------------------------------
# Load + map
# First run downloads; later runs use cache (faster).
# .map applies add_text_and_labels to every row in every split (train + test).
# ---------------------------------------------------------------------------
print("Loading CaseFacts...")
ds = load_dataset("IDIRLab/casefacts")

print("Adding text + labels columns...")
ds = ds.map(add_text_and_labels) #add the text and label to each row

train = ds["train"]
test = ds["test"]

print("Train size:", len(train))
print("Test size:", len(test))
print("Columns:", train.column_names)

print("\n--- sample (train[0]) ---")
print("text:\n", train[0]["text"][:500])
print("labels:", train[0]["labels"], "→", id2label[train[0]["labels"]])


# ---------------------------------------------------------------------------
#  Tokenizer
# Converts each "text" string into input_ids + attention_mask.
# Must use the SAME tokenizer family as the model (distilbert-base-uncased).
# ---------------------------------------------------------------------------

MODEL_NAME = "distilbert-base-uncased"

print("\nLoading tokenizer:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_batch(batch):
    """
    .map can pass a batch (list of texts) when batched=True (faster).

    truncation=True: cut texts longer than max_length
    padding=False: pad later in the Trainer data collator (standard)
    max_length=256: CaseFacts strings are short; 256 is plenty for v0
    """
    return tokenizer(
        batch["text"],
        truncation=True,
        padding=False,
        max_length=256,
    )


print("Tokenizing train + test...")
# remove_columns: drop raw fields the model won't use in the forward pass.
# Keep only token columns + labels (Trainer needs labels).
cols_to_remove = [c for c in train.column_names if c not in ("labels",)]
# Actually we want to remove text/claim/etc but KEEP labels.
# Safer explicit list:
cols_to_remove = ["claim", "case_name", "overruling_case", "label", "text"]

tokenized = ds.map(tokenize_batch, batched=True, remove_columns=cols_to_remove)

train_tok = tokenized["train"]
test_tok = tokenized["test"]

print("Tokenized columns:", train_tok.column_names)
print("\n--- sample tokens (train[0]) ---")
print("labels:", train_tok[0]["labels"])
print("input_ids (first 20):", train_tok[0]["input_ids"][:20])
print("attention_mask (first 20):", train_tok[0]["attention_mask"][:20])
print("num tokens:", len(train_tok[0]["input_ids"]))

# Optional: decode back to text so you see tokenization is reversible-ish
print("\nDecoded back:\n", tokenizer.decode(train_tok[0]["input_ids"]))



# ---------------------------------------------------------------------------
# Model
# DistilBERT encoder + a new linear classification head with 3 outputs.
# Pretrained English weights load from HF; the head starts mostly random.
# ---------------------------------------------------------------------------

print("\nLoading model:", MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=id2label,
    label2id=label2id,
)

print(model)
print("Num parameters:", sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------
# Train + evaluate model
# Trainer runs: batch → forward → cross-entropy → AdamW update → repeat.
# DataCollatorWithPadding pads each batch (you left padding=False at tokenize time).
# ---------------------------------------------------------------------------

# Pads shorter sequences in a batch up to that batch's max length.
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


def compute_metrics(eval_pred):
    """
    Trainer passes (logits, label_ids).
    logits shape: (n_examples, 3) - raw scores before softmax.
     take argmax = predicted class, then score vs true labels.
    macro-F1 = average F1 per class (this is a more accurate reading of accuracy given/when  Overruled is rarer that the other two labels).
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1) #take argmax across the last dimension fo the logits tensor (the labels dimension (colums) because rows are attribeuted to each row)
    # returns index of index wiht highest value,we do softmax later for training, but dont need it here for evaluation, hust need oo see the right/wrong labels for accuracy and f1 score
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


# Hyperparams: small + safe for my laptop fine-tune.
# output_dir: where checkpoints go (gitignored under artifacts/ if you prefer).
training_args = TrainingArguments(
    output_dir="artifacts/casefacts-distilbert-v0",
    learning_rate=2e-5,          # typical fine-tune LR (AdamW inside Trainer)
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,          # raise later if needed
    weight_decay=0.01,           # AdamW regularization
    eval_strategy="epoch",       # run test metrics after each epoch
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_steps=50,
    report_to="none",            
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=test_tok,
    processing_class=tokenizer,  # newer HF name; if error, use tokenizer=tokenizer
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("\nStarting training (v0 baseline)...")
train_result = trainer.train()
print("Train done:", train_result.metrics)

print("\nEvaluating on test...")
eval_result = trainer.evaluate()
print("Test metrics:", eval_result)

# Save final model + tokenizer for later demo / v1 comparison
trainer.save_model("artifacts/casefacts-distilbert-v0/best")
tokenizer.save_pretrained("artifacts/casefacts-distilbert-v0/best")
print("Saved model to artifacts/casefacts-distilbert-v0/best")