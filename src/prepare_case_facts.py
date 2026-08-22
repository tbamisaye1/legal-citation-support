from datasets import load_dataset
from collections import Counter


ds = load_dataset("IDIRLab/casefacts")
train = ds["train"]
print(f"Loaded train rows: {len(train)}")
counts = Counter(train["label"])
print(f"Label counts: {counts}")


# Model Needs numbers not strings
label2id = {
    "Supported": 0,
    "Refuted": 1,
    "Overruled": 2,
}
# Need to convert back to strings for the model
# dict comprehension to invert the mapping, .items() returns a list of tuples (key, value) pairs
id2label = {v: k for k, v in label2id.items()}

def build_input_text(example):
    """
    Turn one CaseFacts row into a single string for the tokenizer.
    CaseFacts has no full opinion text, so we use claim + case names.
    """
    claim = example["claim"]
    cases = ", ".join(example["case_name"])
    if example["overruling_case"] is None:
        overruling = "none"
    else:
        overruling = str(example["overruling_case"])

    # Combine into one string. Triple quotes let you keep line breaks.
    return f"""Claim: {claim} Cases: {cases} Overruling: {overruling}"""


# Smoke test: build text for the first training row and print it
print("--- sample input text ---")
print(build_input_text(train[0]))


print("\n--- first 5 prepared examples ---")
for i in range(5):
    row = train[i]
    text = build_input_text(row)
    label_str = row["label"]
    label_id = label2id[label_str]
    print(f"\nExample {i}")
    print(text[:400])  # truncate if long
    print("label:", label_str, "→", label_id)