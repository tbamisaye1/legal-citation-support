"""
Session A: explore CaseFacts.

Look at raw shape (splits, columns, one example) before training.
Don't fine-tune on data you haven't inspected.
"""

# Hugging Face Datasets: download (or cache) a public dataset by name.
# Avoids hand-scraping court PDFs.
from datasets import load_dataset

# CaseFacts: short legal claims paired with SCOTUS-related case info.
# Labels: Supported / Refuted / Overruled.
print("Downloading/loading CaseFacts (first run may take a minute)...")
ds = load_dataset("IDIRLab/casefacts")

# DatasetDict usually has named splits like train and test.
print(ds)
print("\nSplits:", list(ds.keys()))

# Prefer train if it exists; else first available split.
split_name = "train" if "train" in ds else list(ds.keys())[0]
split = ds[split_name]

print("\nColumns:", split.column_names)
print("Num rows:", len(split))

print("\n--- first example ---")
ex = split[0]
for k, v in ex.items():
    text = str(v)
    # Truncate long fields so the terminal stays readable.
    if len(text) > 300:
        text = text[:300] + "..."
    print(f"{k}: {text}")
