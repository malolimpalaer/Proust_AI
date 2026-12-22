files = [
    "train.jsonl",
    "proust_books.jsonl"
]

with open("proust_final_train.jsonl", "w", encoding="utf-8") as out:

    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            out.writelines(f.readlines())

print("Dataset fusionné créé.")