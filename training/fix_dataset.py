import json

INPUT = "proust_final_train.jsonl"
OUTPUT = "proust_final_train_fixed.jsonl"

with open(INPUT, "r", encoding="utf-8") as fin, \
     open(OUTPUT, "w", encoding="utf-8") as fout:

    for line in fin:
        row = json.loads(line)

        msgs = row["messages"]

        if len(msgs) >= 3 and msgs[0]["role"] == "system":

            system_prompt = msgs[0]["content"]

            msgs[1]["content"] = (
                system_prompt +
                "\n\n" +
                msgs[1]["content"]
            )

            msgs = msgs[1:]

        fout.write(
            json.dumps(
                {"messages": msgs},
                ensure_ascii=False
            ) + "\n"
        )

print("Dataset corrigé.")