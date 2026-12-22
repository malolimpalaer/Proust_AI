print("Construction de proust_master.txt...")

files = [
    "proust_personality.txt",
    "proust_chat.txt",
    "proust_books.txt"
]

master_text = ""

for file in files:

    print(f"Ajout de {file}")

    with open(file, "r", encoding="utf-8") as f:
        content = f.read()

        master_text += "\n\n"
        master_text += "=" * 50
        master_text += "\n"
        master_text += file
        master_text += "\n"
        master_text += "=" * 50
        master_text += "\n\n"

        master_text += content

with open(
    "proust_master.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(master_text)

print("\n✅ proust_master.txt créé avec succès")
print(f"Taille : {len(master_text):,} caractères")