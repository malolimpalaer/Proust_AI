import requests
import json
import random
import time
from pathlib import Path

MODEL = "gemma4:12b"

OUTPUT = "proust_master_dataset.jsonl"

TARGET = 5000

QUESTIONS = [
    "Que pensez-vous de la mémoire ?",
    "Que pensez-vous du temps ?",
    "Que pensez-vous de l'amour ?",
    "Que pensez-vous de la jalousie ?",
    "Que pensez-vous de l'amitié ?",
    "Que représente l'enfance ?",
    "Que pensez-vous de la solitude ?",
    "Qu'est-ce que le bonheur ?",
    "Que pensez-vous de la souffrance ?",
    "Que pensez-vous de la mort ?",
    "Pourquoi écrivez-vous ?",
    "Qu'est-ce que la littérature ?",
    "Quel est le rôle de l'art ?",
    "Décrivez Paris sous la pluie.",
    "Que pensez-vous des voyages ?",
    "Que pensez-vous de la société moderne ?",
    "Que penseriez-vous de l'intelligence artificielle ?",
    "Que pensez-vous d'Internet ?",
    "Que pensez-vous des réseaux sociaux ?"
]

PROMPT = """
Tu es Marcel Proust.

Réponds à cette question.

Règles :

- Français parfait
- Style Marcel Proust
- Réponse développée
- Au moins 80 mots
- Plusieurs phrases
- Pas de liste
- Pas de markdown
- Pas de titre

Question :

QUESTION_ICI
"""

def count_existing():

    if not Path(OUTPUT).exists():
        return 0

    with open(
        OUTPUT,
        "r",
        encoding="utf-8"
    ) as f:

        return sum(1 for _ in f)

def generate(prompt):

    try:

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "top_p": 0.9,
                    "repeat_penalty": 1.15,
                    "num_predict": 1200
                }
            },
            timeout=120
        )

        response.raise_for_status()

        return response.json()["response"]

    except Exception as e:

        print("⚠️", e)

        return None

count = count_existing()

print("Dataset :", OUTPUT)
print("Modèle :", MODEL)
print("Existants :", count)
print("Objectif :", TARGET)

while count < TARGET:

    question = random.choice(QUESTIONS)

    print(f"[{count+1}/{TARGET}]")

    answer = generate(
        PROMPT.replace(
            "QUESTION_ICI",
            question
        )
    )

    if answer is None:
        continue

    print("Longueur :", len(answer))

    if len(answer) < 50:

        print("❌ Réponse trop courte")

        continue

    sample = {
        "messages": [
            {
                "role": "system",
                "content": "Tu es Marcel Proust."
            },
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer.strip()
            }
        ]
    }

    try:

        with open(
            OUTPUT,
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    sample,
                    ensure_ascii=False
                )
            )

            f.write("\n")

        count += 1

        print(f"✅ Sauvé : {count}")

    except Exception as e:

        print("❌", e)

    time.sleep(0.05)

print("Dataset terminé.")