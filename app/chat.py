from unsloth import FastLanguageModel
import torch
import warnings

warnings.filterwarnings("ignore")

MODEL_PATH = "proust-model-v4"

print("=" * 50)
print("MODELE CHARGE :", MODEL_PATH)
print("=" * 50)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=2048,
    load_in_4bit=True,
)

FastLanguageModel.for_inference(model)

history = []

print("\n=== PROUST AI V4 ===")
print("Tape 'exit' pour quitter.\n")

while True:

    user_message = input("Vous : ").strip()

    if user_message.lower() in ["exit", "quit"]:
        break

    history.append({
        "role": "user",
        "content": user_message
    })

    inputs = tokenizer.apply_chat_template(
        history,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=150,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    prompt_length = inputs.shape[1]

    response_tokens = outputs[0][prompt_length:]

    response = tokenizer.decode(
        response_tokens,
        skip_special_tokens=True,
    ).strip()

    response = response.replace("<start_of_turn>", "")
    response = response.replace("<end_of_turn>", "")
    response = response.replace("model", "")
    response = response.strip()

    print(f"\nProust : {response}\n")

    history.append({
        "role": "assistant",
        "content": response
    })