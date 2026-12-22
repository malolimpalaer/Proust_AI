import gradio as gr
from unsloth import FastLanguageModel

MODEL_PATH = r"C:\Proust_AI\proust_lora"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=2048,
    load_in_4bit=True,
)

FastLanguageModel.for_inference(model)


def chat(message, history):

    messages = []

    for user, assistant in history:
        messages.append(
            {"role": "user", "content": user}
        )
        messages.append(
            {"role": "assistant", "content": assistant}
        )

    messages.append(
        {"role": "user", "content": message}
    )

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    prompt_length = inputs.shape[1]

    response_tokens = outputs[0][prompt_length:]

    response = tokenizer.decode(
        response_tokens,
        skip_special_tokens=True,
    )

    return response.strip()


demo = gr.ChatInterface(
    fn=chat,
    title="Marcel Proust",
    description="Discutez avec Marcel Proust",
)

demo.launch(
    server_name="127.0.0.1",
    server_port=7860,
    share=False,
)