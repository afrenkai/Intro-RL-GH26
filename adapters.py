from transformers import TextStreamer
from unsloth import FastVisionModel


def save_model(model, tokenizer, local: bool) -> None:
    if local:
        model_name = "lora_model"
        model.save_pretrained()  # Local saving
        tokenizer.save_pretrained("lora_model")
    else:
        model.push_to_hub("your_name/lora_gemma", token = "...") # Online saving, should be using an env var for this btw
        processor.push_to_hub("your_name/lora_gemma", token = "...") # Online saving , should be using an env var for this btw
    return model_name

def save_gguf(model_name: str, local:bool): 
    model, processor = FastVisionModel.from_pretrained(
        model_name= model_name,  # YOUR MODEL YOU USED FOR TRAINING
        load_in_4bit=True,  # Set to False for 16bit LoRA
    )
    FastVisionModel.for_inference(model)  # Enable for inference!

    sample = dataset[1]
    image = sample["decoded_image"].convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"{sample["question"]}, provide your reasoning between {REASONING_START} and {REASONING_END} "
                        f"and then your final answer between {SOLUTION_START} and (put a float here) {SOLUTION_END}"
                    )
                },
                {
                    "type": "image",
                },
            ],
        },
    ]

    input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    inputs = tokenizer(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")

    text_streamer = TextStreamer(tokenizer, skip_prompt=True)
    result = model.generate(**inputs, streamer = text_streamer, max_new_tokens = 128,
                            use_cache=True, temperature = 1.0, top_p = 0.95, top_k = 64)

    if local:
        model.save_pretrained_merged("unsloth_finetune", tokenizer,)

    else:
        model.push_to_hub_merged("YOUR_USERNAME/unsloth_finetune", tokenizer, token = "PUT_HERE")
