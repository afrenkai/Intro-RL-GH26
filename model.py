from unsloth import FastVisionModel
import torch

def setup_model(model: str) -> tuple:
    model, tokenizer = FastVisionModel.from_pretrained(
        "unsloth/gemma-3-4b-it",
        load_in_4bit = True, # Use 4bit to reduce memory use. False for 16bit LoRA.
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for long context
    )
    
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers     = False, # False if not finetuning vision layers
        finetune_language_layers   = True, # False if not finetuning language layers
        finetune_attention_modules = True, # False if not finetuning attention layers
        finetune_mlp_modules       = True, # False if not finetuning MLP layers

        r = 16,           # The larger, the higher the accuracy, but might overfit
        lora_alpha = 16,  # Recommended alpha == r at least
        lora_dropout = 0,
        bias = "none",
        random_state = 3407,
        use_rslora = False,  # unsloth supports rank stabilized LoRA
        loftq_config = None, # And LoftQ
        use_gradient_checkpointing = "unsloth" 
        # target_modules = "all-linear", # Optional now! Can specify a list if needed
    )

    return model, tokenizer


