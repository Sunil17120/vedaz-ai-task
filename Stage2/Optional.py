'''Optional: Fine-Tuning with LoRA
We will now prepare a lightweight fine-tuning script using SmolLM-135M. This uses Parameter-Efficient Fine-Tuning (PEFT) to adapt the model to the Vedaz persona.'''
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

def fine_tune_model(train_file):
    model_id = "HuggingFaceTB/SmolLM-135M" # Lightweight model suitable for Colab
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="auto",
        torch_dtype=torch.bfloat16
    )

    lora_config = LoraConfig(
        r=8, 
        lora_alpha=16, 
        target_modules=["q_proj", "v_proj"], 
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)

    dataset = load_dataset("json", data_files=train_file, split="train")

    def format_chat_template(example):
        messages = example["messages"]
        prompt = ""
        for msg in messages:
            prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        return {"text": prompt}

    dataset = dataset.map(format_chat_template)

    training_args = TrainingArguments(
        output_dir="./vedaz-astrologer-lora",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        logging_steps=10,
        max_steps=100, 
        save_strategy="no",
        fp16=True if torch.cuda.is_available() else False
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=512,
        args=training_args,
    )

    print("Starting Fine-tuning...")
    trainer.train()
    
    # Save the adapter
    trainer.model.save_pretrained("vedaz_final_adapter")
    print("Fine-tuning complete. Adapter saved to 'vedaz_final_adapter'.")

# Execute Fine-tuning
# fine_tune_model("train.jsonl")