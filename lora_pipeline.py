import pandas as pds
import torch
import transformers
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

## prepare templates
def format_prompt(sample):
    instruction = sample["instruction"]
    context = sample["context"]
    response = sample["response"]

    if context:
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}

### Input:
{context}

### Response:
{response}"""
    else:
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
{instruction}

### Response:
{response}"""

    return {"text": prompt + "<|end_of_text|>"}


## prepare datasets
def prepare_datasets(samples, tokenizer):
    prompts = []
    for i in range(len(samples["instruction"])):
        sample = {
            "instruction": samples["instruction"][i],
            "context": samples["context"][i],
            "response": samples["response"][i]
        }
        prompts.append(format_prompt(sample))
    
    tokenized_batch = tokenizer(prompts, padding="max_length", truncation=True, max_length=512)
    tokenized_batch["labels"] = tokenized_batch["input_ids"][:]

    return tokenized_batch



def main():
    dataset_path = "/home/shj/llm_project/llm_lora/databricks-dolly-15k"
    model_path = "/home/shj/llm_project/model/Qwen2.5-0.5B"
    model_saved_path="./results/demo"
    adapter_saved_path="./results/demo/adapter"


    ## 1. load datasets
    dolly_datasets = load_dataset(dataset_path, split="train")
    print(dolly_datasets)

    ## 2. load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ## 3. format, tokenizer batch dataset
    tokenized_dataset = dolly_datasets.map(
        prepare_datasets,
        batched=True,
        batch_size=1000
    )


    ## 4. load model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto"
    )
    model.gradient_checkpointing_enable()


    ## 5. config lora
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    peft_model = get_peft_model(model, lora_config)

    ## 6. config train arguments
    training_args = TrainingArguments(
        # basic
        output_dir=model_saved_path,
        num_train_epochs=1,
        per_device_train_batch_size=4,

        # optim learning rate
        optim="adamw_torch",
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,

        # 显存优化
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,

        # 日志与保存
        logging_steps=50,
        save_strategy="steps",
        save_steps=200,

        # 混合精度
        bf16=True, 
    )

    # 7. 实例化trainer
    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )

    # 8 train
    torch.cuda.empty_cache()
    trainer.train()

    # 9 save
    peft_model.save_pretrained(adapter_saved_path)

