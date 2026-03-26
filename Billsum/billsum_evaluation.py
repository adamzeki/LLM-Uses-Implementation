from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from tqdm import tqdm
import evaluate
import numpy as np
import os
from pathlib import Path
from datetime import datetime

test_samples = 40
model_name = "unsloth/llama-3.1-8b-bnb-4bit"

rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")

temp_dir = os.environ.get('TMPDIR')
adapter_path = os.path.join(temp_dir, "llama-billsum-unsloth-adapter")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name, # Must be the same base used in training
    max_seq_length = 4096,
    load_in_4bit = True,
)

model = FastLanguageModel.for_inference(model)
model.load_adapter(adapter_path) 

print("Successfully loaded model and adapters.")

dataset = load_dataset("billsum", split="ca_test")
test_data = dataset.select(range(test_samples))

def calculate_ppl(model, tokenizer, dataset):
    nlls = []
    print("Calculating Perplexity...")
    for example in tqdm(dataset):
        text = f"### Instruction:\nSummarize the following legal bill:\n{example['text']}\n\n### Summary:\n{example['summary']}"
        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
        
        with torch.no_grad():
            outputs = model(**encodings, labels=encodings["input_ids"])
            nlls.append(outputs.loss)
            
    return torch.exp(torch.stack(nlls).mean()).item()

predictions = []
references = []

print(f"Generating summaries for {test_samples} samples...")
for item in tqdm(test_data):
    prompt = f"### Instruction:\nSummarize the following legal bill:\n{item['text']}\n\n### Summary:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=128, temperature=0.1)
    
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    summary = full_text.split("### Summary:\n")[-1].strip()
    
    predictions.append(summary)
    references.append(item["summary"])

ppl_score = calculate_ppl(model, tokenizer, test_data)
rouge_results = rouge.compute(predictions=predictions, references=references)
bert_results = bertscore.compute(predictions=predictions, references=references, lang="en", model_type="distilbert-base-uncased")

now = datetime.now()
timestamp = now.strftime("%y_%m_%d_%H_%M")
filename = f"{model_name}_{timestamp}.txt"
output_file = temp_dir / filename

with open(output_file, 'w') as f:
    f.write("FINAL EVALUATION REPORT")
    f.write("="*30)
    f.write(f"Perplexity: {ppl_score:.4f}")
    f.write(f"ROUGE-1:    {rouge_results['rouge1']:.4f}")
    f.write(f"ROUGE-2:    {rouge_results['rouge2']:.4f}")
    f.write(f"ROUGE-L:    {rouge_results['rougeL']:.4f}")
    f.write(f"BERTScore:  {np.mean(bert_results['f1']):.4f}")
    f.write("="*30)

print("\n" + "="*30)
print("FINAL EVALUATION REPORT")
print("="*30)
print(f"Perplexity: {ppl_score:.4f}")
print(f"ROUGE-1:    {rouge_results['rouge1']:.4f}")
print(f"ROUGE-2:    {rouge_results['rouge2']:.4f}")
print(f"ROUGE-L:    {rouge_results['rougeL']:.4f}")
print(f"BERTScore:  {np.mean(bert_results['f1']):.4f}")
print("="*30)