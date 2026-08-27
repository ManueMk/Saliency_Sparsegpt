import os
import argparse
import torch
import wandb
import csv
from datetime import datetime
from transformers import OPTForCausalLM
from data_loader import get_wikitext2
from pruning import SparseGPTOPT

def save_to_csv(data, filename="results.csv"):
    file_exists = os.path.isfile(filename)
    with open(filename, mode='a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)

def evaluate_ppl(model, testenc, device):
    model.eval()
    model.to(device)
    input_ids = testenc.input_ids.to(device)
    nsamples = input_ids.numel() // 2048
    nlls = []
    with torch.no_grad():
        for i in range(nsamples):
            batch = input_ids[:, (i * 2048):((i + 1) * 2048)]
            outputs = model(batch)
            lm_logits = outputs.logits
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = batch[:, 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            nlls.append(loss.float() * 2048)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * 2048))
    return ppl.item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="facebook/opt-1.3b")
    parser.add_argument('--sparsity', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, default=0.5)
    args = parser.parse_args()

    wandb.init(config=args)
    config = wandb.config

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = OPTForCausalLM.from_pretrained(config.model, torch_dtype=torch.float16, low_cpu_mem_usage=True).to(DEVICE)
    trainloader, testenc, _ = get_wikitext2(config.model, nsamples=128)

    base_ppl = evaluate_ppl(model, testenc, DEVICE)
    
    pruner = SparseGPTOPT(model, sparsity=config.sparsity)
    pruner.run_pruning(trainloader, alpha=config.alpha)
    
    model.to(DEVICE)
    pruned_ppl = evaluate_ppl(model, testenc, DEVICE)

    # Logging to WandB
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": config.model,
        "sparsity": config.sparsity,
        "alpha": config.alpha,
        "baseline_ppl": base_ppl,
        "pruned_ppl": pruned_ppl,
        "ppl_increase": pruned_ppl - base_ppl
    }
    wandb.log(results)
    
    # Save to CSV
    save_to_csv(results, filename="pruning_results_opt.csv")
    
    wandb.finish()