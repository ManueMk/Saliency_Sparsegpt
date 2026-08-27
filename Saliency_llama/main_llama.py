import os
import argparse
import torch
import wandb
import csv
from datetime import datetime
from transformers import LlamaForCausalLM
from data_loader import get_wikitext2
from llama_large import SparseGPTLlamaLarge
from transformers import LlamaForCausalLM, AutoTokenizer
from accelerate import init_empty_weights, load_checkpoint_and_dispatch



def save_to_csv(data, filename="pruning_results_llama_large.csv"):
    file_exists = os.path.isfile(filename)
    with open(filename, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(data)


def evaluate_ppl(model, testenc, device):
    print("Evaluating Perplexity...")
    model.eval()
    testenc = testenc.input_ids.to(device)
    nsamples = testenc.numel() // 2048

    nlls = []
    with torch.no_grad():
        for i in range(nsamples):
            batch = testenc[:, (i * 2048):((i + 1) * 2048)]
            lm_logits = model(batch).logits
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = batch[:, 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            neg_log_likelihood = loss.float() * 2048
            nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * 2048))
    return ppl.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="NousResearch/Llama-2-13b-hf")
    parser.add_argument('--sparsity', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, default=0.5)
    args = parser.parse_args()

    wandb.init(project="llm-saliency-pruning", config=vars(args))

    alpha = args.alpha
    sparsity = args.sparsity

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n--- Running Saliency-LLaMA (Alpha={alpha}, Sparsity={sparsity}) ---")

    model = LlamaForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_cache=False,
        local_files_only=True
    ).to(DEVICE)

    trainloader, testenc, _ = get_wikitext2(args.model, nsamples=128)

    base_ppl = evaluate_ppl(model, testenc, DEVICE)
    print(f"Baseline Perplexity: {base_ppl:.2f}")

    pruner = SparseGPTLlamaLarge(model, sparsity=sparsity)
    pruner.run_pruning(trainloader, alpha=alpha, chunk_size=4)

    # Move pruned model back to GPU
    model.to(DEVICE)

    pruned_ppl = evaluate_ppl(model, testenc, DEVICE)
    print(f"Pruned Perplexity: {pruned_ppl:.2f}")

    ppl_increase = pruned_ppl - base_ppl
    print(f"Perplexity Increase: {ppl_increase:.2f}")

    # Store results
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "sparsity": sparsity,
        "alpha": alpha,
        "baseline_ppl": base_ppl,
        "pruned_ppl": pruned_ppl,
        "ppl_increase": ppl_increase
    }

    # Log to WandB
    wandb.log(results)

    # Save to CSV
    save_to_csv(results, filename="pruning_results_llama_large.csv")

    wandb.finish()