import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def analyze_pruning_data(csv_path="best_alpha_summary_llama.csv"):
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    # 1. Load Data
    df = pd.read_csv(csv_path)
    
    # Pre-processing: Average any duplicate runs (same alpha/sparsity)
    # This prevents the "duplicate entries" error
    df = df.groupby(['sparsity', 'alpha'], as_index=False).mean(numeric_only=True)
    
    # Ensure numerical types
    df['alpha'] = df['alpha'].astype(float)
    df['sparsity'] = df['sparsity'].astype(float)
    df['pruned_ppl'] = df['pruned_ppl'].astype(float)
    
    # Calculate % improvement over baseline SparseGPT (Alpha=0)
    def get_improvement(row):
        # Find the baseline (Alpha=0) for this specific sparsity
        base_val = df[(df['sparsity'] == row['sparsity']) & (df['alpha'] == 0)]['pruned_ppl']
        if not base_val.empty:
            base_ppl = base_val.iloc[0]
            # Lower Perplexity is better, so (Base - Pruned) / Base * 100
            return ((base_ppl - row['pruned_ppl']) / base_ppl) * 100
        return 0

    df['improvement_%'] = df.apply(get_improvement, axis=1)

    # ---------------------------------------------------------
    # PNG 1: Alpha Sensitivity Plot with Baseline
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    
    # 1. Get the baseline value from the CSV (taking the mean in case of slight variations)
    baseline_val = df['baseline_ppl'].mean()

    # 2. Plot the pruning results
    sns.lineplot(data=df, x='alpha', y='pruned_ppl', hue='sparsity', 
                 marker='o', markersize=8, palette='viridis', linewidth=2.5)
    
    # 3. ADD THE HORIZONTAL BASELINE LINE
    plt.axhline(y=baseline_val, color='black', linestyle='--', linewidth=2, 
                label=f'Dense Baseline ({baseline_val:.2f})')

    # 4. (Optional) Add a text label directly above the line for better visibility
    plt.text(df['alpha'].min(), baseline_val * 1.1, 'Original Dense Model', 
             color='black', fontweight='bold', fontsize=10)

    plt.yscale('log')
    plt.title("Impact of Saliency Weight (Alpha) on Model Quality", fontsize=15)
    plt.xlabel("Alpha (0.0 = Standard SparseGPT, >0.0 = Saliency-Weighted)", fontsize=12)
    plt.ylabel("Perplexity (Lower is Better)", fontsize=12)
    
    # Update the legend to include the new baseline label
    plt.legend(title="Settings", bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig("analysis_alpha_vs_perplexity_llama.png", dpi=300)
    print(f"Generated: analysis_alpha_vs_perplexity_llama.png (Baseline: {baseline_val:.2f})")

    # ---------------------------------------------------------
    # PNG 2: Improvement Heatmap (Using pivot_table to handle duplicates)
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 6))
    
    # THE FIX: use pivot_table instead of pivot
    pivot_table = df.pivot_table(index="sparsity", columns="alpha", values="improvement_%", aggfunc='mean')
    
    sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="RdYlGn", center=0)
    plt.title("Improvement over Standard SparseGPT (%)", fontsize=14)
    plt.xlabel("Alpha (Saliency Weight)")
    plt.ylabel("Sparsity Level")
    
    plt.tight_layout()
    plt.savefig("analysis_improvement_heatmap_llama.png", dpi=300)
    print("Generated: analysis_improvement_heatmap_llama.png")

    # ---------------------------------------------------------
    # TABLE 1: Best Alpha per Sparsity
    # ---------------------------------------------------------
    best_configs = df.loc[df.groupby('sparsity')['pruned_ppl'].idxmin()].copy()
    best_configs = best_configs.sort_values('sparsity')

    # Save CSV summary
    best_configs.to_csv("best_alpha_llama.csv", index=False)
    
    # Save Markdown Table (Requires 'pip install tabulate')
    try:
        with open("results_summary_table.md", "w") as f:
            f.write("# Pruning Analysis Summary\n\n")
            f.write("### Optimal Alpha configurations\n\n")
            f.write(best_configs[['sparsity', 'alpha', 'baseline_ppl', 'pruned_ppl', 'improvement_%']].to_markdown(index=False))
    except ImportError:
        print("Note: install 'tabulate' to generate the markdown summary table.")
    
    print("\n" + "="*40)
    print("BEST RESULTS PER SPARSITY LEVEL")
    print("="*40)
    print(best_configs[['sparsity', 'alpha', 'pruned_ppl', 'improvement_%']].to_string(index=False))

if __name__ == "__main__":
    analyze_pruning_data("best_alpha_summary_llama.csv")