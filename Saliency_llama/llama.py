import torch
import torch.nn as nn
import math
from sparsegpt import SparseGPT

class SparseGPTLlama:
    def __init__(self, model, sparsity=0.5):
        self.model = model
        self.sparsity = sparsity
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    def run_pruning(self, calibration_loader, alpha=0.5, nsamples=128, seqlen=2048, chunk_size=1):
        print(f"Starting Llama Pruning (Sparsity: {self.sparsity}, Alpha: {alpha})...")
        
        layers = self.model.model.layers
        self.model.model.embed_tokens = self.model.model.embed_tokens.to(self.device)
        self.model.model.norm = self.model.model.norm.to(self.device)
        
        inps = torch.zeros((nsamples, seqlen, self.model.config.hidden_size), dtype=self.dtype, device=self.device)
        cache = {'i': 0}
        all_kwargs = []

        class Catcher(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module
            def forward(self, inp, **kwargs):
                inps[cache['i']] = inp.detach()
                all_kwargs.append(kwargs)
                cache['i'] += 1
                raise ValueError("Caught")

        layers[0] = layers[0].to(self.device)
        layers[0] = Catcher(layers[0])
        
        for batch in calibration_loader:
            try:
                self.model(batch[0].to(self.device))
            except ValueError: pass
        
        layers[0] = layers[0].module.cpu()
        torch.cuda.empty_cache()

        outs = torch.zeros_like(inps)

        for i, layer in enumerate(layers):
            layer = layer.to(self.device)
            print(f"Pruning Layer {i+1}/{len(layers)}")
            
            subset = {
                'q_proj': layer.self_attn.q_proj, 'k_proj': layer.self_attn.k_proj,
                'v_proj': layer.self_attn.v_proj, 'o_proj': layer.self_attn.o_proj,
                'gate_proj': layer.mlp.gate_proj, 'up_proj': layer.mlp.up_proj, 'down_proj': layer.mlp.down_proj
            }

            # 1. Saliency Calculation
            saliency_flat = None
            if alpha > 0.0:
                with torch.no_grad():
                    token_importance_list = []
                    for j in range(nsamples):
                        hidden_states = layer.input_layernorm(inps[j].unsqueeze(0))
                        num_heads = self.model.config.num_attention_heads
                        head_dim = self.model.config.hidden_size // num_heads
                        
                        q = layer.self_attn.q_proj(hidden_states).view(1, seqlen, num_heads, head_dim).transpose(1, 2)
                        k = layer.self_attn.k_proj(hidden_states).view(1, seqlen, num_heads, head_dim).transpose(1, 2)
                        
                        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
                        mask = torch.triu(torch.ones(seqlen, seqlen, device=self.device), diagonal=1).bool()
                        scores.masked_fill_(mask, float('-inf'))
                        
                        probs = scores.softmax(dim=-1)
                        imp = probs.mean(dim=1).sum(dim=1) 
                        token_importance_list.append(imp)
                    
                    token_importance = torch.cat(token_importance_list, dim=0)
                    token_importance /= (token_importance.mean(dim=1, keepdim=True) + 1e-6)
                    saliency_flat = ((alpha * token_importance) + (1.0 - alpha)).flatten().to(self.dtype)

            # 2. Prune Subset
            for name, module in subset.items():
                sp_layer = SparseGPT(module)
                
                # Collect inputs to this specific submodule
                module_inps = []
                def hook(m, inp, out): module_inps.append(inp[0].detach().cpu())
                handle = module.register_forward_hook(hook)
                for j in range(nsamples):
                    with torch.no_grad():
                        layer(inps[j].unsqueeze(0), **all_kwargs[j])
                handle.remove()

                # Add data to SparseGPT
                for j in range(nsamples):
                    act = module_inps[j].to(self.device)
                    sal = saliency_flat[j*seqlen : (j+1)*seqlen] if saliency_flat is not None else None
                    sp_layer.add_batch(act, saliency=sal)
                
                sp_layer.prune(sparsity=self.sparsity)
                sp_layer.free()
                del module_inps
            
            # 3. Update inputs for next layer
            for j in range(nsamples):
                with torch.no_grad():
                    out = layer(inps[j].unsqueeze(0), **all_kwargs[j])
                    outs[j] = out[0] if isinstance(out, tuple) else out
            
            inps, outs = outs, inps
            layer = layer.cpu()
            torch.cuda.empty_cache()

        print("Pruning complete.")