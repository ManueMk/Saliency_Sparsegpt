import torch
import torch.nn as nn
import math
from sparsegpt import SparseGPT

class SparseGPTOPT:
    def __init__(self, model, sparsity=0.5):
        self.model = model
        self.sparsity = sparsity
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.activations = {}

    def get_input_hook(self, name):
        def hook(module, input, output):
            self.activations[name].append(input[0].detach().cpu())
        return hook

    def run_pruning(self, calibration_loader, alpha=0.5):
        print(f"Starting Pruning (Sparsity: {self.sparsity}, Alpha: {alpha})...")
        layers = self.model.model.decoder.layers
        
        self.model.model.decoder.embed_tokens = self.model.model.decoder.embed_tokens.to(self.device)
        self.model.model.decoder.embed_positions = self.model.model.decoder.embed_positions.to(self.device)
        if hasattr(self.model.model.decoder, 'final_layer_norm'):
            self.model.model.decoder.final_layer_norm = self.model.model.decoder.final_layer_norm.to(self.device)

        inps = torch.zeros((128, 2048, self.model.config.hidden_size), dtype=self.dtype, device=self.device)
        cache = {'i': 0, 'attention_mask': None}

        class Catcher(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module
            def forward(self, inp, **kwargs):
                inps[cache['i']] = inp[0].detach()
                cache['attention_mask'] = kwargs.get('attention_mask')
                cache['i'] += 1
                raise ValueError("Caught input")

        layers[0] = layers[0].to(self.device)
        layers[0] = Catcher(layers[0])
        
        with torch.no_grad():
            for batch in calibration_loader:
                try:
                    self.model(batch[0].to(self.device))
                except ValueError: pass
        
        layers[0] = layers[0].module.cpu()
        torch.cuda.empty_cache()

        outs = torch.zeros_like(inps)
        attention_mask = cache['attention_mask']

        for i, layer in enumerate(layers):
            layer = layer.to(self.device)
            print(f"Pruning Layer {i+1}/{len(layers)}")
            
            subset = {
                'q_proj': layer.self_attn.q_proj, 'k_proj': layer.self_attn.k_proj,
                'v_proj': layer.self_attn.v_proj, 'out_proj': layer.self_attn.out_proj,
                'fc1': layer.fc1, 'fc2': layer.fc2
            }
            
            self.activations = {n: [] for n in subset}
            handles = [m.register_forward_hook(self.get_input_hook(n)) for n, m in subset.items()]
            
            # 1. First Forward Pass (Just to trigger hooks)
            for j in range(128):
                with torch.no_grad():
                    layer(inps[j].unsqueeze(0), attention_mask=attention_mask)
            for h in handles: h.remove()

            saliency_flat = None
            if alpha > 0.0:
                with torch.no_grad():
                    token_importance_list = []
                    for j in range(128):
                        hidden_states = layer.self_attn_layer_norm(inps[j].unsqueeze(0))
                        B_sz, N_sz, C_sz = hidden_states.shape
                        num_heads = self.model.config.num_attention_heads
                        head_dim = C_sz // num_heads
                        
                        q = layer.self_attn.q_proj(hidden_states).view(1, N_sz, num_heads, head_dim).transpose(1, 2)
                        k = layer.self_attn.k_proj(hidden_states).view(1, N_sz, num_heads, head_dim).transpose(1, 2)
                        
                        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
                        mask = torch.triu(torch.ones(N_sz, N_sz, device=self.device), diagonal=1).bool()
                        scores.masked_fill_(mask, float('-inf'))
                        
                        probs = scores.softmax(dim=-1)
                        imp = probs.mean(dim=1).sum(dim=1) 
                        token_importance_list.append(imp)
                    
                    token_importance = torch.cat(token_importance_list, dim=0)
                    token_importance /= (token_importance.mean(dim=1, keepdim=True) + 1e-6)
                    saliency_flat = ((alpha * token_importance) + (1.0 - alpha)).flatten().to(self.dtype)

            # 2. Prune the layer
            for name, module in subset.items():
                sp_layer = SparseGPT(module)
                for j in range(128):
                    act = self.activations[name][j].unsqueeze(0).to(self.device)
                    sal = saliency_flat[j*2048 : (j+1)*2048] if saliency_flat is not None else None
                    sp_layer.add_batch(act, saliency=sal)
                
                sp_layer.prune(sparsity=self.sparsity)
                sp_layer.free()
            
            # -------------------------------------------------------------
            # THE FIX: SECOND FORWARD PASS
            # Push data through the PRUNED layer to generate correct inputs for the next layer
            # -------------------------------------------------------------
            for j in range(128):
                with torch.no_grad():
                    out = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)
                    outs[j] = out[0] if isinstance(out, tuple) else out
            
            inps, outs = outs, inps
            layer = layer.cpu()
            torch.cuda.empty_cache()

        print("Pruning complete.")