import math
import torch
import torch.nn as nn
import transformers

class SparseGPT:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, saliency=None):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) > 2:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        # -------------------------------------------------------------
        # SALIENCY INJECTION
        # -------------------------------------------------------------
        if saliency is not None:
            saliency = saliency.to(self.dev).float()
            inp = inp * torch.sqrt(saliency).unsqueeze(0)
        # -------------------------------------------------------------

        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def free(self):
        self.H = None

    def prune(self, sparsity, prunen=0, prunem=0, percdamp=.01, blocksize=128):
        W_dtype = self.layer.weight.dtype
        W = self.layer.weight.data.clone().float()
        H = self.H
        del self.H
        
        # --- ROBUSTNESS FIXES (Prevents Layer 24 Crash) ---
        H = 0.5 * (H + H.t()) # Force perfect symmetry
        H = torch.nan_to_num(H, nan=0.0, posinf=1e5, neginf=-1e5) # Scrub NaNs
        
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        damp = percdamp * torch.mean(torch.diag(H))
        if damp < 1e-5: 
            damp = torch.tensor(1e-5, device=self.dev)
            
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp

        # --- THE 3-STAGE INVERSION FALLBACK ---
        try:
            H_inv = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(H_inv)
            H_inv = torch.linalg.cholesky(H_inv, upper=True)
            Hinv = H_inv
        except RuntimeError:
            print(" [!] Cholesky failed. Using Pseudo-Inverse.")
            try:
                Hinv = torch.linalg.pinv(H)
            except RuntimeError:
                print(" [!] SVD failed. Using diagonal approximation as last resort.")
                Hinv = torch.diag(1.0 / (torch.diag(H) + 1e-6))
        # --------------------------------------------------

        mask = None

        # EXACT OFFICIAL BLOCK-WISE LOGIC
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prunen == 0: 
                if mask is not None:
                    mask1 = mask[:, i1:i2]
                else:
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                    thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                    mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prunen != 0 and i % prunem == 0:
                    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)

                q = w.clone()
                q[mask1[:, i]] = 0

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)).to(W1.dtype)
                Err1[:, i] = err1

            W[:, i1:i2] = W1
            if i2 < self.columns:
                W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:]).to(W.dtype)

        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
            
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(W_dtype)