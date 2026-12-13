import torch

class ContextGatedSteeringBank:
    """Банк локальних ортогональних Jacobian-векторів із косинусним гейтингом."""
    def __init__(self, keys: list[torch.Tensor], dirs: list[torch.Tensor], alphas: list[float], tau: float = 0.93):
        self.keys = torch.stack([k / (k.norm() + 1e-8) for k in keys])  # [M, D]
        self.dirs = torch.stack([u / (u.norm() + 1e-8) for u in dirs])  # [M, D]
        self.alphas = torch.tensor(alphas, dtype=torch.float32)         # [M]
        self.tau = float(tau)
        self.triggers = 0
        self.total_calls = 0

    def reset_stats(self):
        self.triggers = 0
        self.total_calls = 0

    def make_hook(self):
        def _hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            # Беремо останній токен поточного кроку
            h_last = h[0, -1, :].detach().float()
            h_u = h_last / (h_last.norm() + 1e-8)
            sims = self.keys.to(h_u.device) @ h_u
            best_sim, best_idx = torch.max(sims, dim=0)
            self.total_calls += 1
            if float(best_sim.item()) >= self.tau:
                self.triggers += 1
                delta = (self.alphas[best_idx] * self.dirs[best_idx]).to(h.device, h.dtype)
                h2 = h.clone()
                h2[0, -1, :] = h2[0, -1, :] + delta
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            return out
        return _hook
