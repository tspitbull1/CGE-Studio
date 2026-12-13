import torch

def make_orthogonal_rotation_hook(direction: torch.Tensor, theta_val: float):
    if abs(theta_val) < 1e-6:
        return None
    u = direction / (direction.norm() + 1e-8)
    theta = torch.tensor(theta_val, dtype=torch.float32)
    c, s = torch.cos(theta), torch.sin(theta)

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj_scalar = (h @ u).unsqueeze(-1)
        proj = proj_scalar * u
        orth = h - proj
        orth_norm = orth.norm(dim=-1, keepdim=True)
        orth_dir = orth / (orth_norm + 1e-6)
        mask = (proj_scalar > 0).float()
        h_rot = proj_scalar * (c * u - s * orth_dir) + orth_norm * (s * u + c * orth_dir)
        h2 = mask * h_rot + (1.0 - mask) * h
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def sample_random_directions(dim: int, k: int = 5, base_seed: int = 100) -> list[torch.Tensor]:
    dirs = []
    for i in range(k):
        g = torch.Generator().manual_seed(base_seed + i)
        v = torch.randn(dim, generator=g)
        dirs.append(v / (v.norm() + 1e-8))
    return dirs
