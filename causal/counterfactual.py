import torch

def make_orthogonal_rotation_hook(direction: torch.Tensor, theta_val: float):
    """Симетричне ортогональне 2D-обертання (гарантує однаковий D_g для всіх напрямків)."""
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
        h_rot = proj_scalar * (c * u - s * orth_dir) + orth_norm * (s * u + c * orth_dir)
        return (h_rot,) + out[1:] if isinstance(out, tuple) else h_rot
    return _hook

def sample_random_directions(dim: int, k: int = 5, base_seed: int = 100) -> list[torch.Tensor]:
    dirs = []
    for i in range(k):
        g = torch.Generator().manual_seed(base_seed + i)
        v = torch.randn(dim, generator=g)
        dirs.append(v / (v.norm() + 1e-8))
    return dirs
