# Stage 0 Audit Report — GuppyLM vs MorbLM

| Metric | GuppyLM_baseline | MorbLM_v0.3_sft |
|---|---:|---:|
| Total params | 10,348,032 | 10,348,032 |
| Dtypes | torch.float32 | torch.float32 |
| SHA-256 | `ea3ad7c424572279...` | `45e77ee164f75b3c...` |

- Changed tensors (Guppy vs MorbLM_v0.3_sft): **77**
- Changed tensors (Guppy vs MorbLM_v0.2_LASER_win): **77**

## Top 10 diffs (Guppy vs MorbLM_v0.3_sft)
- `lm_head.weight`: l2=105.60260009765625
- `tok_emb.weight`: l2=105.60260009765625
- `blocks.5.attn.qkv.weight`: l2=11.257487297058105
- `blocks.5.ffn.down.weight`: l2=10.541255950927734
- `blocks.4.attn.qkv.weight`: l2=10.152253150939941
- `blocks.2.ffn.down.weight`: l2=9.694029808044434
- `blocks.1.ffn.down.weight`: l2=9.476240158081055
- `blocks.0.attn.qkv.weight`: l2=9.017171859741211
- `blocks.3.attn.qkv.weight`: l2=8.98204517364502
- `blocks.4.ffn.down.weight`: l2=8.948336601257324
