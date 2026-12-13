import torch
import torch.nn.functional as F

def compute_multitoken_logit_geometry(forward_logits_fn, prompt_ids: list[int], target_ids: list[int], gen_ids: list[int]) -> dict:
    """
    Визначає першу позицію розходження між згенерованою та правильною послідовністю,
    обчислює logit_margin, correct_token_rank, correct_token_prob у цій позиції
    та сумарну conditional sequence_logprob для правильної відповіді.
    """
    if not target_ids:
        return {"div_pos": 0, "logit_margin": 999.0, "correct_token_rank": 999999, "correct_token_prob": 0.0, "sequence_logprob": -999.0}

    div_pos = 0
    for i, tid in enumerate(target_ids):
        if i >= len(gen_ids) or gen_ids[i] != tid:
            div_pos = i
            break
    else:
        div_pos = len(target_ids) - 1

    seq_logprob = 0.0
    div_margin, div_rank, div_prob = 999.0, 999999, 0.0
    cur_ids = list(prompt_ids)

    with torch.no_grad():
        for step, tid in enumerate(target_ids):
            logits = forward_logits_fn(cur_ids)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            seq_logprob += float(log_probs[tid].item())

            if step == div_pos:
                top1_val = float(logits.max().item())
                t_val = float(logits[tid].item())
                div_margin = round(top1_val - t_val, 4)
                div_rank = int((logits > t_val).sum().item()) + 1
                div_prob = round(float(probs[tid].item()), 6)

            cur_ids.append(tid)

    return {
        "div_pos": int(div_pos),
        "logit_margin": div_margin,
        "correct_token_rank": div_rank,
        "correct_token_prob": div_prob,
        "sequence_logprob": round(seq_logprob, 4),
    }
