import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval(pred, stim, bank, bank_stim, ks=(1, 5), chunk=4096):
    """Rank each prediction against every candidate image by cosine similarity.

    pred: (N, D) predicted embeddings, stim: (N,) true image id of each prediction,
    bank: (M, D) candidate image embeddings, bank_stim: (M,) sorted image ids.
    """
    bank = F.normalize(bank, dim=-1)
    col = torch.searchsorted(bank_stim, stim)
    if not torch.equal(bank_stim[col], stim):
        raise ValueError("some predicted images are missing from the candidate bank")
    ranks = []
    for i in range(0, len(pred), chunk):
        sim = F.normalize(pred[i:i + chunk], dim=-1) @ bank.T
        true = sim.gather(1, col[i:i + chunk, None])
        ranks.append((sim > true).sum(1))  # 0 = ranked first
    rank = torch.cat(ranks).float()
    n = len(bank)
    out = {f"top{k}": (rank < k).float().mean().item() for k in ks}
    out["inv_norm_rank"] = (1 - rank / (n - 1)).mean().item()  # 1 = always first, 0.5 = chance
    out["n_candidates"] = n
    return out


def average_repeats(pred, stim, subject):
    """Average the predictions of repeated trials of one image within one subject."""
    n_stim = int(stim.max()) + 1
    key, inverse = (subject * n_stim + stim).unique(return_inverse=True)
    total = torch.zeros(len(key), pred.shape[1], device=pred.device).index_add_(0, inverse, pred)
    count = torch.bincount(inverse, minlength=len(key)).unsqueeze(1)
    return total / count, key % n_stim, key // n_stim
