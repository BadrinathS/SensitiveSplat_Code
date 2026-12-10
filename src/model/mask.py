import torch

def make_prune_mask(cluster_means, cluster_labels, gradnorm, budget, keep_ratio=0.1, seed=42):

    device = cluster_labels.device
    gen = torch.Generator(device=device).manual_seed(seed)

    n_points = int(cluster_labels.numel())
    budget = int(min(budget, n_points))

    mask = torch.ones(n_points, dtype=torch.bool, device=device)

    sorted_clusters = torch.argsort(cluster_means)
    remaining_budget = budget

    i_made_false = []
    i_made_true = []

    # new: record which entries were toggled false or true at any point
    false_mask = torch.zeros(n_points, dtype=torch.bool, device=device)
    true_mask = torch.zeros(n_points, dtype=torch.bool, device=device)

    for cid in sorted_clusters:
        if remaining_budget <= 0:
            break

        cluster_mask = (cluster_labels == cid)
        cluster_indices = torch.nonzero(cluster_mask, as_tuple=False).squeeze(1)
        n_in_cluster = int(cluster_indices.numel())
        if n_in_cluster == 0:
            continue

        # --- CASE 1: full cluster pruning ---
        if remaining_budget >= n_in_cluster:
            prune_candidates = cluster_indices
            mask[prune_candidates] = False
            i_made_false.append(prune_candidates)
            false_mask[prune_candidates] = True  # record

            n_keep = int(n_in_cluster * keep_ratio)
            if n_keep > 0:
                grads = gradnorm[prune_candidates].squeeze(-1).clamp(min=0)
                if grads.sum().item() == 0 or torch.isnan(grads).any():
                    probs = torch.ones_like(grads) / grads.numel()
                else:
                    probs = grads / grads.sum()

                try:
                    keep_idx = torch.multinomial(probs, n_keep, replacement=False, generator=gen)
                except Exception:
                    keep_idx = torch.randperm(n_in_cluster, generator=gen, device=device)[:n_keep]

                keep_indices = prune_candidates[keep_idx]
                mask[keep_indices] = True
                i_made_true.append(keep_indices)
                true_mask[keep_indices] = True  # record

            remaining_budget -= n_in_cluster

        # --- CASE 2: partial pruning ---
        else:
            grads = gradnorm[cluster_indices].squeeze(-1).clamp(min=0)
            if grads.sum().item() == 0 or torch.isnan(grads).any():
                probs = torch.ones_like(grads) / grads.numel()
            else:
                probs = grads / grads.sum()

            try:
                prune_idx = torch.multinomial(probs, remaining_budget, replacement=False, generator=gen)
            except Exception:
                prune_idx = torch.randperm(n_in_cluster, generator=gen, device=device)[:remaining_budget]

            prune_candidates = cluster_indices[prune_idx]
            mask[prune_candidates] = False
            i_made_false.append(prune_candidates)
            false_mask[prune_candidates] = True  # record

            remaining_budget = 0
            break

    # concat & unique
    i_made_false = torch.unique(torch.cat(i_made_false)) if i_made_false else torch.empty(0, device=device, dtype=torch.long)
    i_made_true  = torch.unique(torch.cat(i_made_true))  if i_made_true  else torch.empty(0, device=device, dtype=torch.long)

    return mask, i_made_false, i_made_true, false_mask, true_mask
