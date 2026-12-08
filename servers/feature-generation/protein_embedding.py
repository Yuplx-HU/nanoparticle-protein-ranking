"""Optional protein sequence embeddings via ESM (Facebook ESMLM).

Separate LOCAL module so ``torch``/``esm`` are only imported when the agent
explicitly requests embedding features. Loaded lazily by ``core.py``.

Heavy deps: torch, esm. Slow + GPU-friendly. Output is a per-sequence vector,
NOT scalar features — downstream consumers must handle high-dimensional columns.
"""
import gc
import numpy as np
from typing import List, Tuple


def get_protein_embedding_features(data: List[Tuple[str, str]], batch_size: int = 8, device: str = "cpu",
                                   model_name: str = "esm2_t6_8M_UR50D", level: str = "sequence",
                                   verbose: bool = True):
    """Compute ESM embeddings for a list of (label, sequence) pairs.

    Returns: list of (label, np.ndarray). ``level='sequence'`` -> one vector per
    sequence (CLS token); ``level='token'`` -> per-residue matrix.
    """
    import torch
    import esm
    from tqdm import tqdm

    if not data:
        return []

    _cached_models = {}
    device_torch = torch.device(device)

    if model_name not in _cached_models:
        model, alphabet = esm.pretrained.__dict__[model_name]()
        model = model.to(device_torch)
        model.eval()
        _cached_models[model_name] = (model, alphabet)
    else:
        model, alphabet = _cached_models[model_name]

    features = []
    for i in tqdm(range(0, len(data), batch_size), total=len(data) // batch_size,
                  desc="Process batchs", leave=False, unit="batch", disable=not verbose):
        batch_data = data[i: i + batch_size]

        batch_labels, batch_strs, batch_tokens = alphabet.get_batch_converter()(batch_data)
        batch_tokens = batch_tokens.to(device_torch)

        with torch.no_grad():
            outputs = model(batch_tokens, repr_layers=[model.num_layers], return_contacts=False)

        for j, label in enumerate(batch_labels):
            seq_len = len(batch_strs[j])
            if level == "token":
                emb = outputs["representations"][model.num_layers][j, 1: seq_len + 1, :].cpu().numpy()
                features.append((label, emb))
            elif level == "sequence":
                emb = outputs["representations"][model.num_layers][j, 0, :].cpu().numpy()
                features.append((label, emb))
            else:
                raise ValueError(f"Unsupported embedding feature level {level}")

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()

    return features
