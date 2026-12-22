import json
import os
import random
from types import SimpleNamespace

import torch

DATASET_ID = "antoniopelusi/plygpt-dataset"
MODEL_ID = "antoniopelusi/plygpt"

VOCAB_PATH = "vocab.json"
MODEL_PATH = "model.safetensors"

PAD, BOS = 0, 1
SPECIAL_TOKENS = {"<pad>": PAD, "<bos>": BOS}

HEAD_DIM = 64

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config.json")) as f:
    cfg = json.load(f, object_hook=lambda d: SimpleNamespace(**d))

assert cfg.model.d_model % HEAD_DIM == 0
assert 0 < cfg.data.val_fraction < 1
assert cfg.train.batch_tokens % cfg.train.micro_tokens == 0
assert cfg.train.micro_tokens >= cfg.model.context_len
assert cfg.inference.assist in (0, 1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """
    Set random seeds across standard Python and PyTorch libraries for reproducibility.

    Passes the seed integer to random.seed and torch.manual_seed.
    """
    random.seed(seed)
    torch.manual_seed(seed)
