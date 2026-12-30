"""
pega.runners.iampcn
===================
Score peptides with iAMPCN's second-stage activity heads.

Runs under ``iampcn_env``, launched by ``pega.predictors.iampcn`` through
``conda run``. It reuses the authors' model, feature and vocabulary code
unchanged — reimplementing a four-channel CNN over AAI, one-hot, BLOSUM62
and PAAC encodings would risk silently disagreeing with the weights — and
replaces only the driver.

Why not run the authors' predict.py
-----------------------------------
Three reasons, each verified against the published file:

1. **It reports labels, not scores.** Every column of its CSV is ``Yes``
   or ``No``. The first stage's averaged probability is computed and
   thrown away; each activity head's value is the *fraction of ten folds*
   that exceeded that fold's threshold, thresholded again at 0.5 and
   discarded. PEGA needs a number in [0, 1], so this averages the ten
   folds' raw outputs instead, which are already sigmoid-squashed.
2. **It cannot run on a fresh clone.** It calls ``os.listdir('tmp_save')``
   and writes into that directory without ever creating it.
3. **It runs all 22 heads unconditionally**, at about 0.34 s per sequence
   per head. Selecting heads is the only thing that makes the tool
   affordable.

Model paths inside it are relative (``models/AMP_1st/...``), so this runs
with the checkout as the working directory.

Usage::

    python -m pega.runners.iampcn --repo <clone> --fasta <in.fasta> \\
        --out <out.csv> --heads antifungal,antiviral
"""

from __future__ import annotations

import argparse
import os
import sys

#: iAMPCN's second-stage directories, as named under models/AMP_2nd/.
#: The keys are what --heads accepts; the values are the directory names,
#: which differ from the paper's column labels in a few places.
HEADS: dict[str, str] = {
    "antibacterial": "antibacterial",
    "antigram_positive": "antigram-positive",
    "antigram_negative": "antigram-negative",
    "antifungal": "antifungal",
    "antiviral": "antiviral",
    "anti_mammalian_cells": "anti_mammalian_cells",
    "antihiv": "antihiv",
    "antibiofilm": "antibiofilm",
    "anticancer": "anticancer",
    "antimrsa": "antimrsa",
    "antiparasitic": "antiparasitic",
    "hemolytic": "hemolytic",
    "chemotactic": "chemotactic",
    "antitb": "antitb",
    "anurandefense": "anurandefense",
    "cytotoxic": "cytotoxic",
    "endotoxin": "endotoxin",
    "insecticidal": "insecticidal",
    "antimalarial": "antimalarial",
    "anticandida": "anticandida",
    "antiplasmodial": "antiplasmodial",
    "antiprotozoal": "antiprotozoal",
}

#: Folds per head. iAMPCN ships ten checkpoints for each.
N_FOLDS = 10

#: The sequence length the checkpoints were trained at. Changing it
#: changes the input shape and the weights no longer apply.
SEQ_LEN = 200


def _build_model(torch, module):
    """Instantiate the architecture the checkpoints were saved from."""
    return module.SequenceMultiTypeMultiCNN_1(
        d_input=[531, 21, 23, 3], vocab_size=21, seq_len=SEQ_LEN,
        dropout=0.1, d_another_h=128, k_cnn=[2, 3, 4, 5, 6], d_output=1,
    ).to(torch.device("cpu"))


def score_head(torch, model_module, head_dir: str, batches: list) -> list[float]:
    """Average one head's ten folds into a probability per sequence.

    Each checkpoint is loaded, used and dropped in turn: holding ten
    models at once buys nothing, since the batches are already in memory.
    """
    import numpy as np

    device = torch.device("cpu")
    folds = []
    for fold in range(N_FOLDS):
        path = os.path.join(
            "models", "AMP_2nd", head_dir, f"textcnn_cdhit_100_{fold}.pth.tar"
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"iAMPCN checkpoint not found: {path}\n"
                "The clone is incomplete — the weights live in the git "
                "repository itself, so a partial clone loses them."
            )
        model = _build_model(torch, model_module)
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        model.eval()

        out: list[float] = []
        with torch.no_grad():
            for batch in batches:
                out.extend(
                    model(
                        batch["seq_enc_AAI"].to(device),
                        batch["seq_enc_onehot"].to(device),
                        batch["seq_enc_BLOSUM62"].to(device),
                        batch["seq_enc_PAAC"].to(device),
                    ).cpu().numpy().flatten()
                )
        folds.append(out)

    return np.mean(folds, axis=0).tolist()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True,
                        help="iAMPCN checkout (holds models/ and model.py).")
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--heads", required=True,
                        help="Comma-separated head names; see HEADS.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    unknown = [h for h in heads if h not in HEADS]
    if unknown:
        raise SystemExit(
            f"Unknown iAMPCN head(s) {unknown}. Available: {sorted(HEADS)}"
        )

    fasta = os.path.abspath(args.fasta)
    out = os.path.abspath(args.out)
    repo = os.path.abspath(args.repo)

    # The authors' code loads its checkpoints by relative path, so the
    # checkout has to be both the working directory and on sys.path.
    os.chdir(repo)
    sys.path.insert(0, repo)

    import model as model_module
    import torch
    from Bio import SeqIO
    from data_feature import Dataset

    names, sequences = [], []
    for record in SeqIO.parse(fasta, "fasta"):
        names.append(str(record.id))
        sequences.append(str(record.seq).upper())
    if not sequences:
        raise SystemExit(f"No sequences found in {fasta}.")

    # Featurised once and reused across every head and fold: the encoding
    # is identical for all of them, and it is the only part that would
    # otherwise be repeated 10 x len(heads) times.
    dataset = Dataset(fasta=sequences)
    batches = list(dataset.get_dataloader(
        batch_size=args.batch_size, max_length=SEQ_LEN
    ))

    columns = {"seq_name": names}
    for head in heads:
        columns[head] = score_head(torch, model_module, HEADS[head], batches)

    import pandas as pd
    frame = pd.DataFrame(columns)
    if len(frame) != len(sequences):
        raise SystemExit(
            f"iAMPCN scored {len(frame)} of {len(sequences)} sequences; "
            "rows cannot be matched to names by position."
        )
    frame.to_csv(out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
