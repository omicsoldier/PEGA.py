"""
pega.runners.ania
=================
Score peptides with ANIA's per-species MIC regressors.

Runs under ``ania_env``, launched by ``pega.predictors.ania`` through
``conda run``. It drives the authors' own two scripts unchanged — the
FASTA encoder and the predictor — and only arranges for them to run, in
one process, with the three things they need and do not set up
themselves.

What this adds, and why each part is needed
-------------------------------------------
1. **``R_HOME``.** The CGR encoding is ``kaos::cgr()`` called through
   ``rpy2``, and inside a conda environment ``rpy2`` cannot find R on its
   own: it raises ``RuntimeError: Unable to determine R_HOME``. Set here
   from the interpreter's own prefix, so it follows the environment
   rather than a machine-specific path.
2. **An allowlist for ``torch.load``.** ANIA's checkpoints were saved
   under torch 2.4, when ``torch.load`` defaulted to
   ``weights_only=False``. They store a ``TorchVersion`` object, so on
   torch >= 2.6 — where the default flipped — loading them fails with
   ``Unsupported global: GLOBAL torch.torch_version.TorchVersion``.
   Allowlisting just that one benign class fixes it without pinning torch
   below 2.6 or disabling the check wholesale.
3. **One invocation for three species.** The CGR encoding does not depend
   on the species, so it is computed once and reused for all three
   checkpoints. The authors' pipeline re-encodes per strain.

The authors' pipeline uses *three* conda environments and a shell script
per stage, with ``conda activate`` inside each. PEGA uses one
environment, which is why these scripts are called directly rather than
through ``scripts/run_fasta_encoder.sh`` and
``scripts/run_ania_predictor.sh``.

Output
------
One CSV: ``seq_name`` plus one raw column per species. The values are
ANIA's own, untransformed — see :mod:`pega.predictors.ania` on why
nothing is rescaled.

Usage::

    python -m pega.runners.ania --repo <clone> --fasta <in.fasta> \\
        --out <out.csv> --species SA,EC,PA
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

#: Species code -> (checkpoint stem, the strain name ANIA prints).
#: The codes are the ones ANIA names its weights with.
SPECIES: dict[str, tuple[str, str]] = {
    "SA": ("ANIA_SA", "Staphylococcus aureus"),
    "EC": ("ANIA_EC", "Escherichia coli"),
    "PA": ("ANIA_PA", "Pseudomonas aeruginosa"),
}

#: The CGR grid ANIA's checkpoints were trained at, from its own
#: run_fasta_encoder.sh. The models take (11, 16, 16), so this is not a
#: tunable: another resolution changes the input shape.
RESOLUTION = 16

#: The column the authors' predictor writes.
_RAW_COLUMN = "Predicted Log MIC Value"


def _r_home() -> str:
    """Return the R installation inside this interpreter's environment."""
    return os.path.join(sys.prefix, "lib", "R")


def _run_encoder(repo: str, fasta: str, cgr_csv: str) -> None:
    """Encode a FASTA to ANIA's 11-channel CGR features."""
    script = os.path.join(repo, "src", "inference", "fasta_encoder.py")
    if not os.path.isfile(script):
        raise SystemExit(f"ANIA encoder not found: {script}")

    env = dict(os.environ)
    env["R_HOME"] = _r_home()
    env["PYTHONPATH"] = repo

    result = subprocess.run(
        [sys.executable, script, "--fasta", fasta, "--out", cgr_csv,
         "--res", str(RESOLUTION)],
        cwd=repo, capture_output=True, text=True, check=False, env=env,
    )
    if result.returncode != 0 or not os.path.isfile(cgr_csv):
        raise SystemExit(
            "ANIA CGR encoding failed.\n"
            f"stdout: {result.stdout[-2000:]}\n"
            f"stderr: {result.stderr[-2000:]}\n"
            "If this says 'Unable to determine R_HOME', the environment "
            "has no R; recreate it from envs/ania_env.yml."
        )


def _run_predictor(repo: str, cgr_csv: str, checkpoint: str,
                   out_csv: str) -> None:
    """Run one species' checkpoint over the encoded features."""
    script = os.path.join(repo, "src", "inference", "ania_predictor.py")
    if not os.path.isfile(script):
        raise SystemExit(f"ANIA predictor not found: {script}")

    # Their script is argparse-driven with no importable entry point, and
    # it calls torch.load itself, so the allowlist has to be installed in
    # the same process before their code runs. Exec'ing it is what lets
    # their file stay untouched.
    wrapper = (
        "import sys, torch, torch.torch_version\n"
        "torch.serialization.add_safe_globals("
        "[torch.torch_version.TorchVersion])\n"
        f"src = open({script!r}).read()\n"
        "exec(compile(src, %r, 'exec'), "
        "{'__name__': '__main__', '__file__': %r})\n" % (script, script)
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = repo

    result = subprocess.run(
        [sys.executable, "-c", wrapper,
         "--csv", cgr_csv, "--ckpt", checkpoint,
         "--output_path", out_csv, "--device", "cpu"],
        cwd=repo, capture_output=True, text=True, check=False, env=env,
    )
    if result.returncode != 0 or not os.path.isfile(out_csv):
        raise SystemExit(
            f"ANIA prediction failed for {os.path.basename(checkpoint)}.\n"
            f"stdout: {result.stdout[-2000:]}\n"
            f"stderr: {result.stderr[-2000:]}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True,
                        help="ANIA checkout (holds src/ and weights/).")
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--species", required=True,
                        help="Comma-separated codes; see SPECIES.")
    args = parser.parse_args(argv)

    species = [s.strip().upper() for s in args.species.split(",") if s.strip()]
    unknown = [s for s in species if s not in SPECIES]
    if unknown:
        raise SystemExit(
            f"Unknown ANIA species {unknown}. Available: {sorted(SPECIES)}"
        )

    repo = os.path.abspath(args.repo)
    fasta = os.path.abspath(args.fasta)
    out = os.path.abspath(args.out)

    import pandas as pd

    with tempfile.TemporaryDirectory(prefix="pega_ania_") as work:
        # Encoded once: the CGR features do not depend on the species.
        cgr_csv = os.path.join(work, "cgr.csv")
        _run_encoder(repo, fasta, cgr_csv)

        frame = None
        for code in species:
            stem, _strain = SPECIES[code]
            checkpoint = os.path.join(repo, "weights", f"{stem}.pt")
            if not os.path.isfile(checkpoint):
                raise SystemExit(
                    f"ANIA checkpoint not found: {checkpoint}\n"
                    "The clone is incomplete — the weights are committed "
                    "in the git repository itself."
                )
            species_csv = os.path.join(work, f"pred_{code}.csv")
            _run_predictor(repo, cgr_csv, checkpoint, species_csv)

            raw = pd.read_csv(species_csv)
            if _RAW_COLUMN not in raw.columns:
                raise SystemExit(
                    f"ANIA output for {code} is missing {_RAW_COLUMN!r} "
                    f"(got {list(raw.columns)}). Upstream renamed it."
                )
            if frame is None:
                frame = pd.DataFrame({"seq_name": raw["ID"].astype(str)})
            elif list(raw["ID"].astype(str)) != list(frame["seq_name"]):
                raise SystemExit(
                    f"ANIA returned a different row order for {code}; "
                    "columns cannot be matched to sequences by position."
                )
            # Copied through unchanged. No rescaling, no sign flip.
            frame[code] = raw[_RAW_COLUMN].to_numpy()

    if frame is None:
        raise SystemExit("No species requested.")
    frame.to_csv(out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
