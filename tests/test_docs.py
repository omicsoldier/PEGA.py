"""Guards for the generated documentation.

``docs/OUTPUT_COLUMNS.md`` is built from the registry, the ensembles and
the cutoffs. Nothing stops someone adding a predictor without rerunning
the generator, so this checks the committed file still matches the code.

It also pins the one filter that has already gone wrong: telling an
activity column from a liability by the case of its first letter, which
silently dropped amPEPpy, ampir, modlAMP and iAMPCN.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

from pega.cutoffs import LIABILITY_COLUMNS, POTENCY_SUFFIX
from pega.registry import registry

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "OUTPUT_COLUMNS.md"
GENERATOR = ROOT / "tools" / "gen_output_columns.py"


def _build() -> str:
    """Import the generator and render the document it would write."""
    sys.path.insert(0, str(GENERATOR.parent))
    try:
        import gen_output_columns

        return gen_output_columns.build()
    finally:
        sys.path.remove(str(GENERATOR.parent))


def test_the_generator_and_its_output_both_exist():
    assert GENERATOR.is_file()
    assert DOC.is_file()


def test_committed_doc_matches_the_code():
    """Regenerating must be a no-op.

    If this fails, run `python tools/gen_output_columns.py` and commit the
    result — a predictor, ensemble or cutoff changed without the document
    following.
    """
    assert DOC.read_text() == _build(), (
        "docs/OUTPUT_COLUMNS.md is stale; run "
        "'python tools/gen_output_columns.py' and commit the result."
    )


def test_doc_lists_every_activity_predictor():
    """The case of a column's first letter must not decide this.

    amPEPpy, ampir, modlAMP and iAMPCN are activity tools whose column
    names begin lowercase, so a `column[0].islower()` test drops them —
    which it did, losing six rows before this was caught.
    """
    text = DOC.read_text()
    expected = [
        p for p in registry.list_all()
        if p.score_column() not in LIABILITY_COLUMNS
        and not p.score_column().endswith(POTENCY_SUFFIX)
    ]
    assert expected, "no activity predictors registered at all"
    missing = [
        p.name for p in expected
        if f"| {p.predictor_id} | {p.name} | `{p.score_column()}` |" not in text
    ]
    assert not missing, f"activity predictors absent from the document: {missing}"


def test_doc_lists_every_liability_column_with_its_ceiling():
    text = DOC.read_text()
    missing = [c for c in LIABILITY_COLUMNS if f"`{c}`" not in text]
    assert not missing, f"liability columns absent from the document: {missing}"


@pytest.mark.parametrize("claim", [
    # The three things the document exists to prevent being misread.
    "hemolysis_macrel_score",       # role, not tool, decides the case
    "log10 of MIC in µM",           # ANIA runs the other way
    "a test that never ran",        # absent column vs absent value
])
def test_doc_keeps_its_load_bearing_explanations(claim):
    assert claim in DOC.read_text()
