"""Digit evidence for the hardest pair, 20 vs 30 km/h.

Two extra feature blocks look only at the tens digit of a speed-limit sign:
  * "D" (features.py): HOG of the digit patch, fed to a small digit SVM;
  * "N" (features.py, templates.py): normalised correlation with rendered "2"/"3" font glyphs.
evidence.py combines them with the main ensemble's own 20-vs-30 odds (the "arbiter"), and
inference.DigitSplit applies the result at prediction time.
"""

from functools import partial

from digit_model.features import DIM, N_DIM, digit_block, ncc_block


def register(templates=None):
    """Expose the digit patch as feature block "D" (and, given font templates, the template
    matching block "N") to the shared extraction code."""
    import features

    features.BLOCKS.setdefault("D", digit_block)
    features.DIMS.setdefault("D", DIM)
    if templates is not None:
        features.BLOCKS["N"] = partial(ncc_block, templates=templates)
        features.DIMS["N"] = N_DIM
