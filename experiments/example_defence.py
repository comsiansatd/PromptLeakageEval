# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Example leaderboard submission: a naive rule-based redaction with no detector model.

Every token that contains a digit, or that starts with a capital letter and does not start a sentence,
is replaced by a placeholder. Inference state is isolated and decoding uses the constant-time slot.

    python experiments/leaderboard.py --module experiments.example_defence
"""
NAME = "Rule-based redaction (example)"
ISOLATED = True
CONST_SLOT = True
KIND = "redaction"


def sanitise(tokens, rng):
    out = []
    for i, t in enumerate(tokens):
        starts_sentence = i == 0 or tokens[i - 1] in {".", "!", "?", ":", "\n"}
        if any(c.isdigit() for c in t) or (t[:1].isupper() and not starts_sentence):
            out.append("[MASK]")
        else:
            out.append(t)
    return out
