# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""A learned identifier-type classifier for single tokens.

The detector only flags tokens; it does not say what they are. Typed placeholders ([MEDICATION_1]) and
type-aware cells need a type, so this module trains a character n-gram logistic regression on the
tokens of the English training split (most frequent gold label per token, 'O' included). It never sees
test-split labels or the generator's lexicon.
"""
from collections import Counter, defaultdict

import numpy as np

PLACEHOLDER = {"FIRST": "FIRST_NAME", "LAST": "SURNAME", "MED": "MEDICATION", "CONDITION": "CONDITION",
               "DOB": "DATE_OF_BIRTH", "POSTCODE": "POSTCODE", "PHONE": "PHONE", "EMAIL": "EMAIL",
               "TOWN": "TOWN", "STREET": "STREET", "SALARY": "SALARY", "CARD": "CARD_NUMBER",
               "ACCOUNT": "ACCOUNT_NUMBER", "SORT": "SORT_CODE", "NHS": "NHS_NUMBER", "PASSWORD": "PASSWORD",
               "O": "ENTITY"}


class Typer:
    def __init__(self, recs):
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import LogisticRegression
        lab = defaultdict(Counter)
        for r in recs:
            if r["split"] == "train" and r["lang"] == "en":
                for t, l in zip(r["tokens"], r["labels"]):
                    lab[t][l] += 1
        self.seen = {t: c.most_common(1)[0][0] for t, c in lab.items()}
        X = sorted(self.seen)
        self.hv = HashingVectorizer(analyzer="char_wb", ngram_range=(1, 4), n_features=2 ** 18,
                                    alternate_sign=False, norm="l2")
        self.clf = LogisticRegression(max_iter=2000, C=4.0).fit(self.hv.transform(X), [self.seen[t] for t in X])
        self._cache = {}

    def predict(self, tokens):
        """Type of each token; tokens are classified from their characters only (also those seen in training,
        so that the classifier is applied the same way to every token)."""
        todo = [t for t in set(tokens) if t not in self._cache]
        if todo:
            for t, p in zip(todo, self.clf.predict(self.hv.transform(todo))):
                self._cache[t] = p
        return [self._cache[t] for t in tokens]

    def placeholder(self, token):
        return PLACEHOLDER.get(self.predict([token])[0], "ENTITY")
