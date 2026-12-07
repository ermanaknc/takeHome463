"""Frozen candidate models for Question 5.

The hyperparameters and decision thresholds were selected in Q2 (notebook 05) and Q4 (notebooks 12-13) by
cross-validation on the training partition. They are read from outputs/ and not changed in Q5.
"""
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessing import SEED, make_nb_preprocessor, make_preprocessor

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
CANDIDATES = ["Logistic Regression", "Naive Bayes", "Decision Tree", "Random Forest", "Gradient Boosting"]
# finalised models of Q2 and Q4 that are not Q5 candidates; evaluated on the test partition in Q5(e) only for reporting
OTHERS = ["k-NN", "AdaBoost", "Dummy"]
INNER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # same threshold-tuning folds as Q2/Q4


def load_selected(names=CANDIDATES):
    """Selected hyperparameters and thresholds (from Q2 and Q4) of the given models."""
    selected = {}
    for fname in ["q2_selected_params.json", "q4_selected_params.json"]:
        with open(OUTPUTS / fname) as f:
            selected.update(json.load(f))
    return {name: selected[name] for name in names}


def make_pipeline(name, params):
    """Preprocessing + model of one candidate with its selected hyperparameters."""
    base = {
        "Logistic Regression": (make_preprocessor(scale=True), LogisticRegression(max_iter=2000)),
        "Naive Bayes": (make_nb_preprocessor(), CategoricalNB()),
        "Decision Tree": (make_preprocessor(scale=False), DecisionTreeClassifier(random_state=SEED)),
        "Random Forest": (make_preprocessor(scale=False), RandomForestClassifier(random_state=SEED, n_jobs=1)),
        "Gradient Boosting": (make_preprocessor(scale=False), GradientBoostingClassifier(random_state=SEED)),
        "k-NN": (make_preprocessor(scale=True), KNeighborsClassifier()),
        "AdaBoost": (make_preprocessor(scale=False), AdaBoostClassifier(random_state=SEED)),
    }
    pre, model = base[name]
    pipe = Pipeline([("pre", pre), ("model", model)])
    return pipe.set_params(**params)


def tuned_candidate(name, selected):
    """Candidate whose threshold is tuned by inner CV on the data it is fitted on (used for cross-validation)."""
    return TunedThresholdClassifierCV(make_pipeline(name, selected[name]["params"]), scoring="f1_macro", cv=INNER_CV)


def frozen_candidate(name, selected):
    """Candidate with the frozen threshold selected on the training partition (used on validation and test)."""
    return FixedThresholdClassifier(make_pipeline(name, selected[name]["params"]),
                                    threshold=selected[name]["threshold"])


def frozen_model(name, selected):
    """Frozen candidate, or one of OTHERS; the majority-class Dummy has no threshold (as in Q2)."""
    if name == "Dummy":
        return DummyClassifier(strategy="most_frequent")
    return frozen_candidate(name, selected)
