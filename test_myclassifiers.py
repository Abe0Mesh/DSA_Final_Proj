import numpy as np

from mysklearn import myutils as my
from mysklearn.myclassifiers import (
    MyDecisionTreeClassifier,
    MyRandomForestClassifier,
)

# Interview dataset (PA7 / lecture example)
X_train_interview = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"],
]
y_train_interview = [
    "False", "False", "True", "True", "True", "False", "True",
    "False", "True", "True", "True", "True", "True", "False",
]

tree_interview = [
    "Attribute", "att0",
    ["Value", "Junior",
        ["Attribute", "att3",
            ["Value", "no", ["Leaf", "True", 3, 5]],
            ["Value", "yes", ["Leaf", "False", 2, 5]],
        ],
    ],
    ["Value", "Mid", ["Leaf", "True", 4, 14]],
    ["Value", "Senior",
        ["Attribute", "att2",
            ["Value", "no", ["Leaf", "False", 3, 5]],
            ["Value", "yes", ["Leaf", "True", 2, 5]],
        ],
    ],
]

# iPhone purchases dataset (PA7 / LA6)
X_train_iphone = [
    [1, 3, "fair"],
    [1, 3, "excellent"],
    [2, 3, "fair"],
    [2, 2, "fair"],
    [2, 1, "fair"],
    [2, 1, "excellent"],
    [2, 1, "excellent"],
    [1, 2, "fair"],
    [1, 1, "fair"],
    [2, 2, "fair"],
    [1, 2, "excellent"],
    [2, 2, "excellent"],
    [2, 3, "fair"],
    [2, 2, "excellent"],
    [2, 3, "fair"],
]
y_train_iphone = [
    "no", "no", "yes", "yes", "yes", "no", "yes", "no",
    "yes", "yes", "yes", "yes", "yes", "no", "yes",
]


def test_compute_random_subset():
    attrs = ["att0", "att1", "att2", "att3"]
    rng = np.random.RandomState(42)

    subset = my.compute_random_subset(attrs, 2, rng=rng)
    assert len(subset) == 2
    assert len(set(subset)) == 2
    assert set(subset).issubset(set(attrs))

    full_subset = my.compute_random_subset(attrs, 10, rng=rng)
    assert set(full_subset) == set(attrs)


def test_decision_tree_classifier_fit():
    dt_interview = MyDecisionTreeClassifier()
    dt_interview.fit(X_train_interview, y_train_interview)
    assert dt_interview.tree == tree_interview


def test_decision_tree_classifier_predict():
    dt_interview = MyDecisionTreeClassifier()
    dt_interview.fit(X_train_interview, y_train_interview)
    X_test_interview = [
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"],
        ["Mid", "R", "no", "yes"],
        ["Senior", "Python", "no", "no"],
    ]
    assert dt_interview.predict(X_test_interview) == ["True", "False", "True", "False"]

    # Unseen attribute value should return the default_label fallback
    assert my.tdidt_predict(dt_interview.tree, ["Intern", "Java", "no", "no"], default_label="True") == "True"

    dt_iphone = MyDecisionTreeClassifier()
    dt_iphone.fit(X_train_iphone, y_train_iphone)
    assert dt_iphone.predict([[2, 2, "fair"], [1, 1, "excellent"]]) == ["yes", "yes"]


def test_random_forest_classifier_fit():
    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf.fit(X_train_interview, y_train_interview)

    assert len(rf.trees) == 7
    for tree in rf.trees:
        assert tree[0] in ("Attribute", "Leaf")

    # Different hyperparameter setting (default F=sqrt(4)=2)
    rf_small = MyRandomForestClassifier(N=10, M=3, F=None, random_state=7)
    rf_small.fit(X_train_interview, y_train_interview)
    assert len(rf_small.trees) == 3


def test_random_forest_classifier_predict():
    rf1 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf1.fit(X_train_interview, y_train_interview)

    X_test = [
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Senior", "Java", "no", "no"],
    ]
    preds1 = rf1.predict(X_test)
    assert len(preds1) == len(X_test)
    assert set(preds1).issubset({"True", "False"})

    rf2 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf2.fit(X_train_interview, y_train_interview)
    assert rf2.predict(X_test) == preds1

    train_preds = rf1.predict(X_train_interview)
    accuracy = sum(p == y for p, y in zip(train_preds, y_train_interview)) / len(y_train_interview)
    assert accuracy >= 0.8
