import numpy as np

from mysklearn import myutils as my
from mysklearn.myclassifiers import (
    MyKNeighborsClassifier,
    MyNaiveBayesClassifier,
    MyDecisionTreeClassifier,
    MyRandomForestClassifier,
)


def test_kneighbors_classifier_kneighbors():
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    myNeigh = MyKNeighborsClassifier()
    myNeigh.fit(X_train_class_example1,y_train_class_example1)

    X_test = [[0.5, 0]]

    distances, indices = myNeigh.kneighbors(X_test)

    X_train2 = [[3,2],[6,6],[4,1],[4,4],[1,2],[2,0],[0,3],[1,6]]
    y_train2 = ["no","yes","no","no","yes","no","yes","yes"]

    myNeigh2 = MyKNeighborsClassifier()
    myNeigh2.fit(X_train2, y_train2)

    distances2, indices2 = myNeigh2.kneighbors([[5,4]])

    X_train3 = [[0.8,6.3],[1.4,8.1],[2.1,7.4],[2.6,14.3],[6.8,12.6],
                [8.8,9.8],[9.2,11.6],[10.8,9.6],[11.8,9.9],[12.4,6.5],
                [12.8,1.1],[14.0,19.9],[14.2,18.5],[15.6,17.4],[15.8,12.2],
                [16.6,6.7],[17.4,4.5],[18.2,6.9],[19.0,3.4],[19.6,11.1]]
    y_train3 = ["-","-","-","+","-","+","-","+","+","+",
                "-","-","-","-","-","+","+","+","-","+"]

    myNeigh3 = MyKNeighborsClassifier(n_neighbors=5)
    myNeigh3.fit(X_train3, y_train3)

    distances3, indices3 = myNeigh3.kneighbors([[9.1,11.0]])

    assert np.allclose(distances, [[0.17, 0.5, 0.5]])
    assert indices == [[2, 1, 3]]

    assert np.allclose(distances2, [[1, np.sqrt(5), np.sqrt(8)]])
    assert indices2 == [[3,1,0]]

    assert np.allclose(distances3, [[0.6083,1.2369,2.2023,2.8018,2.9155]], atol=0.0001)
    assert indices3 == [[6,5,7,4,8]]


def test_kneighbors_classifier_predict():

    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    X_train2 = [[3,2],[6,6],[4,1],[4,4],[1,2],[2,0],[0,3],[1,6]]
    y_train2 = ["no","yes","no","no","yes","no","yes","yes"]

    X_train3 = [[0.8,6.3],[1.4,8.1],[2.1,7.4],[2.6,14.3],[6.8,12.6],[8.8,9.8],
                [9.2,11.6],[10.8,9.6],[11.8,9.9],[12.4,6.5],[12.8,1.1],
                [14.0,19.9],[14.2,18.5],[15.6,17.4],[15.8,12.2],
                [16.6,6.7],[17.4,4.5],[18.2,6.9],[19.0,3.4],[19.6,11.1]]
    y_train3 = ["-","-","-","+","-","+","-","+","+","+","-","-","-","-","-","+","+","+","-","+"]

    myNeigh = MyKNeighborsClassifier()
    myNeigh.fit(X_train_class_example1,y_train_class_example1)

    myNeigh2 = MyKNeighborsClassifier()
    myNeigh2.fit(X_train2, y_train2)

    myNeigh3 = MyKNeighborsClassifier(n_neighbors=5)
    myNeigh3.fit(X_train3, y_train3)

    x_test1 = [[0.5, 0], [1, 1], [0, 0]]
    expected1 = ["good", "bad", "good"]

    x_test2 = [[5, 4], [1, 2], [4, 1]]
    expected2 = ["no", "yes", "no"]

    x_test3 = [[9.1, 11.0], [15, 17]]
    expected3 = ["+", "-"]

    pred1 = myNeigh.predict(x_test1)
    pred2 = myNeigh2.predict(x_test2)
    pred3 = myNeigh3.predict(x_test3)

    assert pred1 == expected1
    assert pred2 == expected2
    assert pred3 == expected3


def test_naive_bayes_classifier_fit():
    ######## Test case 1:

    # Step 1: Training data
    X_train = [
        [1, 5],
        [2, 6],
        [1, 5],
        [1, 5],
        [1, 6],
        [2, 6],
        [1, 5],
        [1, 6]
    ]

    y_train = [
        "yes", "yes", "no", "no",
        "yes", "no", "yes", "yes"
    ]

    # Step 2: Create and train classifier
    nb1 = MyNaiveBayesClassifier()
    nb1.fit(X_train, y_train)

    # Step 3: Expected prior probabilities
    expected_priors = {
        "yes": 5/8,
        "no": 3/8
    }

    # Step 4: Expected conditional probabilities
    expected_posteriors = {
        "yes": {
            0: {1: 4/5, 2: 1/5},
            1: {5: 2/5, 6: 3/5}
        },
        "no": {
            0: {1: 2/3, 2: 1/3},
            1: {5: 2/3, 6: 1/3}
        }
    }

    # Step 5: Compare actual vs expected
    assert nb1.priors == expected_priors
    
    for class_label in expected_posteriors:
        for attribute in expected_posteriors[class_label]:
            assert nb1.conditionals[class_label][attribute] == expected_posteriors[class_label][attribute]

    ###### Test Case 2:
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
        [2, 3, "fair"]
    ]
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", 
                      "yes", "yes", "yes", "yes", "no", "yes"]

    nb2 = MyNaiveBayesClassifier()
    nb2.fit(X_train_iphone, y_train_iphone)

    expected_priors = {
        "yes": 10/15,
        "no": 5/15
    }

    expected_posteriors = {
        "yes": {
            0: {1: 2/10, 2: 8/10},
            1: {1: 3/10, 2: 4/10, 3: 3/10},
            2: {"fair": 7/10, "excellent": 3/10}
        },
        "no": {
            0: {1: 3/5, 2: 2/5},
            1: {1: 1/5, 2: 2/5, 3: 2/5},
            2: {"fair": 2/5, "excellent": 3/5}
        }
    }

    assert nb2.priors == expected_priors
    
    for class_label in expected_posteriors:
        for attribute in expected_posteriors[class_label]:
            assert nb2.conditionals[class_label][attribute] == expected_posteriors[class_label][attribute]

    ###### Test Case 3:
    X_train_train = [
        ["weekday", "spring", "none", "none"],
        ["weekday", "winter", "none", "slight"],
        ["weekday", "winter", "none", "slight"],
        ["weekday", "winter", "high", "heavy"],
        ["saturday", "summer", "normal", "none"],
        ["weekday", "autumn", "normal", "none"],
        ["holiday", "summer", "high", "slight"],
        ["sunday", "summer", "normal", "none"],
        ["weekday", "winter", "high", "heavy"],
        ["weekday", "summer", "none", "slight"],
        ["saturday", "spring", "high", "heavy"],
        ["weekday", "summer", "high", "slight"],
        ["saturday", "winter", "normal", "none"],
        ["weekday", "summer", "high", "none"],
        ["weekday", "winter", "normal", "heavy"],
        ["saturday", "autumn", "high", "slight"],
        ["weekday", "autumn", "none", "heavy"],
        ["holiday", "spring", "normal", "slight"],
        ["weekday", "spring", "normal", "none"],
        ["weekday", "spring", "normal", "slight"]
    ]
    y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                    "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                    "very late", "on time", "on time", "on time", "on time", "on time"]

    nb3 = MyNaiveBayesClassifier()
    nb3.fit(X_train_train, y_train_train)

    expected_priors = {
        "on time": 14/20,
        "late": 2/20,
        "very late": 3/20,
        "cancelled": 1/20
    }

    expected_posteriors = {
        "on time": {
            0: {"weekday": 9/14, "saturday": 2/14, "sunday": 1/14, "holiday": 2/14},
            1: {"spring": 4/14, "summer": 6/14, "autumn": 2/14, "winter": 2/14},
            2: {"none": 5/14, "normal": 5/14, "high": 4/14},
            3: {"none": 5/14, "slight": 8/14, "heavy": 1/14}
        },

        "late": {
            0: {"weekday": 1/2, "saturday": 1/2, "sunday": 0, "holiday": 0},
            1: {"spring": 0, "summer": 0, "autumn": 0, "winter": 2/2},
            2: {"none": 0, "normal": 1/2, "high": 1/2},
            3: {"none": 1/2, "slight": 0, "heavy": 1/2}
        },

        "very late": {
            0: {"weekday": 3/3, "saturday": 0, "sunday": 0, "holiday": 0},
            1: {"spring": 0, "summer": 0, "autumn": 1/3, "winter": 2/3},
            2: {"none": 0, "normal": 2/3, "high": 1/3},
            3: {"none": 1/3, "slight": 0, "heavy": 2/3}
        },

        "cancelled": {
            0: {"weekday": 0, "saturday": 1/1, "sunday": 0, "holiday": 0},
            1: {"spring": 1/1, "summer": 0, "autumn": 0, "winter": 0},
            2: {"none": 0, "normal": 0, "high": 1/1},
            3: {"none": 0, "slight": 0, "heavy": 1/1}
        }
    }
    assert nb3.priors == expected_priors

    for class_label in expected_posteriors:
        for attribute in expected_posteriors[class_label]:
            assert nb3.conditionals[class_label][attribute] == expected_posteriors[class_label][attribute]


def test_naive_bayes_classifier_predict():
    ######## Test case 1:
    
    # Step 1: Training data
    X_train = [
        [1, 5],
        [2, 6],
        [1, 5],
        [1, 5],
        [1, 6],
        [2, 6],
        [1, 5],
        [1, 6]
    ]

    y_train = [
        "yes", "yes", "no", "no",
        "yes", "no", "yes", "yes"
    ]

    # Step 2: Create and train classifier
    nb1 = MyNaiveBayesClassifier()
    nb1.fit(X_train, y_train)

    x_test1 = [[1,5]]
    y_pred1 = nb1.predict(x_test1)

    expected1 = ["yes"]

    assert y_pred1 == expected1


    ###### Test Case 2:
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
        [2, 3, "fair"]
    ]
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", 
                        "yes", "yes", "yes", "yes", "no", "yes"]

    nb2 = MyNaiveBayesClassifier()
    nb2.fit(X_train_iphone, y_train_iphone)

    x_test2 = [
        [2, 2, "fair"],
        [1, 1, "excellent"]
    ]

    y_pred2 = nb2.predict(x_test2)

    expected2 = ["yes", "no"]

    assert y_pred2 == expected2


    ###### Test Case 3:
    X_train_train = [
        ["weekday", "spring", "none", "none"],
        ["weekday", "winter", "none", "slight"],
        ["weekday", "winter", "none", "slight"],
        ["weekday", "winter", "high", "heavy"],
        ["saturday", "summer", "normal", "none"],
        ["weekday", "autumn", "normal", "none"],
        ["holiday", "summer", "high", "slight"],
        ["sunday", "summer", "normal", "none"],
        ["weekday", "winter", "high", "heavy"],
        ["weekday", "summer", "none", "slight"],
        ["saturday", "spring", "high", "heavy"],
        ["weekday", "summer", "high", "slight"],
        ["saturday", "winter", "normal", "none"],
        ["weekday", "summer", "high", "none"],
        ["weekday", "winter", "normal", "heavy"],
        ["saturday", "autumn", "high", "slight"],
        ["weekday", "autumn", "none", "heavy"],
        ["holiday", "spring", "normal", "slight"],
        ["weekday", "spring", "normal", "none"],
        ["weekday", "spring", "normal", "slight"]
    ]
    y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                    "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                    "very late", "on time", "on time", "on time", "on time", "on time"]

    nb3 = MyNaiveBayesClassifier()
    nb3.fit(X_train_train, y_train_train)

    x_test3 = [
    ["weekday", "winter", "high", "heavy"],
    ["weekday", "summer", "high", "heavy"],
    ["sunday", "summer", "normal", "slight"]
]

    y_pred3 = nb3.predict(x_test3)

    expected3 = ["very late", "on time", "on time"]

    assert y_pred3 == expected3


def test_decision_tree_classifier_fit():
    x_train1 = [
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
    ["Junior", "Python", "no", "yes"]
    ]

    y_train1 = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", 
               "True", "True", "True", "False"]


    actual_tree1 = tree_interview = \
        ["Attribute", "att0",
            ["Value", "Junior", 
                ["Attribute", "att3",
                    ["Value", "no", 
                        ["Leaf", "True", 3, 5]
                    ],
                    ["Value", "yes", 
                        ["Leaf", "False", 2, 5]
                    ]
                ]
            ],
            ["Value", "Mid",
                ["Leaf", "True", 4, 14]
            ],
            ["Value", "Senior",
                ["Attribute", "att2",
                    ["Value", "no",
                        ["Leaf", "False", 3, 5]
                    ],
                    ["Value", "yes",
                        ["Leaf", "True", 2, 5]
                    ]
                ]
            ]
        ]

    # standing, job_status, credit_rating
    x_train2 = [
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
        [2, 3, "fair"]
    ]

    y_train2 = [
        "no", "no", "yes", "yes", "yes",
        "no", "yes", "no", "yes", "yes",
        "yes", "yes", "yes", "no", "yes"
    ]

    actual_tree2 = [
        "Attribute", "att0",
        ["Value", 1,
            ["Attribute", "att1",
                ["Value", 1,
                    ["Leaf", "yes", 1, 5]
                ],
                ["Value", 2,
                    ["Attribute", "att2",
                        ["Value", "excellent",
                            ["Leaf", "yes", 1, 2]
                        ],
                        ["Value", "fair",
                            ["Leaf", "no", 1, 2]
                        ]
                    ]
                ],
                ["Value", 3,
                    ["Leaf", "no", 2, 5]
                ]
            ]
        ],
        ["Value", 2,
            ["Attribute", "att2",
                ["Value", "excellent",
                    ["Leaf", "no", 4, 4]
                ],
                ["Value", "fair",
                    ["Leaf", "yes", 6, 10]
                ]
            ]
        ]
    ]


    pred_tree1 = MyDecisionTreeClassifier()
    pred_tree1.fit(x_train1, y_train1)

    pred_tree2 = MyDecisionTreeClassifier()
    pred_tree2.fit(x_train2, y_train2)

    assert pred_tree1.tree == actual_tree1

    assert pred_tree2.tree == actual_tree2


def test_decision_tree_classifier_predict():
    x_train1 = [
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
        ["Junior", "Python", "no", "yes"]
    ]

    y_train1 = [
        "False", "False", "True", "True", "True",
        "False", "True", "False", "True", "True",
        "True", "True", "True", "False"
    ]

    x_test1 = [
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"]
    ]

    actual_predictions1 = ["True", "False"]

    x_train2 = [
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
        [2, 3, "fair"]
    ]

    y_train2 = [
        "no", "no", "yes", "yes", "yes",
        "no", "yes", "no", "yes", "yes",
        "yes", "yes", "yes", "no", "yes"
    ]

    x_test2 = [
        [2, 2, "fair"],
        [1, 1, "excellent"]
    ]

    actual_predictions2 = ["yes", "yes"]

    clf1 = MyDecisionTreeClassifier()
    clf1.fit(x_train1, y_train1)
    predictions1 = clf1.predict(x_test1)

    clf2 = MyDecisionTreeClassifier()
    clf2.fit(x_train2, y_train2)
    predictions2 = clf2.predict(x_test2)

    
    assert predictions1 == actual_predictions1
    assert predictions2 == actual_predictions2


def test_compute_random_subset():
    attrs = ["att0", "att1", "att2", "att3"]
    rng = np.random.RandomState(42)

    subset = my.compute_random_subset(attrs, 2, rng=rng)
    assert len(subset) == 2
    assert len(set(subset)) == 2
    assert set(subset).issubset(set(attrs))

    full_subset = my.compute_random_subset(attrs, 10, rng=rng)
    assert set(full_subset) == set(attrs)


def test_random_forest_classifier_fit():
    x_train = [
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
    y_train = [
        "False", "False", "True", "True", "True", "False", "True",
        "False", "True", "True", "True", "True", "True", "False",
    ]

    rf = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf.fit(x_train, y_train)
    assert len(rf.trees) == 7
    for tree in rf.trees:
        assert tree[0] in ("Attribute", "Leaf")

    rf_small = MyRandomForestClassifier(N=10, M=3, F=None, random_state=7)
    rf_small.fit(x_train, y_train)
    assert len(rf_small.trees) == 3


def test_random_forest_classifier_predict():
    x_train = [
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
    y_train = [
        "False", "False", "True", "True", "True", "False", "True",
        "False", "True", "True", "True", "True", "True", "False",
    ]

    rf1 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf1.fit(x_train, y_train)

    x_test = [
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Senior", "Java", "no", "no"],
    ]
    preds1 = rf1.predict(x_test)
    assert len(preds1) == len(x_test)
    assert set(preds1).issubset({"True", "False"})

    rf2 = MyRandomForestClassifier(N=20, M=7, F=2, random_state=42)
    rf2.fit(x_train, y_train)
    assert rf2.predict(x_test) == preds1

    train_preds = rf1.predict(x_train)
    accuracy = sum(p == y for p, y in zip(train_preds, y_train)) / len(y_train)
    assert accuracy >= 0.8

