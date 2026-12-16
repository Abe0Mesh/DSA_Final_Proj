from mysklearn.mypytable import MyPyTable
from mysklearn import myutils as my
from mysklearn import myevaluation

# Load dataset
table = MyPyTable()
table.load_from_file("cleaning/candy_classification.csv")

feature_names = table.column_names[4:]
X = [row[4:] for row in table.data]
y = table.get_column("candy_type")

# Original selected features
removed_features = [
    "contains_pectin",
    "contains_peanuts",
    "contains_corn_syrup",
    "fiber_100g"
]

selected_features = [
    name for name in feature_names
    if name not in removed_features
]

# Remove cocoa
without_cocoa = [
    name for name in selected_features
    if name != "contains_cocoa"
]

# Same stratified split as the notebook
X_train, X_test, y_train, y_test = myevaluation.stratified_train_test_split(
    X, y, test_size=1/3, random_state=42
)

# Evaluate classifiers
classifiers = [
    ("KNN", 3),
    ("Naive Bayes", 3),
    ("Random Forest", (100, 20, 2))
]

for classifier, parameter in classifiers:
    print("\n" + classifier)

    for name, features in [
        ("With Cocoa (12 predictors)", selected_features),
        ("Without Cocoa (11 predictors)", without_cocoa)
    ]:
        accuracy, predictions = my.evaluate_classifier(
            X_train, X_test, y_train, y_test,
            feature_names, features, classifier, parameter
        )

        print(f"{name}: {accuracy * 100:.2f}%")