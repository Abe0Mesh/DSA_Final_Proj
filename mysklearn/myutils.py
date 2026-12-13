import numpy as np

def compute_entropy(instances):
    """
    Calculate the entropy of a group of instances using their class labels.

    Args:
        instances: List of instances with the class label in the last column.

    Returns:
        float: Entropy of the instances.
    """

    class_dict = {}
    for i in instances:
        label = i[-1]

        if label in class_dict:
            class_dict[label] +=1

        else:
            class_dict[label] = 1

    entropy_dict = {}

    for key, value in class_dict.items():
        entropy_dict[key] = (value/len(instances))

    entropy = 0

    for value in entropy_dict.values():
        entropy -= value * np.log2(value)

    return entropy
        


def partition_instances(instances, attribute, attribute_domains):
    """
    Partition instances into groups based on their value for an attribute.
    Include empty partitions for values in the attribute's domain.

    Args:
        instances: List of instances.
        attribute: Attribute to partition on (e.g., "att0").
        attribute_domains: Dictionary mapping attributes to possible values.

    Returns:
        dict: Attribute values as keys and lists of instances as values.
    """
    partition_dict = {}

    for value in attribute_domains[attribute]:
        partition_dict[value] = []

    index = int(attribute[3:])

    for instance in instances:
        val = instance[index]
        partition_dict[val].append(instance)

    return partition_dict



def compute_random_subset(values, num_values, rng=None):
    """Select num_values unique items randomly from values without replacement."""
    if num_values >= len(values):
        return list(values)
    if rng is None:
        indices = np.random.choice(len(values), size=num_values, replace=False)
    else:
        indices = rng.choice(len(values), size=num_values, replace=False)
    return [values[i] for i in indices]


def select_attribute(instances, available_attributes, attribute_domains, F=None, rng=None):
    """
    Calculate the weighted entropy for each candidate attribute (or a random
    subset of size F) and select the attribute with the lowest weighted entropy.

    Args:
        instances: List of instances.
        available_attributes: List of attributes not yet split on.
        attribute_domains: Dictionary mapping attributes to possible values.
        F: Optional number of random attributes to consider at this node.
        rng: Optional numpy RandomState for reproducible random selection.

    Returns:
        str: Attribute with the lowest weighted entropy.
    """
    candidates = available_attributes if F is None else compute_random_subset(available_attributes, F, rng=rng)
    weighted_ents = {}

    for attribute in candidates:
        p = partition_instances(instances, attribute, attribute_domains)

        weight_ent = 0

        for att in p.values():
            if len(att) > 0:
                ent = compute_entropy(att)
                weight_ent += (len(att) / len(instances)) * ent

        weighted_ents[attribute] = weight_ent

    return min(weighted_ents, key=weighted_ents.get)
        


def all_same_class(instances):
    """
    Determine whether all instances have the same class label.

    Args:
        instances: List of instances.

    Returns:
        bool: True if all class labels are the same, False otherwise.
    """
    class_label = []
    for instance in instances:
        class_label.append(instance[-1])

    for i in class_label:
        if i != class_label[0]:
            return False
        else:
            continue

    return True

def majority_vote(instances):
    """
    Find the most frequently occurring class label.
    Break ties by choosing the alphabetically first class label.

    Args:
        instances: List of instances.

    Returns:
        str: Majority class label.
    """
    class_dict = {}
    for i in instances:
        label = i[-1]

        if label in class_dict:
            class_dict[label] +=1

        else:
            class_dict[label] = 1

    majority_class_label = None
    highest_count = 0

    for key, val in sorted(class_dict.items()):
        if val > highest_count:
            highest_count = val
            majority_class_label = key

        else:
            continue

    return majority_class_label




def tdidt(instances, available_attributes, attribute_domains, F=None, rng=None):
    """
    Recursively construct a decision tree by selecting attributes,
    partitioning instances, and checking the three base cases:
        1. All instances have the same class label.
        2. No attributes remain (clash).
        3. An empty partition occurs (backtrack).

    Args:
        instances: List of instances.
        available_attributes: List of attributes not yet split on.
        attribute_domains: Dictionary mapping attributes to possible values.
        F: Optional number of random attributes to consider at each split.
        rng: Optional numpy RandomState for reproducible random selection.

    Returns:
        list: Decision tree in nested list representation.
    """
    split_att = select_attribute(instances, available_attributes, attribute_domains, F=F, rng=rng)

    tree = ["Attribute", split_att]

    available_attributes.remove(split_att)

    partitions = partition_instances(instances, split_att, attribute_domains)

    for value, partition in sorted(partitions.items()):
        value_subtree = ["Value", value]

        # Case 1: Empty partition (backtrack)
        if len(partition) == 0:
            leaf = ["Leaf", majority_vote(instances), 0, len(instances)]
            value_subtree.append(leaf)

        # Case 2: All instances have the same class
        elif all_same_class(partition):
            leaf = ["Leaf", partition[0][-1], len(partition), len(instances)]
            value_subtree.append(leaf)

        # Case 3: No attributes remain (clash)
        elif len(available_attributes) == 0:
            leaf = ["Leaf", majority_vote(partition), len(partition), len(instances)]
            value_subtree.append(leaf)

        # Otherwise, recursively split again
        else:
            subtree = tdidt(partition, available_attributes.copy(), attribute_domains, F=F, rng=rng)
            value_subtree.append(subtree)

        tree.append(value_subtree)

    return tree



def tdidt_predict(tree, instance, default_label=None):
    """
    Recursively traverse a decision tree using an instance's attribute
    values until a leaf node is reached.

    Args:
        tree: Decision tree in nested list representation.
        instance: A single test instance without a class label.
        default_label: Fallback label if an unseen attribute value is encountered.

    Returns:
        str: Predicted class label.
    """

    if tree[0] == "Leaf":
        return tree[1]

    attribute = tree[1]
    index = int(attribute[3:])

    for branch in tree[2:]:
        if branch[1] == instance[index]:
            return tdidt_predict(branch[2], instance, default_label=default_label)

    return default_label
        


def handle_missing_values(X_train, X_test, features):
    """Replace missing nutritional values with the training median
    and missing ingredient values with -1.
    """

    X_train = [row.copy() for row in X_train]
    X_test = [row.copy() for row in X_test]

    for i, name in enumerate(features):

        if name.startswith("contains_"):
            replacement = -1

        else:
            values = [row[i] for row in X_train
                      if row[i] not in ["NA", ""]]

            replacement = np.median(values)

        for dataset in [X_train, X_test]:
            for row in dataset:
                if row[i] in ["NA", ""]:
                    row[i] = replacement

    return X_train, X_test



def select_features(X_data, feature_names, features):
    """Select the specified attributes from a dataset."""

    indices = [feature_names.index(name) for name in features]

    return [[row[i] for i in indices] for row in X_data]


def normalize_data(X_train, X_test, features):
    """Perform min-max normalization using the training data."""

    X_train = np.array(X_train, dtype=float)
    X_test = np.array(X_test, dtype=float)

    for i, name in enumerate(features):

        if name.startswith("contains_"):
            X_train[X_train[:, i] == -1, i] = 0.5
            X_test[X_test[:, i] == -1, i] = 0.5

        else:
            minimum = X_train[:, i].min()
            maximum = X_train[:, i].max()

            if maximum != minimum:
                X_train[:, i] = (X_train[:, i] - minimum) / (maximum - minimum)
                X_test[:, i] = (X_test[:, i] - minimum) / (maximum - minimum)

            else:
                X_train[:, i] = 0
                X_test[:, i] = 0

    return X_train.tolist(), X_test.tolist()


def discretize_data(X_train, X_test, features, n_bins=3):
    """Discretize numerical attributes using training percentiles."""

    X_train = [row.copy() for row in X_train]
    X_test = [row.copy() for row in X_test]

    for i, name in enumerate(features):

        if not name.startswith("contains_"):

            values = [row[i] for row in X_train]

            cutoffs = np.percentile(
                values, [100 * j / n_bins for j in range(1, n_bins)]
            )

            for dataset in [X_train, X_test]:
                for row in dataset:
                    row[i] = int(sum(row[i] > cutoff for cutoff in cutoffs))

    return X_train, X_test


def prepare_data(X_train, X_test, features, classifier, parameter):
    """Handle missing values and preprocess data for a classifier."""

    X_train, X_test = handle_missing_values(
        X_train, X_test, features
    )

    if classifier == "KNN":
        X_train, X_test = normalize_data(
            X_train, X_test, features
        )

    elif classifier == "Naive Bayes":
        X_train, X_test = discretize_data(
            X_train, X_test, features, parameter
        )

    elif classifier == "Random Forest":
        n_bins = parameter[3] if isinstance(parameter, tuple) and len(parameter) == 4 else 3
        X_train, X_test = discretize_data(
            X_train, X_test, features, n_bins
        )

    return X_train, X_test


def create_classifier(classifier, parameter):
    """Create the specified classifier."""

    from mysklearn.myclassifiers import MyKNeighborsClassifier
    from mysklearn.myclassifiers import MyNaiveBayesClassifier
    from mysklearn.myclassifiers import MyRandomForestClassifier

    if classifier == "KNN":
        return MyKNeighborsClassifier(n_neighbors=parameter)

    elif classifier == "Naive Bayes":
        return MyNaiveBayesClassifier()

    elif classifier == "Random Forest":
        N, M, F = parameter[:3]
        return MyRandomForestClassifier(N=N, M=M, F=F, random_state=42)

    raise ValueError("Unknown classifier")


def tune_classifier(X_train, y_train, feature_names,
                    feature_subsets, classifier, parameters, n_runs=5):
    """Evaluate different feature subsets and classifier parameters."""

    from mysklearn import myevaluation

    results = {}

    for name, features in feature_subsets.items():

        X_sub = select_features(X_train, feature_names, features)

        for parameter in parameters:

            accuracies = []

            for seed in range(n_runs):

                X_tr, X_val, y_tr, y_val = myevaluation.stratified_train_test_split(
                    X_sub, y_train, test_size=1/3, random_state=seed
                )

                X_tr, X_val = prepare_data(
                    X_tr, X_val, features, classifier, parameter
                )

                model = create_classifier(classifier, parameter)
                model.fit(X_tr, y_tr)

                predictions = model.predict(X_val)

                accuracy = myevaluation.accuracy_score(y_val, predictions)

                accuracies.append(accuracy)

            results[(name, parameter)] = accuracies

    return results


def display_tuning_results(results, parameter_name):
    """Display mean validation accuracy and standard deviation."""

    from mysklearn.mypytable import MyPyTable

    rows = []

    for (name, parameter), accuracies in results.items():

        rows.append([
            name,
            parameter,
            round(np.mean(accuracies) * 100, 2),
            round(np.std(accuracies) * 100, 2)
        ])

    rows.sort(key=lambda row: row[2], reverse=True)

    result_table = MyPyTable(
        ["Feature Subset", parameter_name,
         "Mean Accuracy (%)", "Std Dev (%)"],
        rows
    )

    result_table.pretty_print()

    return result_table


def get_best_parameters(results):
    """Return the feature subset and parameter with the highest accuracy."""

    return max(results, key=lambda key: np.mean(results[key]))


def evaluate_classifier(X_train, X_test, y_train, y_test,
                        feature_names, features, classifier, parameter):
    """Train and evaluate a classifier using the reserved test set."""

    from mysklearn import myevaluation

    X_train = select_features(X_train, feature_names, features)
    X_test = select_features(X_test, feature_names, features)

    X_train, X_test = prepare_data(
        X_train, X_test, features, classifier, parameter
    )

    model = create_classifier(classifier, parameter)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = myevaluation.accuracy_score(y_test, predictions)

    return accuracy, predictions


def display_confusion_matrix(y_test, predictions, classes):
    """Generate and display a confusion matrix."""

    from mysklearn import myevaluation
    from mysklearn.mypytable import MyPyTable

    matrix = myevaluation.confusion_matrix(
        y_test, predictions, classes
    )

    rows = [[classes[i]] + matrix[i] for i in range(len(classes))]

    matrix_table = MyPyTable(
        ["Actual / Predicted"] + classes,
        rows
    )

    matrix_table.pretty_print()

    return matrix_table


def plot_tuning_results(results, feature_subsets, parameters,
                        parameter_name, classifier, figure_number):
    """Visualize classification accuracy across parameter settings."""

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))

    is_tuple = len(parameters) > 0 and isinstance(parameters[0], tuple)
    x_vals = list(range(len(parameters))) if is_tuple else parameters
    x_labels = [f"M={p[1]}, F={p[2]}" for p in parameters] if is_tuple else parameters

    for name in feature_subsets:

        accuracies = [
            np.mean(results[(name, p)]) * 100
            for p in parameters
        ]

        plt.plot(x_vals, accuracies, marker="o", label=name)

    plt.xlabel(parameter_name)
    plt.ylabel("Mean Validation Accuracy (%)")
    plt.title(classifier + " Parameter Tuning")
    plt.xticks(x_vals, x_labels, rotation=45 if is_tuple else 0)
    plt.ylim(0, 100)
    plt.legend()

    plt.figtext(
        0.5, 0.02,
        f"Figure {figure_number}. {classifier} validation accuracy across parameter settings.",
        ha="center", fontsize=10
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.show()