import numpy as np

from mysklearn import myevaluation
from mysklearn import myutils as my


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train

        available_attributes = []
        attribute_domains = {}

        for i in range(len(X_train[0])):
            attribute = "att" + str(i)
            available_attributes.append(attribute)

            values = []

            for instance in X_train:
                if instance[i] not in values:
                    values.append(instance[i])

            attribute_domains[attribute] = sorted(values)

        instances = []

        for i in range(len(X_train)):
            instances.append(X_train[i] + [y_train[i]])

        self.tree = my.tdidt(instances, available_attributes, attribute_domains)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []

        for instance in X_test:
            prediction = my.tdidt_predict(self.tree, instance)
            y_predicted.append(prediction)

        return y_predicted

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        def print_rules(tree, conditions):
            if tree[0] == "Leaf":
                print("IF " + " AND ".join(conditions) +
                    " THEN " + class_name + " = " + str(tree[1]))
                return

            attribute = tree[1]
            index = int(attribute[3:])

            if attribute_names is not None:
                attribute = attribute_names[index]

            for branch in tree[2:]:
                condition = attribute + " == " + str(branch[1])
                print_rules(branch[2], conditions + [condition])

        print_rules(self.tree, [])

    # BONUS method
    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
        """BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
        its DOT graph language (produces .dot and .pdf files).

        Args:
            dot_fname(str): The name of the .dot output file.
            pdf_fname(str): The name of the .pdf output file generated from the .dot file.
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).

        Notes:
            Graphviz: https://graphviz.org/
            DOT language: https://graphviz.org/doc/info/lang.html
            You will need to install graphviz in the Docker container as shown in class to complete this method.
        """
        pass # TODO: (BONUS) fix this



class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): Number of k neighbors.
        X_train(list of list): Training instances.
        y_train(list): Training class labels.

    Notes:
        Assumes data has been properly normalized before use.
    """

    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Stores the training instances and class labels."""
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closest neighbors of each test instance.

        Returns:
            distances(list of list): Nearest neighbor distances.
            neighbor_indices(list of list): Nearest neighbor indices.
        """
        distances = []
        neighbor_indices = []

        for test in X_test:
            neighbors = []

            for i, train in enumerate(self.X_train):
                dist = sum((test[j] - train[j]) ** 2
                           for j in range(len(test))) ** 0.5
                neighbors.append((dist, i))

            neighbors.sort()
            closest = neighbors[:self.n_neighbors]

            distances.append([item[0] for item in closest])
            neighbor_indices.append([item[1] for item in closest])

        return distances, neighbor_indices

    def predict(self, X_test):
        """Predicts class labels using majority voting."""
        y_pred_vals = []
        y = self.y_train
        neighbors = self.kneighbors(X_test)[1]

        for i in range(len(neighbors)):
            mc_val = []

            for j in neighbors[i]:
                mc_val.append(y[j])

            y_pred_vals.append(max(set(mc_val), key=mc_val.count))

        return y_pred_vals



class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(dict): Prior probabilities for each class label.
        conditionals(dict): Conditional probabilities for each
            attribute value and class label.
    """

    def __init__(self):
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Computes prior and conditional probabilities."""
        total_att = len(X_train[0])

        self.priors = {}
        self.conditionals = {}

        # Calculate priors
        for label in set(y_train):
            self.priors[label] = y_train.count(label) / len(y_train)

        # Calculate conditionals
        for label in set(y_train):

            self.conditionals[label] = {}

            for x in range(total_att):

                self.conditionals[label][x] = {}

                for value in set(row[x] for row in X_train):

                    count = 0

                    for i in range(len(X_train)):
                        if y_train[i] == label and X_train[i][x] == value:
                            count += 1

                    self.conditionals[label][x][value] = count / y_train.count(label)

    def predict(self, X_test):
        """Predicts class labels using prior and conditional probabilities."""
        predictions = []

        # Loop through each test instance
        for instance in X_test:

            class_scores = {}

            # Calculate a score for each class
            for label in self.priors:

                probability = self.priors[label]

                # Multiply by each conditional probability
                for x in range(len(instance)):

                    value = instance[x]

                    conditional = self.conditionals[label][x].get(value, 0)

                    probability *= conditional

                class_scores[label] = probability

            # Find the class with the highest score
            predicted_class = max(class_scores, key=class_scores.get)

            predictions.append(predicted_class)

        return predictions


class MyRandomForestClassifier:
    """Represents a Random Forest classifier built from an ensemble of TDIDT trees.

    Attributes:
        N(int): Number of candidate trees to generate via bootstrap sampling.
        M(int): Number of top-performing trees (by OOB accuracy) to keep.
        F(int or None): Number of random attributes considered at each tree split.
            Defaults to int(sqrt(n_features)) if None.
        random_state(int or None): Seed for reproducible bootstrap and attribute sampling.
        trees(list): The M selected decision trees.
    """

    def __init__(self, N=20, M=7, F=None, random_state=None):
        self.N = N
        self.M = M
        self.F = F
        self.random_state = random_state
        self.X_train = None
        self.y_train = None
        self.trees = None
        self.default_label = None

    def fit(self, X_train, y_train):
        """Builds N trees on bootstrap samples, scores each on OOB data, and keeps the top M."""
        self.X_train = X_train
        self.y_train = y_train

        label_rows = []
        for y in y_train:
            label_rows.append([y])
        self.default_label = my.majority_vote(label_rows)

        n_features = len(X_train[0])
        if self.F is None:
            f_val = max(1, int(np.sqrt(n_features)))
        else:
            f_val = self.F

        available_attributes = []
        attribute_domains = {}
        for i in range(n_features):
            attribute = "att" + str(i)
            available_attributes.append(attribute)
            values = []
            for row in X_train:
                if row[i] not in values:
                    values.append(row[i])
            attribute_domains[attribute] = sorted(values)

        rng = np.random.RandomState(self.random_state)
        candidates = []

        for i in range(self.N):
            if self.random_state is None:
                boot_seed = None
            else:
                boot_seed = self.random_state + i

            X_bag, X_oob, y_bag, y_oob = myevaluation.bootstrap_sample(
                X_train, y_train, random_state=boot_seed
            )

            instances = []
            for j in range(len(X_bag)):
                instances.append(X_bag[j] + [y_bag[j]])

            tree = my.tdidt(
                instances,
                available_attributes.copy(),
                attribute_domains,
                F=f_val,
                rng=rng,
            )

            if len(X_oob) > 0:
                y_oob_pred = []
                for inst in X_oob:
                    pred = my.tdidt_predict(tree, inst, default_label=self.default_label)
                    y_oob_pred.append(pred)
                oob_acc = myevaluation.accuracy_score(y_oob, y_oob_pred)
            else:
                oob_acc = 0.0

            candidates.append((oob_acc, -i, tree))

        candidates.sort(reverse=True)
        keep_count = min(self.M, len(candidates))
        self.trees = []
        for i in range(keep_count):
            self.trees.append(candidates[i][2])

    def predict(self, X_test):
        """Predicts class labels for X_test using simple majority voting across the M trees."""
        predictions = []
        for instance in X_test:
            votes = []
            for tree in self.trees:
                pred = my.tdidt_predict(tree, instance, default_label=self.default_label)
                votes.append([pred])
            predictions.append(my.majority_vote(votes))
        return predictions
