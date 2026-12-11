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



def select_attribute(instances, available_attributes, attribute_domains):
    """
    Calculate the weighted entropy for each available attribute and
    select the attribute with the lowest weighted entropy.

    Args:
        instances: List of instances.
        available_attributes: List of attributes not yet split on.
        attribute_domains: Dictionary mapping attributes to possible values.

    Returns:
        str: Attribute with the lowest weighted entropy.
    """
    weighted_ents = {}

    for attribute in available_attributes:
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




def tdidt(instances, available_attributes, attribute_domains):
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

    Returns:
        list: Decision tree in nested list representation.
    """
    split_att = select_attribute(instances, available_attributes, attribute_domains)

    tree = ["Attribute", split_att]

    available_attributes.remove(split_att)

    partitions = partition_instances(instances, split_att, attribute_domains)

    for value, partition in sorted(partitions.items()):
        value_subtree = ["Value", value]

        # Case 1: Empty partition (backtrack)
        if len(partition) == 0:
            return ["Leaf", majority_vote(instances), len(instances), len(instances)]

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
            subtree = tdidt(partition, available_attributes.copy(), attribute_domains)
            value_subtree.append(subtree)

        tree.append(value_subtree)

    return tree



def tdidt_predict(tree, instance):
    """
    Recursively traverse a decision tree using an instance's attribute
    values until a leaf node is reached.

    Args:
        tree: Decision tree in nested list representation.
        instance: A single test instance without a class label.

    Returns:
        str: Predicted class label.
    """

    if tree[0] == "Leaf":
        return tree[1]

    attribute = tree[1]
    index = int(attribute[3:])

    for branch in tree[2:]:
        if branch[1] == instance[index]:
            return tdidt_predict(branch[2], instance)
        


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