
import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    idx = np.argsort(feature_vector)
    x = np.array(feature_vector)[idx]
    y = np.array(target_vector)[idx]
    n = len(x)
    pos = np.where(x[:-1] != x[1:])[0]

    if len(pos) == 0:
        return np.array([]), np.array([]), None, None

    t = (x[pos] + x[pos + 1]) / 2
    s = np.cumsum(y)
    n1 = pos + 1
    n2 = n - n1
    p1 = s[pos] / n1
    p2 = (s[-1] - s[pos]) / n2
    g1 = 2 * p1 * (1 - p1)
    g2 = 2 * p2 * (1 - p2)
    g = -(n1 * g1 + n2 * g2) / n
    i = np.argmax(g)

    return t, g, t[i], g[i]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)

        if (np.all(sub_y == sub_y[0])
            or (self._max_depth is not None and depth >= self._max_depth)
            or (self._min_samples_split is not None and n < self._min_samples_split)):

            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None

        min_leaf = self._min_samples_leaf
        if min_leaf is None:
            min_leaf = 1

        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]

            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}

                for key in counts:
                    ratio[key] = clicks[key] / counts[key]

                cats = sorted(ratio, key=ratio.get)
                categories_map = dict(zip(cats, range(len(cats))))
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])

            else:
                raise ValueError

            if len(np.unique(feature_vector)) <= 1:
                continue

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)

            for threshold, gini in zip(thresholds, ginis):
                split_now = feature_vector < threshold
                left_count = np.sum(split_now)
                right_count = n - left_count

                if left_count < min_leaf or right_count < min_leaf:
                    continue

                if gini_best is None or gini > gini_best:
                    feature_best = feature
                    gini_best = gini
                    split = split_now

                    if feature_type == "real":
                        threshold_best = threshold
                    else:
                        threshold_best = [
                            x for x in categories_map
                            if categories_map[x] < threshold
                        ]

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best

        node["left_child"], node["right_child"] = {}, {}

        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        i = node["feature_split"]

        if self._feature_types[i] == "real":
            if x[i] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

        else:
            if x[i] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self._tree = {}
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = []

        for x in X:
            predicted.append(self._predict_node(x, self._tree))

        return np.array(predicted)
