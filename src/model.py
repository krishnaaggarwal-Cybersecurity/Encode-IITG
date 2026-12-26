"""A small gradient-boosted decision-tree regressor in pure numpy.

Used for Influencer Intel: L2 / quantile (pinball) loss, histogram splits.
"""
import numpy as np


def make_bins(X, n_bins=24):
    edges = []
    for f in range(X.shape[1]):
        col = X[:, f]
        qs = np.unique(np.quantile(col, np.linspace(0, 1, n_bins + 1)[1:-1]))
        edges.append(qs.astype(float))
    return edges


def apply_bins(X, edges):
    n, F = X.shape
    out = np.zeros((n, F), dtype=np.uint8)
    for f in range(F):
        out[:, f] = np.searchsorted(edges[f], X[:, f], side="right").astype(np.uint8)
    return out


class Tree:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=-1, threshold=0.0, left=None, right=None, value=0.0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class GBDT:
    def __init__(self, loss="l2", alpha=0.5, n_trees=150, lr=0.07, max_depth=3,
                 min_leaf=40, subsample=0.8, colsample=0.8, l2_reg=1.0, seed=0,
                 n_bins=24):
        self.loss = loss
        self.alpha = alpha
        self.n_trees = n_trees
        self.lr = lr
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.subsample = subsample
        self.colsample = colsample
        self.l2_reg = l2_reg
        self.seed = seed
        self.n_bins = n_bins
        self.trees = []
        self.edges = None
        self.init = 0.0
        self.n_features = None
        self.importances = None

    def _leaf_value(self, r):
        if self.loss == "l2":
            return float(r.mean()) if len(r) else 0.0
        # exact pinball line search
        return float(np.quantile(r, self.alpha))

    def _build(self, Xb, r, rows, g, depth):
        vals = r[rows]
        node = Tree(value=self._leaf_value(vals))
        if depth >= self.max_depth or len(rows) < 2 * self.min_leaf:
            return node
        feat_idx = self._feat_subset
        best_gain = 1e-9
        best = None
        total_g = g[rows].sum()
        n_total = len(rows)
        for f in feat_idx:
            b = Xb[rows, f]
            nb = self.n_bins
            gs = np.bincount(b, weights=g[rows], minlength=nb + 1)
            ns = np.bincount(b, minlength=nb + 1).astype(float)
            gs_c = np.cumsum(gs)[:-1]
            ns_c = np.cumsum(ns)[:-1]
            gR = total_g - gs_c
            nR = n_total - ns_c
            valid = (ns_c >= self.min_leaf) & (nR >= self.min_leaf)
            if not valid.any():
                continue
            gain = np.where(valid, gs_c * gs_c / np.maximum(ns_c, 1) + gR * gR / np.maximum(nR, 1), -1e18)
            k = int(np.argmax(gain))
            if gain[k] > best_gain:
                best_gain = float(gain[k])
                best = (f, k + 1)
        if best is None:
            return node
        f, thr = best
        self._split_gain[f] += best_gain
        left_mask = Xb[rows, f] < thr
        left_rows = rows[left_mask]
        right_rows = rows[~left_mask]
        if len(left_rows) < self.min_leaf or len(right_rows) < self.min_leaf:
            return node
        node.feature = f
        node.threshold = thr
        node.left = self._build(Xb, r, left_rows, g, depth + 1)
        node.right = self._build(Xb, r, right_rows, g, depth + 1)
        node.value = 0.0
        return node

    @staticmethod
    def _predict_tree(node, Xb, out, rows):
        if node.feature < 0:
            out[rows] = node.value
            return
        mask = Xb[rows, node.feature] < node.threshold
        if mask.any():
            GBDT._predict_tree(node.left, Xb, out, rows[mask])
        if (~mask).any():
            GBDT._predict_tree(node.right, Xb, out, rows[~mask])

    def fit(self, X, y, X_val=None, y_val=None, early_stopping=None, verbose=False):
        rng = np.random.default_rng(self.seed)
        self.n_features = X.shape[1]
        self.edges = make_bins(X, self.n_bins)
        Xb = apply_bins(X, self.edges)
        n = len(y)
        self.init = float(np.mean(y)) if self.loss == "l2" else float(np.quantile(y, self.alpha))
        pred = np.full(n, self.init)
        if X_val is not None:
            Xvb = apply_bins(X_val, self.edges)
            vpred = np.full(len(y_val), self.init)
            best_val = np.inf
            best_trees = []
        self.importances = np.zeros(self.n_features)
        self.trees = []
        for t in range(self.n_trees):
            r = y - pred
            if self.loss == "l2":
                g = r
            else:
                g = np.where(r > 0, self.alpha, self.alpha - 1.0)
            rows = rng.choice(n, size=int(n * self.subsample), replace=False) if self.subsample < 1 else np.arange(n)
            self._feat_subset = rng.choice(self.n_features, size=max(1, int(self.n_features * self.colsample)), replace=False) \
                if self.colsample < 1 else np.arange(self.n_features)
            self._split_gain = np.zeros(self.n_features)
            tree = self._build(Xb, r, rows, g, 0)
            self.trees.append(tree)
            self.importances += self._split_gain
            upd = np.zeros(n)
            self._predict_tree(tree, Xb, upd, np.arange(n))
            pred = pred + self.lr * upd
            if X_val is not None:
                vupd = np.zeros(len(y_val))
                self._predict_tree(tree, Xvb, vupd, np.arange(len(y_val)))
                vpred = vpred + self.lr * vupd
                if self.loss == "l2":
                    val = float(np.mean((y_val - vpred) ** 2))
                else:
                    err = y_val - vpred
                    val = float(np.mean(np.where(err > 0, self.alpha * err, (self.alpha - 1.0) * err)))
                if val < best_val - 1e-6:
                    best_val = val
                    best_trees = list(self.trees)
                elif early_stopping and t - len(best_trees) > early_stopping:
                    break
            if verbose and (t + 1) % 25 == 0:
                print("tree %d loss %.4f" % (t + 1, float(np.mean(np.abs(y - pred)))))
        if X_val is not None and best_trees:
            self.trees = best_trees
        return self

    def predict(self, X):
        Xb = apply_bins(X, self.edges)
        out = np.full(len(X), self.init)
        upd = np.zeros(len(X))
        for tree in self.trees:
            upd[:] = 0.0
            self._predict_tree(tree, Xb, upd, np.arange(len(X)))
            out = out + self.lr * upd
        return out
