"""Tests for mlfw.classical (part 4/8: classical ML from scratch).

Run with either:
    python -m pytest tests/test_classical.py
    python -m unittest tests.test_classical

All data are synthetic and generated in-process with fixed seeds; accuracy
thresholds are deliberately loose so the tests check algorithmic behaviour,
not a particular random draw.
"""

import math
import unittest

import numpy as np

from mlfw.classical import (
    BernoulliNB,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GaussianMixture,
    GaussianNB,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    KMeans,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LinearRegression,
    LinearSVM,
    LogisticRegression,
    MultinomialNB,
    PCA,
    RandomForestClassifier,
    RandomForestRegressor,
    Ridge,
    SVMClassifier,
    StandardScaler,
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    make_blobs,
    make_circles,
    make_moons,
    make_regression,
    make_xor,
    mean_squared_error,
    r2_score,
    train_test_split,
)


def split(X, y, seed=0):
    return train_test_split(X, y, test_size=0.3, random_state=seed,
                            stratify=True)


def scaled_split(X, y, seed=0):
    X_tr, X_te, y_tr, y_te = split(X, y, seed)
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te


class TestDataAndMetrics(unittest.TestCase):
    def test_moons_shape_and_labels(self):
        X, y = make_moons(200, noise=0.1, random_state=1)
        self.assertEqual(X.shape, (200, 2))
        self.assertEqual(set(np.unique(y)), {0, 1})

    def test_circles_shape_and_factor_validation(self):
        X, y = make_circles(200, random_state=1)
        self.assertEqual(X.shape, (200, 2))
        with self.assertRaises(ValueError):
            make_circles(10, factor=1.5)

    def test_blobs_centers_and_features(self):
        X, y = make_blobs(300, centers=4, n_features=3, random_state=1)
        self.assertEqual(X.shape, (300, 3))
        self.assertEqual(len(np.unique(y)), 4)

    def test_xor_labels_match_signs_without_noise(self):
        X, y = make_xor(400, noise=0.0, random_state=1)
        expected = (X[:, 0] * X[:, 1] < 0).astype(int)
        np.testing.assert_array_equal(y, expected)

    def test_generators_are_deterministic(self):
        X1, y1 = make_moons(100, random_state=7)
        X2, y2 = make_moons(100, random_state=7)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_regression_generator_shapes(self):
        X, y = make_regression(150, n_features=4, random_state=1)
        self.assertEqual(X.shape, (150, 4))
        self.assertEqual(y.shape, (150,))

    def test_stratified_split_keeps_class_ratio(self):
        X, y = make_blobs(300, centers=3, random_state=1)
        _X_tr, _X_te, y_tr, y_te = split(X, y)
        self.assertEqual(len(y_tr) + len(y_te), 300)
        for cls in range(3):
            self.assertGreater(np.sum(y_te == cls), 10)

    def test_split_rejects_bad_test_size(self):
        X, y = make_moons(50, random_state=1)
        with self.assertRaises(ValueError):
            train_test_split(X, y, test_size=1.5)

    def test_accuracy_and_confusion_matrix(self):
        self.assertAlmostEqual(accuracy_score([0, 1, 1], [0, 0, 1]), 2 / 3)
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
        np.testing.assert_array_equal(cm, [[1, 1], [0, 2]])

    def test_r2_and_mse(self):
        self.assertAlmostEqual(r2_score([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(mean_squared_error([1, 2], [1, 4]), 2.0)
        self.assertLess(r2_score([1, 2, 3], [3, 2, 1]), 0.0)

    def test_adjusted_rand_identical_and_permuted(self):
        labels = [0, 0, 1, 1, 2, 2]
        self.assertAlmostEqual(adjusted_rand_score(labels, labels), 1.0)
        self.assertAlmostEqual(
            adjusted_rand_score(labels, [5, 5, 9, 9, 3, 3]), 1.0)

    def test_scaler_standardises_and_inverts(self):
        X, _ = make_blobs(200, centers=2, n_features=3, random_state=1)
        scaler = StandardScaler()
        Z = scaler.fit_transform(X)
        np.testing.assert_allclose(np.mean(Z, axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.std(Z, axis=0), 1.0, atol=1e-10)
        np.testing.assert_allclose(scaler.inverse_transform(Z), X, atol=1e-10)

    def test_scaler_constant_feature(self):
        X = np.column_stack([np.ones(20), np.arange(20.0)])
        Z = StandardScaler().fit_transform(X)
        self.assertTrue(np.all(np.isfinite(Z)))
        np.testing.assert_allclose(Z[:, 0], 0.0)


class TestDecisionTrees(unittest.TestCase):
    def test_gini_tree_on_moons(self):
        X, y = make_moons(400, noise=0.2, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        tree = DecisionTreeClassifier(criterion="gini", max_depth=6,
                                      random_state=0).fit(X_tr, y_tr)
        self.assertGreater(tree.score(X_te, y_te), 0.85)

    def test_entropy_tree_on_circles(self):
        X, y = make_circles(400, noise=0.08, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=8,
                                      random_state=0).fit(X_tr, y_tr)
        self.assertGreater(tree.score(X_te, y_te), 0.90)

    def test_tree_proba_rows_sum_to_one(self):
        X, y = make_blobs(300, centers=3, random_state=0)
        tree = DecisionTreeClassifier(random_state=0).fit(X, y)
        proba = tree.predict_proba(X[:25])
        self.assertEqual(proba.shape, (25, 3))
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)

    def test_tree_respects_max_depth(self):
        X, y = make_moons(400, noise=0.25, random_state=0)
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
        self.assertLessEqual(tree.get_depth(), 3)
        self.assertLessEqual(tree.get_n_leaves(), 8)

    def test_cost_complexity_pruning_shrinks_tree(self):
        X, y = make_moons(500, noise=0.3, random_state=0)
        full = DecisionTreeClassifier(random_state=0).fit(X, y)
        pruned = DecisionTreeClassifier(ccp_alpha=0.02,
                                        random_state=0).fit(X, y)
        self.assertLess(pruned.get_n_leaves(), full.get_n_leaves())
        self.assertGreater(pruned.score(X, y), 0.75)

    def test_tree_feature_importances(self):
        X, y = make_blobs(300, centers=2, n_features=4, random_state=0)
        tree = DecisionTreeClassifier(random_state=0).fit(X, y)
        self.assertEqual(tree.feature_importances_.shape, (4,))
        self.assertAlmostEqual(float(np.sum(tree.feature_importances_)), 1.0,
                               places=6)

    def test_tree_string_labels(self):
        X, y = make_moons(200, noise=0.1, random_state=0)
        labels = np.where(y == 1, "inner", "outer")
        tree = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, labels)
        self.assertEqual(set(tree.classes_), {"inner", "outer"})
        self.assertGreater(tree.score(X, labels), 0.9)

    def test_tree_single_class(self):
        X = np.random.default_rng(0).normal(size=(30, 2))
        tree = DecisionTreeClassifier(random_state=0).fit(X, np.zeros(30, int))
        np.testing.assert_array_equal(tree.predict(X), np.zeros(30, int))

    def test_tree_invalid_criterion(self):
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(criterion="variance")

    def test_tree_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            DecisionTreeClassifier().predict(np.zeros((3, 2)))

    def test_regressor_tree_r2(self):
        X, y = make_regression(400, n_features=4, noise=0.4,
                               nonlinear=True, random_state=0)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
        tree = DecisionTreeRegressor(max_depth=7, random_state=0).fit(X_tr, y_tr)
        self.assertGreater(tree.score(X_te, y_te), 0.55)

    def test_regressor_min_samples_leaf(self):
        X, y = make_regression(200, random_state=0)
        tree = DecisionTreeRegressor(min_samples_leaf=20,
                                     random_state=0).fit(X, y)
        self.assertLessEqual(tree.get_n_leaves(), 10)


class TestForestsAndBoosting(unittest.TestCase):
    def test_random_forest_classifier_moons(self):
        X, y = make_moons(400, noise=0.2, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        forest = RandomForestClassifier(n_estimators=40,
                                        random_state=0).fit(X_tr, y_tr)
        self.assertGreater(forest.score(X_te, y_te), 0.88)
        self.assertGreater(forest.oob_score_, 0.80)

    def test_random_forest_deterministic(self):
        X, y = make_blobs(250, centers=3, random_state=0)
        a = RandomForestClassifier(n_estimators=20, random_state=3).fit(X, y)
        b = RandomForestClassifier(n_estimators=20, random_state=3).fit(X, y)
        np.testing.assert_array_equal(a.predict(X), b.predict(X))

    def test_random_forest_proba_and_importances(self):
        X, y = make_blobs(250, centers=3, n_features=4, random_state=0)
        forest = RandomForestClassifier(n_estimators=20,
                                        random_state=0).fit(X, y)
        proba = forest.predict_proba(X[:10])
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)
        self.assertAlmostEqual(float(np.sum(forest.feature_importances_)),
                               1.0, places=6)

    def test_random_forest_regressor(self):
        X, y = make_regression(400, noise=0.4, nonlinear=True, random_state=0)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
        forest = RandomForestRegressor(n_estimators=40,
                                       random_state=0).fit(X_tr, y_tr)
        self.assertGreater(forest.score(X_te, y_te), 0.70)

    def test_gradient_boosting_classifier(self):
        X, y = make_moons(400, noise=0.2, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        model = GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.12, random_state=0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.88)
        self.assertLess(model.train_loss_[-1], model.train_loss_[0])

    def test_gradient_boosting_multiclass(self):
        X, y = make_blobs(360, centers=3, cluster_std=1.2, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        model = GradientBoostingClassifier(
            n_estimators=40, learning_rate=0.12, random_state=0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.85)
        proba = model.predict_proba(X_te[:5])
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)

    def test_gradient_boosting_regressor(self):
        X, y = make_regression(400, noise=0.4, nonlinear=True, random_state=0)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
        model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.08, random_state=0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.80)
        self.assertLess(model.train_score_[-1], model.train_score_[0])

    def test_gradient_boosting_staged_predict(self):
        X, y = make_regression(200, random_state=0)
        model = GradientBoostingRegressor(n_estimators=10,
                                          random_state=0).fit(X, y)
        stages = list(model.staged_predict(X[:5]))
        self.assertEqual(len(stages), 10)
        np.testing.assert_allclose(stages[-1], model.predict(X[:5]))


class TestLinearModels(unittest.TestCase):
    def test_linear_regression_recovers_coefficients(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 3))
        y = X @ np.array([2.0, -3.0, 0.5]) + 4.0
        model = LinearRegression().fit(X, y)
        np.testing.assert_allclose(model.coef_, [2.0, -3.0, 0.5], atol=1e-8)
        self.assertAlmostEqual(model.intercept_, 4.0, places=8)
        self.assertAlmostEqual(model.score(X, y), 1.0, places=8)

    def test_ridge_shrinks_coefficients(self):
        X, y = make_regression(200, n_features=5, noise=1.0, random_state=0)
        plain = LinearRegression().fit(X, y)
        ridge = Ridge(alpha=100.0).fit(X, y)
        self.assertLess(np.linalg.norm(ridge.coef_),
                        np.linalg.norm(plain.coef_))

    def test_linear_regression_no_intercept(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 2))
        y = X @ np.array([1.5, -2.0])
        model = LinearRegression(fit_intercept=False).fit(X, y)
        self.assertAlmostEqual(model.intercept_, 0.0, places=10)
        np.testing.assert_allclose(model.coef_, [1.5, -2.0], atol=1e-8)

    def test_logistic_regression_separable(self):
        X, y = make_blobs(300, centers=2, cluster_std=0.7, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)

    def test_logistic_regression_multiclass_and_proba(self):
        X, y = make_blobs(360, centers=3, cluster_std=1.0, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = LogisticRegression(max_iter=600).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.85)
        proba = model.predict_proba(X_te)
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])

    def test_logistic_regression_xor_is_hard_for_linear(self):
        # A linear model cannot represent XOR; accuracy stays well below
        # the kernel/tree models.  This documents the limitation honestly.
        X, y = make_xor(400, noise=0.25, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        self.assertLess(model.score(X_te, y_te), 0.80)


class TestSVM(unittest.TestCase):
    def test_rbf_svm_circles(self):
        X, y = make_circles(400, noise=0.08, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = SVMClassifier(C=2.0, kernel="rbf").fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)
        self.assertGreater(model.n_support_, 0)

    def test_rbf_svm_xor(self):
        X, y = make_xor(400, noise=0.3, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = SVMClassifier(C=2.0, kernel="rbf").fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)

    def test_linear_svm_separable_blobs(self):
        X, y = make_blobs(300, centers=2, cluster_std=0.7, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = SVMClassifier(C=1.0, kernel="linear").fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)

    def test_svm_multiclass_one_vs_one(self):
        X, y = make_blobs(360, centers=3, cluster_std=1.1, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = SVMClassifier(C=2.0, kernel="rbf").fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.88)
        self.assertEqual(model.decision_function(X_te).shape,
                         (len(y_te), 3))

    def test_svm_binary_decision_function_is_1d(self):
        X, y = make_moons(250, noise=0.2, random_state=0)
        X_tr, X_te, y_tr, _y_te = scaled_split(X, y)
        model = SVMClassifier(kernel="rbf").fit(X_tr, y_tr)
        self.assertEqual(model.decision_function(X_te).ndim, 1)
        signs = model.decision_function(X_te) > 0
        np.testing.assert_array_equal(model.predict(X_te) == model.classes_[1],
                                      signs)

    def test_svm_gamma_modes(self):
        X, y = make_moons(200, noise=0.2, random_state=0)
        for gamma in ("scale", "auto", 0.5):
            model = SVMClassifier(kernel="rbf", gamma=gamma).fit(X, y)
            self.assertGreater(model.gamma_, 0.0)

    def test_svm_invalid_arguments(self):
        with self.assertRaises(ValueError):
            SVMClassifier(kernel="laplacian")
        with self.assertRaises(ValueError):
            SVMClassifier(C=0.0)

    def test_pegasos_linear_svm(self):
        X, y = make_blobs(300, centers=2, cluster_std=0.8, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = LinearSVM(C=1.0, max_iter=200, random_state=0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.92)
        self.assertEqual(model.coef_.shape, (2, 2))


class TestKNNAndNaiveBayes(unittest.TestCase):
    def test_knn_classifier_moons(self):
        X, y = make_moons(400, noise=0.2, random_state=0)
        X_tr, X_te, y_tr, y_te = scaled_split(X, y)
        model = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.88)

    def test_knn_distance_weights_and_exact_match(self):
        X = np.array([[0.0, 0.0], [10.0, 10.0], [10.1, 10.0]])
        y = np.array([0, 1, 1])
        model = KNeighborsClassifier(n_neighbors=3,
                                     weights="distance").fit(X, y)
        # Query exactly at the class-0 point: distance weighting must
        # return that class despite two class-1 neighbours.
        self.assertEqual(model.predict(np.array([[0.0, 0.0]]))[0], 0)
        proba = model.predict_proba(np.array([[0.0, 0.0]]))
        self.assertAlmostEqual(float(proba[0, 0]), 1.0, places=8)

    def test_knn_manhattan_metric(self):
        X, y = make_blobs(300, centers=3, random_state=0)
        model = KNeighborsClassifier(n_neighbors=5, p=1).fit(X, y)
        self.assertGreater(model.score(X, y), 0.90)

    def test_knn_regressor(self):
        X, y = make_regression(400, n_features=3, noise=0.4,
                               nonlinear=True, random_state=0)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
        scaler = StandardScaler().fit(X_tr)
        model = KNeighborsRegressor(n_neighbors=7).fit(
            scaler.transform(X_tr), y_tr)
        self.assertGreater(model.score(scaler.transform(X_te), y_te), 0.55)

    def test_gaussian_nb_blobs(self):
        X, y = make_blobs(360, centers=3, cluster_std=1.0, random_state=0)
        X_tr, X_te, y_tr, y_te = split(X, y)
        model = GaussianNB().fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.85)
        proba = model.predict_proba(X_te)
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-8)

    def test_multinomial_nb_counts(self):
        rng = np.random.default_rng(0)
        # Class 0 favours words 0-2, class 1 favours words 3-5.
        X0 = rng.poisson(np.array([8, 6, 5, 0.3, 0.3, 0.3]), size=(120, 6))
        X1 = rng.poisson(np.array([0.3, 0.3, 0.3, 8, 6, 5]), size=(120, 6))
        X = np.vstack([X0, X1]).astype(float)
        y = np.concatenate([np.zeros(120, int), np.ones(120, int)])
        X_tr, X_te, y_tr, y_te = split(X, y)
        model = MultinomialNB(alpha=1.0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)

    def test_multinomial_nb_rejects_negative(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit(np.array([[-1.0, 2.0], [1.0, 0.0]]),
                                np.array([0, 1]))

    def test_bernoulli_nb(self):
        rng = np.random.default_rng(0)
        X0 = (rng.random((150, 6)) < np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.2]))
        X1 = (rng.random((150, 6)) < np.array([0.1, 0.1, 0.2, 0.9, 0.8, 0.7]))
        X = np.vstack([X0, X1]).astype(float)
        y = np.concatenate([np.zeros(150, int), np.ones(150, int)])
        X_tr, X_te, y_tr, y_te = split(X, y)
        model = BernoulliNB(alpha=1.0).fit(X_tr, y_tr)
        self.assertGreater(model.score(X_te, y_te), 0.95)


class TestPCA(unittest.TestCase):
    def _correlated(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        latent = rng.normal(size=(n, 2)) @ np.array([[2.0, 0.0], [0.0, 0.4]])
        mixing = rng.normal(size=(2, 6))
        return latent @ mixing + rng.normal(0.0, 0.15, size=(n, 6))

    def test_pca_explained_variance(self):
        X = self._correlated()
        pca = PCA(n_components=2).fit(X)
        self.assertEqual(pca.components_.shape, (2, 6))
        self.assertGreater(float(np.sum(pca.explained_variance_ratio_)), 0.85)
        self.assertTrue(np.all(np.diff(pca.explained_variance_) <= 1e-10))

    def test_pca_full_reconstruction_is_exact(self):
        X = self._correlated(n=200)
        pca = PCA(n_components=6).fit(X)
        rebuilt = pca.inverse_transform(pca.transform(X))
        np.testing.assert_allclose(rebuilt, X, atol=1e-8)
        self.assertAlmostEqual(pca.reconstruction_error(X), 0.0, places=8)

    def test_pca_variance_fraction_components(self):
        X = self._correlated()
        pca = PCA(n_components=0.90).fit(X)
        self.assertGreaterEqual(
            float(np.sum(pca.explained_variance_ratio_)), 0.90)
        self.assertLessEqual(pca.n_components_, 4)

    def test_pca_whitening_unit_variance(self):
        X = self._correlated()
        Z = PCA(n_components=3, whiten=True).fit_transform(X)
        np.testing.assert_allclose(np.var(Z, axis=0, ddof=1), 1.0, atol=0.05)
        np.testing.assert_allclose(np.mean(Z, axis=0), 0.0, atol=1e-10)

    def test_pca_components_orthonormal(self):
        X = self._correlated()
        pca = PCA(n_components=4).fit(X)
        gram = pca.components_ @ pca.components_.T
        np.testing.assert_allclose(gram, np.eye(4), atol=1e-10)

    def test_pca_invalid_components(self):
        X = self._correlated(n=50)
        with self.assertRaises(ValueError):
            PCA(n_components=7).fit(X)
        with self.assertRaises(ValueError):
            PCA(n_components=1.5).fit(X)


class TestClustering(unittest.TestCase):
    def test_kmeans_recovers_blobs(self):
        X, y = make_blobs(450, centers=3, cluster_std=0.9, random_state=0)
        model = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
        self.assertGreater(adjusted_rand_score(y, model.labels_), 0.90)
        self.assertEqual(model.cluster_centers_.shape, (3, 2))
        self.assertGreater(model.inertia_, 0.0)

    def test_kmeans_predict_matches_labels(self):
        X, _y = make_blobs(300, centers=3, random_state=0)
        model = KMeans(n_clusters=3, random_state=0).fit(X)
        np.testing.assert_array_equal(model.predict(X), model.labels_)

    def test_kmeans_single_cluster(self):
        X, _y = make_blobs(100, centers=1, random_state=0)
        model = KMeans(n_clusters=1, random_state=0).fit(X)
        np.testing.assert_allclose(model.cluster_centers_[0],
                                   np.mean(X, axis=0), atol=1e-8)

    def test_kmeans_more_restarts_not_worse(self):
        X, _y = make_blobs(300, centers=4, cluster_std=1.3, random_state=0)
        one = KMeans(n_clusters=4, n_init=1, random_state=0).fit(X)
        many = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
        self.assertLessEqual(many.inertia_, one.inertia_ + 1e-9)

    def test_kmeans_invalid_clusters(self):
        with self.assertRaises(ValueError):
            KMeans(n_clusters=10).fit(np.zeros((5, 2)))

    def test_gmm_full_covariance_recovers_blobs(self):
        X, y = make_blobs(450, centers=3, cluster_std=0.9, random_state=0)
        model = GaussianMixture(n_components=3, covariance_type="full",
                                random_state=0).fit(X)
        self.assertGreater(adjusted_rand_score(y, model.predict(X)), 0.90)
        self.assertAlmostEqual(float(np.sum(model.weights_)), 1.0, places=8)
        self.assertEqual(model.covariances_.shape, (3, 2, 2))

    def test_gmm_diag_and_spherical(self):
        X, y = make_blobs(450, centers=3, cluster_std=0.9, random_state=0)
        for cov_type, shape in (("diag", (3, 2)), ("spherical", (3,))):
            model = GaussianMixture(n_components=3,
                                    covariance_type=cov_type,
                                    random_state=0).fit(X)
            self.assertEqual(model.covariances_.shape, shape)
            self.assertGreater(
                adjusted_rand_score(y, model.predict(X)), 0.85)

    def test_gmm_log_likelihood_improves_and_proba(self):
        X, _y = make_blobs(300, centers=2, random_state=0)
        model = GaussianMixture(n_components=2, random_state=0).fit(X)
        self.assertGreaterEqual(model.lower_bounds_[-1],
                                model.lower_bounds_[0])
        self.assertTrue(math.isfinite(model.score(X)))
        proba = model.predict_proba(X[:20])
        np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-10)

    def test_gmm_bic_aic_finite_and_ordered(self):
        X, _y = make_blobs(300, centers=2, random_state=0)
        model = GaussianMixture(n_components=2, random_state=0).fit(X)
        self.assertTrue(math.isfinite(model.bic(X)))
        self.assertTrue(math.isfinite(model.aic(X)))
        # BIC penalises parameters at least as much as AIC for n > e^2.
        self.assertGreaterEqual(model.bic(X), model.aic(X))

    def test_gmm_invalid_covariance_type(self):
        with self.assertRaises(ValueError):
            GaussianMixture(covariance_type="tied")


class TestEdgeCases(unittest.TestCase):
    def test_1d_input_is_reshaped(self):
        X = np.linspace(-2, 2, 100)
        y = (X > 0).astype(int)
        model = KNeighborsClassifier(n_neighbors=3).fit(X, y)
        self.assertGreater(model.score(X, y), 0.95)

    def test_nan_input_rejected(self):
        X = np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        with self.assertRaises(ValueError):
            GaussianNB().fit(X, np.array([0, 1, 1, 0]))

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            LinearRegression().fit(np.zeros((5, 2)), np.zeros(4))

    def test_constant_feature_tree(self):
        rng = np.random.default_rng(0)
        signal = rng.normal(size=200)
        X = np.column_stack([np.ones(200), signal])
        y = (signal > 0).astype(int)
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
        self.assertGreater(tree.score(X, y), 0.95)
        self.assertAlmostEqual(float(tree.feature_importances_[0]), 0.0,
                               places=8)


if __name__ == "__main__":
    unittest.main()
