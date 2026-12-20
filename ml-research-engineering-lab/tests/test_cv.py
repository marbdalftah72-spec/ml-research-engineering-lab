"""Tests for mlfw.cv -- image ops, HOG, synthetic shapes, classifiers.

Run:  python -m pytest tests/test_cv.py -q
  or: python -m unittest tests.test_cv -v
All data here is synthetic / generated in-code.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlfw import cv  # noqa: E402


def gradient_image(h=16, w=16):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    return (xx + yy) / (h + w - 2) * 255.0


class TestGrayscaleAndColour(unittest.TestCase):
    def test_luminance_weights(self):
        img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]],
                       dtype=np.uint8)
        gray = cv.to_grayscale(img)
        self.assertEqual(gray.shape, (1, 4))
        self.assertAlmostEqual(float(gray[0, 0]), 0.299 * 255, delta=1)
        self.assertAlmostEqual(float(gray[0, 1]), 0.587 * 255, delta=1)
        self.assertAlmostEqual(float(gray[0, 2]), 0.114 * 255, delta=1)
        self.assertEqual(int(gray[0, 3]), 255)

    def test_grayscale_methods(self):
        img = np.array([[[10, 20, 60]]], dtype=np.float64)
        self.assertAlmostEqual(cv.to_grayscale(img, "average")[0, 0], 30.0)
        self.assertAlmostEqual(cv.to_grayscale(img, "lightness")[0, 0], 35.0)
        self.assertAlmostEqual(cv.to_grayscale(img, "max")[0, 0], 60.0)
        with self.assertRaises(ValueError):
            cv.to_grayscale(img, "bogus")

    def test_grayscale_passthrough_and_rgba(self):
        gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
        np.testing.assert_array_equal(cv.to_grayscale(gray), gray)
        rgba = np.dstack([gray, gray, gray, np.full_like(gray, 128)])
        np.testing.assert_array_equal(cv.to_grayscale(rgba), gray)

    def test_gray_to_rgb_and_channel_roundtrip(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (8, 9, 3), dtype=np.uint8)
        chans = cv.split_channels(img)
        self.assertEqual(len(chans), 3)
        np.testing.assert_array_equal(cv.merge_channels(chans), img)
        rgb = cv.gray_to_rgb(chans[0])
        self.assertEqual(rgb.shape, (8, 9, 3))
        np.testing.assert_array_equal(rgb[:, :, 2], chans[0])
        with self.assertRaises(ValueError):
            cv.merge_channels([np.zeros((2, 2)), np.zeros((3, 3))])

    def test_invert(self):
        img = np.array([[0, 100, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(cv.invert(img),
                                      np.array([[255, 155, 0]], dtype=np.uint8))
        np.testing.assert_allclose(cv.invert(np.array([[0.25]])), [[0.75]])


class TestGeometry(unittest.TestCase):
    def test_resize_bilinear_shape_and_identity(self):
        img = gradient_image(20, 30)
        self.assertEqual(cv.resize_bilinear(img, 10, 15).shape, (10, 15))
        np.testing.assert_allclose(cv.resize_bilinear(img, 20, 30), img)
        colour = np.stack([img] * 3, axis=2)
        self.assertEqual(cv.resize_bilinear(colour, 5, 7).shape, (5, 7, 3))

    def test_resize_bilinear_constant_and_midpoint(self):
        const = np.full((4, 4), 77.0)
        np.testing.assert_allclose(cv.resize_bilinear(const, 9, 3), 77.0)
        ramp = np.array([[0.0, 100.0]])
        up = cv.resize_bilinear(ramp, 1, 4)
        # Half-pixel sampling: interior values strictly between ends.
        self.assertTrue(0 < up[0, 1] < up[0, 2] < 100)

    def test_resize_nearest(self):
        img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        up = cv.resize_nearest(img, 4, 4)
        self.assertEqual(up.shape, (4, 4))
        self.assertEqual(set(np.unique(up).tolist()), {1, 2, 3, 4})
        with self.assertRaises(ValueError):
            cv.resize(img, 2, 2, method="cubic")

    def test_crop_center_random(self):
        img = np.arange(100).reshape(10, 10)
        np.testing.assert_array_equal(cv.crop(img, 2, 3, 2, 2),
                                      img[2:4, 3:5])
        centre = cv.center_crop(img, 4, 4)
        np.testing.assert_array_equal(centre, img[3:7, 3:7])
        patch, (top, left) = cv.random_crop(
            img, 3, 3, rng=np.random.default_rng(5))
        np.testing.assert_array_equal(patch, img[top:top + 3, left:left + 3])
        with self.assertRaises(ValueError):
            cv.crop(img, 9, 9, 5, 5)

    def test_pad_modes(self):
        img = np.ones((2, 2))
        padded = cv.pad_image(img, 1, 1, 2, 0, mode="constant",
                              constant_value=5)
        self.assertEqual(padded.shape, (4, 4))
        self.assertEqual(padded[0, 0], 5)
        edge = cv.pad_image(np.array([[1.0, 2.0]]), 0, 0, 1, 1, mode="edge")
        np.testing.assert_array_equal(edge, [[1, 1, 2, 2]])
        refl = cv.pad_image(np.array([[1.0, 2.0, 3.0]]), 0, 0, 1, 1,
                            mode="reflect")
        np.testing.assert_array_equal(refl, [[2, 1, 2, 3, 2]])

    def test_flips_and_transpose(self):
        img = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(cv.flip_horizontal(img),
                                      [[3, 2, 1], [6, 5, 4]])
        np.testing.assert_array_equal(cv.flip_vertical(img),
                                      [[4, 5, 6], [1, 2, 3]])
        self.assertEqual(cv.transpose_image(img).shape, (3, 2))
        np.testing.assert_array_equal(
            cv.flip_horizontal(cv.flip_horizontal(img)), img)

    def test_rotate_90_180_360(self):
        img = np.zeros((5, 5))
        img[0, 2] = 1.0  # top-centre
        r90 = cv.rotate_image(img, 90)
        peak = np.unravel_index(np.argmax(r90), r90.shape)
        self.assertEqual(peak, (2, 0))  # CCW: top -> left
        r180 = cv.rotate_image(img, 180)
        self.assertEqual(np.unravel_index(np.argmax(r180), r180.shape), (4, 2))
        np.testing.assert_allclose(cv.rotate_image(img, 360), img, atol=1e-9)
        np.testing.assert_allclose(cv.rotate_image(img, 0), img, atol=1e-9)

    def test_rotate_expand_grows_canvas(self):
        img = np.ones((10, 20))
        out = cv.rotate_image(img, 45, expand=True)
        self.assertGreater(out.shape[0], 10)
        self.assertGreater(out.shape[1], 20)
        square = cv.rotate_image(np.ones((10, 10)), 90, expand=True)
        self.assertEqual(square.shape, (10, 10))

    def test_translate(self):
        img = np.zeros((5, 5)); img[2, 2] = 1.0
        moved = cv.translate_image(img, dy=1, dx=-2)
        self.assertEqual(np.unravel_index(np.argmax(moved), moved.shape), (3, 0))
        gone = cv.translate_image(img, dy=10, dx=0)
        self.assertAlmostEqual(float(gone.sum()), 0.0)


class TestPhotometric(unittest.TestCase):
    def test_brightness_contrast_gamma(self):
        img = np.array([[100.0, 150.0]])
        np.testing.assert_allclose(cv.adjust_brightness(img, 10),
                                   [[110, 160]])
        flat = cv.adjust_contrast(img, 0.0)
        np.testing.assert_allclose(flat, [[125, 125]])
        bright = cv.adjust_gamma(np.array([[64.0]]), 0.5, max_value=255.0)
        self.assertGreater(bright[0, 0], 64.0)
        with self.assertRaises(ValueError):
            cv.adjust_gamma(img, 0)

    def test_threshold_and_otsu(self):
        img = np.array([[0.0, 50.0], [200.0, 255.0]])
        np.testing.assert_array_equal(cv.threshold(img, 100),
                                      [[0, 0], [255, 255]])
        bimodal = np.concatenate([np.full(500, 30.0), np.full(500, 220.0)])
        bimodal = bimodal.reshape(25, 40)
        t = cv.otsu_threshold(bimodal)
        self.assertTrue(30 < t < 220)
        self.assertEqual(cv.otsu_threshold(np.full((4, 4), 7.0)), 7.0)

    def test_normalize_variants(self):
        img = np.array([[0.0, 50.0], [100.0, 200.0]])
        mm = cv.normalize_minmax(img)
        self.assertEqual((mm.min(), mm.max()), (0.0, 1.0))
        np.testing.assert_allclose(cv.normalize_minmax(np.ones((2, 2))), 0.0)
        z = cv.normalize_zscore(img)
        self.assertAlmostEqual(float(z.mean()), 0.0, places=10)
        self.assertAlmostEqual(float(z.std()), 1.0, places=6)
        normed = cv.normalize_mean_std(img, mean=0.5, std=0.25, scale=200.0)
        back = cv.denormalize_mean_std(normed, mean=0.5, std=0.25, scale=200.0)
        np.testing.assert_allclose(back, img)
        np.testing.assert_allclose(cv.normalize(img, "minmax"), mm)


class TestFilteringAndEdges(unittest.TestCase):
    def test_convolve_vs_correlate(self):
        img = np.zeros((5, 5)); img[2, 2] = 1.0
        kernel = np.array([[1.0, 2.0], [3.0, 4.0]])
        corr = cv.correlate2d(img, kernel, border="constant")
        conv = cv.convolve2d(img, kernel, border="constant")
        # Impulse response of convolution is the flipped kernel:
        # same total mass, mirrored footprint vs correlation.
        self.assertAlmostEqual(float(conv.sum()), 10.0)
        self.assertAlmostEqual(float(corr.sum()), 10.0)
        self.assertFalse(np.array_equal(conv, corr))
        np.testing.assert_allclose(np.sort(conv.ravel()),
                                   np.sort(corr.ravel()))

    def test_gaussian_kernel_properties(self):
        k = cv.gaussian_kernel_1d(5, 1.0)
        self.assertAlmostEqual(float(k.sum()), 1.0, places=12)
        np.testing.assert_allclose(k, k[::-1])  # symmetric
        self.assertEqual(np.argmax(k), 2)
        k2 = cv.gaussian_kernel_2d(5, 1.0)
        self.assertAlmostEqual(float(k2.sum()), 1.0, places=12)

    def test_gaussian_and_box_blur_reduce_variance(self):
        rng = np.random.default_rng(1)
        noisy = rng.normal(128, 40, (32, 32))
        self.assertLess(cv.gaussian_blur(noisy, 5, 1.0).std(), noisy.std())
        self.assertLess(cv.box_blur(noisy, 5).std(), noisy.std())
        const = np.full((8, 8), 42.0)
        np.testing.assert_allclose(cv.gaussian_blur(const, 5, 1.0), const)
        np.testing.assert_allclose(cv.box_blur(const, 3), const)

    def test_median_filter_kills_salt_and_pepper(self):
        img = np.full((9, 9), 100.0)
        img[4, 4] = 255.0
        img[2, 7] = 0.0
        out = cv.median_filter(img, 3)
        self.assertEqual(out[4, 4], 100.0)
        self.assertEqual(out[2, 7], 100.0)
        with self.assertRaises(ValueError):
            cv.median_filter(img, 4)

    def test_sharpen_increases_edge_contrast(self):
        img = np.zeros((16, 16)); img[:, 8:] = 100.0
        out = cv.sharpen(img, amount=1.0)
        self.assertLess(out[8, 7], 0.0 + 1e-9)      # undershoot
        self.assertGreater(out[8, 8], 100.0)        # overshoot

    def test_sobel_on_vertical_edge(self):
        img = np.zeros((16, 16)); img[:, 8:] = 255.0
        edges = cv.sobel_edges(img)
        # gx peaks at the boundary columns, gy ~ 0 everywhere.
        self.assertGreater(edges["gx"][8, 7], 500)
        self.assertAlmostEqual(float(np.abs(edges["gy"]).max()), 0.0, places=6)
        self.assertEqual(np.argmax(edges["magnitude"][8]), 7)
        horiz = cv.sobel_edges(img.T)
        self.assertGreater(horiz["gy"][7, 8], 500)

    def test_prewitt_scharr_laplacian(self):
        img = np.zeros((16, 16)); img[:, 8:] = 255.0
        for op in (cv.prewitt_edges, cv.scharr_edges):
            self.assertGreater(op(img)["magnitude"].max(), 0)
        lap = cv.laplacian_edges(img)
        # Kernel centre -4: dark side sees bright neighbour (+),
        # bright side is pulled down by dark neighbour (-).
        self.assertGreater(lap[8, 7], 0)
        self.assertLess(lap[8, 8], 0)
        self.assertAlmostEqual(float(cv.laplacian_edges(
            np.full((8, 8), 3.0)).max()), 0.0, places=9)

    def test_canny_finds_shape_outline(self):
        img = cv.render_shape("circle", size=32,
                              rng=np.random.default_rng(0),
                              center=(15.5, 15.5), radius=10,
                              foreground=1.0, background=0.0, noise_std=0.0)
        edge_map = cv.canny_edges(img)
        self.assertEqual(edge_map.dtype, bool)
        # Circumference ~ 2*pi*10 ~ 63 px; allow thinning slack.
        self.assertTrue(30 < int(edge_map.sum()) < 120)
        self.assertFalse(cv.canny_edges(np.zeros((16, 16))).any())

    def test_non_max_suppression_and_hysteresis(self):
        mag = np.zeros((5, 5)); mag[2, :] = [10, 50, 100, 50, 10]
        ori = np.zeros((5, 5))  # gradient along x
        thin = cv.non_maximum_suppression(mag, ori)
        self.assertEqual(thin[2, 2], 100)
        self.assertEqual(thin[2, 1], 0)
        weak_chain = np.zeros((5, 9))
        weak_chain[2, 0] = 100          # strong seed
        weak_chain[2, 1:6] = 20         # connected weak chain
        weak_chain[0, 8] = 20           # isolated weak pixel
        kept = cv.hysteresis_threshold(weak_chain, low=10, high=50)
        self.assertTrue(kept[2, 5])
        self.assertFalse(kept[0, 8])


class TestHistogram(unittest.TestCase):
    def test_histogram_counts(self):
        img = np.array([[0, 0, 255], [128, 255, 0]], dtype=np.uint8)
        counts, edges = cv.histogram(img, bins=256)
        self.assertEqual(counts[0], 3)
        self.assertEqual(counts[255], 2)
        self.assertEqual(counts.sum(), 6)
        cdf = cv.histogram_cdf(img)
        self.assertAlmostEqual(float(cdf[-1]), 1.0)
        self.assertTrue(np.all(np.diff(cdf) >= 0))

    def test_equalize_spreads_dark_image(self):
        rng = np.random.default_rng(2)
        dark = rng.integers(0, 40, (64, 64), dtype=np.uint8)
        eq = cv.equalize_histogram(dark)
        self.assertEqual(eq.dtype, np.uint8)
        self.assertGreater(float(eq.mean()), float(dark.mean()) + 50)
        self.assertGreater(int(eq.max()), 200)
        const = cv.equalize_histogram(np.full((8, 8), 90, dtype=np.uint8))
        self.assertTrue(np.all(const == const[0, 0]))

    def test_equalize_float_range(self):
        rng = np.random.default_rng(3)
        img = rng.random((32, 32)) * 0.2
        eq = cv.equalize_histogram(img)
        self.assertTrue(0.0 <= eq.min() and eq.max() <= 1.0)
        self.assertGreater(float(eq.max()), 0.9)

    def test_clahe_shape_range_and_contrast(self):
        rng = np.random.default_rng(4)
        img = (rng.random((64, 64)) * 60).astype(np.uint8)
        img[:, 32:] += 30
        out = cv.clahe(img, tile_grid=(4, 4), clip_limit=2.0)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(out.std()), float(img.std()))
        with self.assertRaises(ValueError):
            cv.clahe(img, tile_grid=(128, 4))


class TestHOG(unittest.TestCase):
    def test_descriptor_length_formula(self):
        self.assertEqual(cv.hog_descriptor_length((32, 32)), 324)
        feat = cv.hog_features(np.random.default_rng(0).random((32, 32)))
        self.assertEqual(len(feat), 324)
        feat64 = cv.hog_features(np.random.default_rng(0).random((64, 64)))
        self.assertEqual(len(feat64), cv.hog_descriptor_length((64, 64)))

    def test_hog_flat_image_is_zero(self):
        feat = cv.hog_features(np.full((32, 32), 0.5))
        np.testing.assert_allclose(feat, 0.0, atol=1e-12)

    def test_hog_orientation_selectivity(self):
        vertical = np.zeros((32, 32)); vertical[:, 16:] = 1.0
        horizontal = vertical.T.copy()
        fv = cv.hog_features(vertical, block_norm="L2")
        fh = cv.hog_features(horizontal, block_norm="L2")
        # Different edge orientations -> clearly different descriptors.
        self.assertGreater(float(np.linalg.norm(fv - fh)), 0.5)
        # Same image -> identical descriptor (determinism).
        np.testing.assert_allclose(cv.hog_features(vertical, block_norm="L2"), fv)

    def test_hog_block_norms_bounded(self):
        img = np.random.default_rng(7).random((32, 32))
        for norm in ("L2", "L2-Hys", "L1", "L1-sqrt"):
            feat = cv.hog_features(img, block_norm=norm)
            self.assertTrue(np.all(np.isfinite(feat)), norm)
            # Each 36-d block is normalised, so total norm <= sqrt(9).
            self.assertLessEqual(float(np.linalg.norm(feat)), 3.01, norm)
        with self.assertRaises(ValueError):
            cv.hog_features(img, block_norm="bogus")

    def test_hog_distinguishes_shapes(self):
        feats = {}
        for shape in cv.SHAPE_CLASSES:
            img = cv.render_shape(shape, size=32,
                                  rng=np.random.default_rng(0),
                                  center=(15.5, 15.5), radius=11,
                                  angle_degrees=0, foreground=1.0,
                                  background=0.0, noise_std=0.0)
            feats[shape] = cv.hog_features(img)
        names = list(feats)
        for i in range(3):
            for j in range(i + 1, 3):
                dist = np.linalg.norm(feats[names[i]] - feats[names[j]])
                self.assertGreater(float(dist), 0.3, f"{names[i]} vs {names[j]}")


class TestShapesDataset(unittest.TestCase):
    def test_render_shape_areas(self):
        areas = {}
        for shape in cv.SHAPE_CLASSES:
            img = cv.render_shape(shape, size=64,
                                  rng=np.random.default_rng(0),
                                  center=(31.5, 31.5), radius=20,
                                  angle_degrees=0, foreground=1.0,
                                  background=0.0, noise_std=0.0)
            areas[shape] = float(img.sum())
        # Same circumradius: circle > square > triangle in area.
        self.assertGreater(areas["circle"], areas["square"])
        self.assertGreater(areas["square"], areas["triangle"])
        self.assertAlmostEqual(areas["circle"], np.pi * 400, delta=30)

    def test_render_shape_range_and_errors(self):
        rng = np.random.default_rng(0)
        for shape in cv.SHAPE_CLASSES:
            img = cv.render_shape(shape, rng=rng)
            self.assertEqual(img.shape, (32, 32))
            self.assertTrue(0.0 <= img.min() and img.max() <= 1.0)
        with self.assertRaises(ValueError):
            cv.render_shape("hexagon")

    def test_dataset_balanced_deterministic_labelled(self):
        ds1 = cv.generate_shapes_dataset(n_per_class=20, seed=99)
        ds2 = cv.generate_shapes_dataset(n_per_class=20, seed=99)
        np.testing.assert_array_equal(ds1.images, ds2.images)
        np.testing.assert_array_equal(ds1.labels, ds2.labels)
        self.assertEqual(ds1.class_counts(),
                         {"circle": 20, "square": 20, "triangle": 20})
        summary = ds1.summary()
        self.assertTrue(summary["synthetic_generated_data"])
        self.assertEqual(summary["n_samples"], 60)
        other = cv.generate_shapes_dataset(n_per_class=20, seed=100)
        self.assertFalse(np.array_equal(ds1.images, other.images))

    def test_train_test_split_stratified(self):
        ds = cv.generate_shapes_dataset(n_per_class=40, seed=3)
        train_idx, test_idx = cv.train_test_split_indices(
            ds.labels, test_fraction=0.25, seed=0)
        self.assertEqual(len(train_idx) + len(test_idx), len(ds))
        self.assertEqual(len(set(train_idx) & set(test_idx)), 0)
        for c in range(3):
            self.assertEqual(int(np.sum(ds.labels[test_idx] == c)), 10)

    def test_dataloader_batches_and_augment(self):
        ds = cv.generate_shapes_dataset(n_per_class=10, seed=0)
        loader = cv.DataLoader(ds.images, ds.labels, batch_size=8, seed=0)
        batches = list(loader)
        self.assertEqual(sum(len(y) for _, y in batches), 30)
        self.assertEqual(batches[0][0].shape, (8, 32, 32))
        aug_loader = cv.DataLoader(
            ds.images, ds.labels, batch_size=30, shuffle=False,
            augment=cv.augment_shape_image, seed=1)
        (xb, yb), = list(aug_loader)
        self.assertEqual(xb.shape, ds.images.shape)
        self.assertTrue(0.0 <= xb.min() and xb.max() <= 1.0)
        drop = cv.DataLoader(ds.images, ds.labels, batch_size=8,
                             drop_last=True)
        self.assertEqual(len(drop), 3)


class TestClassifiersAndMetrics(unittest.TestCase):
    def test_mlp_learns_hog_shapes(self):
        ds = cv.generate_shapes_dataset(n_per_class=150, seed=11)
        train_idx, test_idx = cv.train_test_split_indices(
            ds.labels, 0.25, seed=0)
        hog = cv.extract_hog_batch(ds.images)
        mu, sd = hog[train_idx].mean(0), hog[train_idx].std(0) + 1e-8
        mlp = cv.MLPClassifier(hidden_sizes=(64,), epochs=40, seed=0)
        mlp.fit((hog[train_idx] - mu) / sd, ds.labels[train_idx])
        acc = mlp.score((hog[test_idx] - mu) / sd, ds.labels[test_idx])
        self.assertGreater(acc, 0.90)
        probs = mlp.predict_proba((hog[test_idx] - mu) / sd)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
        self.assertLess(mlp.history_["train_loss"][-1],
                        mlp.history_["train_loss"][0])

    def test_mlp_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            cv.MLPClassifier().predict(np.zeros((2, 4)))

    def test_tiny_cnn_learns_shapes(self):
        ds = cv.generate_shapes_dataset(n_per_class=150, seed=12)
        train_idx, test_idx = cv.train_test_split_indices(
            ds.labels, 0.25, seed=0)
        cnn = cv.TinyCNNClassifier(num_filters=8, hidden_size=64,
                                   epochs=25, learning_rate=2e-3, seed=0)
        cnn.fit(ds.images[train_idx].astype(np.float64),
                ds.labels[train_idx])
        acc = cnn.score(ds.images[test_idx].astype(np.float64),
                        ds.labels[test_idx])
        self.assertGreater(acc, 0.80)

    def test_confusion_matrix_and_report(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        cm = cv.confusion_matrix(y_true, y_pred, num_classes=3)
        np.testing.assert_array_equal(
            cm, [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        report = cv.classification_report(y_true, y_pred,
                                          cv.SHAPE_CLASSES)
        self.assertAlmostEqual(report["accuracy"], 4 / 6)
        self.assertAlmostEqual(
            report["per_class"]["square"]["recall"], 1.0)
        self.assertAlmostEqual(
            report["per_class"]["circle"]["precision"], 0.5)
        self.assertEqual(report["confusion_matrix"], cm.tolist())

    def test_accuracy_score(self):
        self.assertEqual(cv.accuracy_score([1, 2, 3], [1, 0, 3]), 2 / 3)
        with self.assertRaises(ValueError):
            cv.accuracy_score([], [])


class TestBenchmark(unittest.TestCase):
    def test_benchmark_writes_labelled_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cv_benchmark.json")
            result = cv.run_cv_benchmark(
                output_path=path, n_per_class=120, mlp_epochs=30,
                cnn_epochs=6, verbose=False)
            self.assertTrue(os.path.exists(path))
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        self.assertEqual(loaded["data_label"], "synthetic generated data")
        self.assertTrue(loaded["synthetic_generated_data"])
        for model in ("hog_mlp", "tiny_cnn"):
            entry = loaded["models"][model]
            self.assertTrue(0.0 <= entry["test_accuracy"] <= 1.0)
            cm = np.array(entry["confusion_matrix"])
            self.assertEqual(cm.shape, (3, 3))
            self.assertEqual(int(cm.sum()), loaded["dataset"]["n_test"])
        self.assertGreater(loaded["models"]["hog_mlp"]["test_accuracy"], 0.85)
        self.assertEqual(result["best_test_accuracy"],
                         max(m["test_accuracy"]
                             for m in loaded["models"].values()))


if __name__ == "__main__":
    unittest.main()
