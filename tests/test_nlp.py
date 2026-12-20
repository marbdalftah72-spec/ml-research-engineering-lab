"""Tests for mlfw.nlp (mega-project 3/5, part 5/8).

Runnable with either pytest or plain unittest:
    python -m unittest tests.test_nlp -v
"""

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlfw.nlp import (  # noqa: E402
    ARABIC_DEMO_CORPUS, BOS, EOS, PAD, UNK,
    BPETokenizer, CharTokenizer, CountVectorizer, EmbeddingMatrix,
    EncoderDecoderAttention, NGramLanguageModel, TfidfVectorizer,
    Vocabulary, WordTokenizer, cooccurrence_matrix, cosine_similarity,
    generate_corpus, ngrams, normalize_arabic, normalize_text,
    pad_sequences, pairwise_cosine, ppmi_matrix, run_benchmark,
    scaled_dot_product_attention, softmax, tokenize_words,
    train_cooccurrence_embeddings,
)

ENGLISH = generate_corpus(300, seed=42)


class TestArabicNormalization(unittest.TestCase):
    def test_strips_diacritics(self):
        self.assertEqual(normalize_arabic("إِنَّ الْعِلْمَ نُورٌ"),
                         "ان العلم نور")

    def test_unifies_alef_forms(self):
        self.assertEqual(normalize_arabic("أإآٱ"), "اااا")

    def test_teh_marbuta_to_heh(self):
        self.assertEqual(normalize_arabic("المدرسة الكبيرة"),
                         "المدرسه الكبيره")

    def test_alef_maksura_to_yeh(self):
        self.assertEqual(normalize_arabic("على موسى"), "علي موسي")

    def test_hamza_carriers_folded(self):
        self.assertEqual(normalize_arabic("مؤمن سئل"), "مومن سيل")

    def test_tatweel_removed(self):
        self.assertEqual(normalize_arabic("الكتـــاب"), "الكتاب")

    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_arabic("سنة ٢٠٢٦"), "سنه 2026")
        self.assertEqual(normalize_arabic("عدد ۴۵"), "عدد 45")

    def test_steps_can_be_disabled(self):
        self.assertEqual(
            normalize_arabic("المدرسة", teh_marbuta_to_heh=False), "المدرسة")
        self.assertIn("َ", normalize_arabic("كَتَبَ",
                                            strip_diacritics=False))

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            normalize_arabic(123)

    def test_normalize_text_lowercase_and_space(self):
        self.assertEqual(normalize_text("  Hello   WORLD "), "hello world")

    def test_normalize_text_strip_accents(self):
        self.assertEqual(normalize_text("café", strip_accents=True), "cafe")


class TestTokenizeWords(unittest.TestCase):
    def test_basic_english(self):
        self.assertEqual(tokenize_words("The cat, sat!"),
                         ["the", "cat", "sat"])

    def test_apostrophe_kept(self):
        self.assertEqual(tokenize_words("don't stop"), ["don't", "stop"])

    def test_arabic_tokens_normalized(self):
        self.assertEqual(tokenize_words("العِلْمُ نُورٌ"), ["العلم", "نور"])

    def test_digits_kept(self):
        self.assertEqual(tokenize_words("in 2026 year"), ["in", "2026", "year"])

    def test_empty(self):
        self.assertEqual(tokenize_words("!!! ..."), [])


class TestHelpers(unittest.TestCase):
    def test_ngrams_bigram(self):
        self.assertEqual(ngrams(["a", "b", "c"], 2),
                         [("a", "b"), ("b", "c")])

    def test_ngrams_too_short(self):
        self.assertEqual(ngrams(["a"], 3), [])

    def test_ngrams_invalid_n(self):
        with self.assertRaises(ValueError):
            ngrams(["a"], 0)

    def test_pad_sequences_post(self):
        out = pad_sequences([[1, 2], [3]], pad_id=0)
        self.assertEqual(out.tolist(), [[1, 2], [3, 0]])

    def test_pad_sequences_pre_and_truncate(self):
        out = pad_sequences([[1, 2, 3], [4]], pad_id=9, max_len=2,
                            padding="pre")
        self.assertEqual(out.tolist(), [[1, 2], [9, 4]])

    def test_pad_sequences_bad_padding(self):
        with self.assertRaises(ValueError):
            pad_sequences([[1]], padding="middle")


class TestVocabulary(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary.build(
            [["the", "cat", "sat"], ["the", "dog", "sat"], ["the", "cat"]])

    def test_specials_first(self):
        self.assertEqual(self.vocab.itos[:4], [PAD, UNK, BOS, EOS])
        self.assertEqual(self.vocab.pad_id, 0)

    def test_frequency_order(self):
        # the(3) first, then cat/sat (2, alphabetical), then dog(1)
        self.assertEqual(self.vocab.itos[4:], ["the", "cat", "sat", "dog"])

    def test_encode_unknown(self):
        ids = self.vocab.encode(["the", "zebra"])
        self.assertEqual(ids[1], self.vocab.unk_id)

    def test_encode_bos_eos_and_decode(self):
        ids = self.vocab.encode(["the", "cat"], add_bos=True, add_eos=True)
        self.assertEqual(ids[0], self.vocab.bos_id)
        self.assertEqual(ids[-1], self.vocab.eos_id)
        self.assertEqual(self.vocab.decode(ids), ["the", "cat"])

    def test_min_freq_and_max_size(self):
        v = Vocabulary.build([["a", "b"], ["a"]], min_freq=2)
        self.assertNotIn("b", v)
        v2 = Vocabulary.build([["a", "b", "c"]], max_size=5)
        self.assertEqual(len(v2), 5)

    def test_roundtrip_dict(self):
        v = Vocabulary.from_dict(self.vocab.to_dict())
        self.assertEqual(v.itos, self.vocab.itos)


class TestWordAndCharTokenizers(unittest.TestCase):
    def test_word_tokenizer_roundtrip(self):
        tok = WordTokenizer().fit(ENGLISH)
        text = "the scientist studies the data"
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_word_tokenizer_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            WordTokenizer().encode("hello")

    def test_word_tokenizer_arabic(self):
        tok = WordTokenizer().fit(ARABIC_DEMO_CORPUS)
        ids = tok.encode("العلم نور")
        self.assertEqual(tok.decode(ids), "العلم نور")

    def test_char_tokenizer_roundtrip(self):
        tok = CharTokenizer().fit(["hello world"])
        self.assertEqual(tok.decode(tok.encode("hello")), "hello")
        self.assertLess(tok.vocab_size, 20)

    def test_char_tokenizer_unknown_char(self):
        tok = CharTokenizer().fit(["abc"])
        ids = tok.encode("abz")
        self.assertEqual(ids[-1], tok.vocab.unk_id)


class TestBPETokenizer(unittest.TestCase):
    def setUp(self):
        self.bpe = BPETokenizer().train(ENGLISH + ARABIC_DEMO_CORPUS,
                                        num_merges=120)

    def test_merges_learned(self):
        self.assertEqual(len(self.bpe.merges), 120)
        self.assertGreater(self.bpe.vocab_size, 120)

    def test_roundtrip_english(self):
        text = "the scientist studies the data in the laboratory"
        self.assertEqual(self.bpe.decode(self.bpe.encode(text)), text)

    def test_roundtrip_arabic(self):
        text = "العلم نور والجهل ظلام"
        decoded = self.bpe.decode(self.bpe.encode(text))
        self.assertEqual(decoded, normalize_arabic(text))

    def test_unseen_word_decomposes(self):
        tokens = self.bpe.tokenize("scientists")
        self.assertTrue(tokens)
        self.assertNotIn(UNK, tokens)
        self.assertEqual("".join(tokens).replace("</w>", " "),
                         "scientists ")

    def test_common_word_is_single_token(self):
        self.assertEqual(self.bpe.tokenize("the"), ["the</w>"])

    def test_vocab_size_cap(self):
        bpe = BPETokenizer().train(ENGLISH, num_merges=500, vocab_size=80)
        self.assertLessEqual(bpe.vocab_size, 80)

    def test_empty_corpus_raises(self):
        with self.assertRaises(ValueError):
            BPETokenizer().train(["!!!"], num_merges=10)

    def test_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            BPETokenizer().tokenize("hello")

    def test_serialization_roundtrip(self):
        bpe2 = BPETokenizer.from_dict(self.bpe.to_dict())
        self.assertEqual(bpe2.tokenize("the model"),
                         self.bpe.tokenize("the model"))


class TestVectorizers(unittest.TestCase):
    DOCS = ["the cat sat", "the dog sat", "the cat ran fast"]

    def test_count_matrix_values(self):
        vec = CountVectorizer()
        matrix = vec.fit_transform(self.DOCS)
        names = vec.get_feature_names()
        self.assertEqual(matrix.shape, (3, len(names)))
        self.assertEqual(matrix[0, names.index("cat")], 1.0)
        self.assertEqual(matrix[1, names.index("cat")], 0.0)
        self.assertEqual(matrix[0, names.index("the")], 1.0)

    def test_count_bigrams(self):
        vec = CountVectorizer(ngram_range=(1, 2))
        vec.fit(self.DOCS)
        self.assertIn("the cat", vec.vocabulary_)
        self.assertIn("cat sat", vec.vocabulary_)

    def test_count_min_df_max_df(self):
        vec = CountVectorizer(min_df=2).fit(self.DOCS)
        self.assertEqual(set(vec.vocabulary_), {"the", "cat", "sat"})
        vec2 = CountVectorizer(max_df=2).fit(self.DOCS)
        self.assertNotIn("the", vec2.vocabulary_)

    def test_count_max_features_binary_stopwords(self):
        vec = CountVectorizer(max_features=2, binary=True,
                              stop_words={"the"})
        matrix = vec.fit_transform(["cat cat dog", "cat bird"])
        self.assertEqual(matrix.shape[1], 2)
        self.assertTrue(set(np.unique(matrix)) <= {0.0, 1.0})

    def test_count_unfitted_and_empty(self):
        with self.assertRaises(RuntimeError):
            CountVectorizer().transform(["x"])
        with self.assertRaises(ValueError):
            CountVectorizer().fit([])

    def test_count_arabic(self):
        vec = CountVectorizer()
        matrix = vec.fit_transform(ARABIC_DEMO_CORPUS)
        self.assertEqual(matrix.shape[0], len(ARABIC_DEMO_CORPUS))
        self.assertIn("العلم", vec.vocabulary_)

    def test_tfidf_rows_l2_normalized(self):
        matrix = TfidfVectorizer().fit_transform(self.DOCS)
        norms = np.linalg.norm(matrix, axis=1)
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-9)

    def test_tfidf_rare_term_weighs_more(self):
        vec = TfidfVectorizer(norm=None).fit(self.DOCS)
        names = vec.get_feature_names()
        # 'fast' (df=1) must have higher idf than 'the' (df=3)
        self.assertGreater(vec.idf_[names.index("fast")],
                           vec.idf_[names.index("the")])

    def test_tfidf_sublinear_and_l1(self):
        matrix = TfidfVectorizer(norm="l1", sublinear_tf=True).fit_transform(
            ["cat cat cat dog", "cat bird"])
        np.testing.assert_allclose(np.abs(matrix).sum(axis=1), [1, 1],
                                   atol=1e-9)

    def test_tfidf_similar_docs_closer(self):
        vec = TfidfVectorizer().fit(ENGLISH)
        matrix = vec.transform(
            ["the scientist studies the data",
             "the researcher measures the model",
             "the river flows under the sun"])
        sim = pairwise_cosine(matrix)
        self.assertGreater(sim[0, 1], sim[0, 2])

    def test_tfidf_bad_norm(self):
        with self.assertRaises(ValueError):
            TfidfVectorizer(norm="l3")


class TestSimilarityAndEmbeddings(unittest.TestCase):
    def test_cosine_basics(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)
        self.assertEqual(cosine_similarity([0, 0], [1, 1]), 0.0)

    def test_pairwise_cosine(self):
        sim = pairwise_cosine(np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]))
        self.assertAlmostEqual(sim[0, 2], 1.0)
        self.assertAlmostEqual(sim[0, 1], 0.0)
        np.testing.assert_allclose(np.diag(sim), np.ones(3))

    def test_random_embeddings_deterministic(self):
        a = EmbeddingMatrix.random(["x", "y"], dim=8, seed=3)
        b = EmbeddingMatrix.random(["x", "y"], dim=8, seed=3)
        np.testing.assert_array_equal(a.vectors, b.vectors)
        self.assertEqual(a.dim, 8)

    def test_embedding_shape_validation(self):
        with self.assertRaises(ValueError):
            EmbeddingMatrix(["a", "b"], np.zeros((3, 4)))

    def test_most_similar_and_analogy(self):
        emb = EmbeddingMatrix(
            ["king", "queen", "man", "woman", "apple"],
            np.array([[1.0, 1.0], [1.0, 0.9], [0.9, 0.1],
                      [0.9, 0.0], [-1.0, -1.0]]))
        self.assertEqual(emb.most_similar("king", topn=1)[0][0], "queen")
        self.assertEqual(emb.analogy("man", "king", "woman", topn=1)[0][0],
                         "queen")
        with self.assertRaises(KeyError):
            emb.vector("zebra")

    def test_cooccurrence_symmetric(self):
        tokenized = [["a", "b", "c"], ["a", "b"]]
        vocab = Vocabulary.build(tokenized, specials=())
        matrix = cooccurrence_matrix(tokenized, vocab, window=1)
        np.testing.assert_array_equal(matrix, matrix.T)
        self.assertEqual(matrix[vocab.stoi["a"], vocab.stoi["b"]], 2.0)
        self.assertEqual(matrix[vocab.stoi["a"], vocab.stoi["c"]], 0.0)

    def test_ppmi_nonnegative_and_zero_for_absent(self):
        cooc = np.array([[0.0, 5.0], [5.0, 0.0]])
        ppmi = ppmi_matrix(cooc)
        self.assertTrue((ppmi >= 0).all())
        self.assertEqual(ppmi[0, 0], 0.0)
        self.assertGreater(ppmi[0, 1], 0.0)

    def test_svd_embeddings_find_topic_neighbours(self):
        tokenized = [tokenize_words(s) for s in ENGLISH]
        vocab, emb = train_cooccurrence_embeddings(
            tokenized, dim=24, window=3, min_freq=2)
        self.assertEqual(len(emb), len(vocab))
        neighbours = [w for w, _ in emb.most_similar("scientist", topn=5)]
        science = {"researcher", "engineer", "student", "professor"}
        self.assertTrue(science & set(neighbours))
        self.assertGreater(emb.similarity("scientist", "researcher"),
                           emb.similarity("scientist", "river"))

    def test_svd_embeddings_deterministic(self):
        tokenized = [tokenize_words(s) for s in ENGLISH[:50]]
        _, a = train_cooccurrence_embeddings(tokenized, dim=8)
        _, b = train_cooccurrence_embeddings(tokenized, dim=8)
        np.testing.assert_allclose(np.abs(a.vectors), np.abs(b.vectors))


class TestNGramLanguageModel(unittest.TestCase):
    def setUp(self):
        self.train, self.test = ENGLISH[:240], ENGLISH[240:]

    def test_probabilities_sum_to_one(self):
        lm = NGramLanguageModel(n=2, k=0.1).fit(self.train)
        dist = lm.distribution(["the"])
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=9)

    def test_seen_continuation_more_probable(self):
        lm = NGramLanguageModel(n=2, k=0.1).fit(
            ["the cat sat", "the cat ran", "the dog sat"])
        self.assertGreater(lm.prob("cat", ["the"]),
                           lm.prob("zebra", ["the"]))

    def test_unknown_word_gets_smoothed_prob(self):
        lm = NGramLanguageModel(n=2).fit(self.train)
        self.assertGreater(lm.prob("nonexistentword", ["the"]), 0.0)

    def test_perplexity_improves_with_order(self):
        ppl = {}
        for n in (1, 2, 3):
            lm = NGramLanguageModel(n=n, k=0.1).fit(self.train)
            ppl[n] = lm.perplexity(self.test)
        self.assertGreater(ppl[1], ppl[2])
        self.assertGreater(ppl[2], ppl[3])
        self.assertTrue(all(math.isfinite(v) and v > 1 for v in ppl.values()))

    def test_perplexity_train_below_test(self):
        lm = NGramLanguageModel(n=2, k=0.1).fit(self.train)
        self.assertLess(lm.perplexity(self.train), lm.perplexity(self.test))

    def test_log_prob_negative(self):
        lm = NGramLanguageModel(n=2).fit(self.train)
        self.assertLess(lm.log_prob("the scientist studies the data"), 0)

    def test_generate_deterministic_and_bounded(self):
        lm = NGramLanguageModel(n=3, k=0.1).fit(self.train)
        a = lm.generate(max_len=10, seed=7)
        b = lm.generate(max_len=10, seed=7)
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 10)
        self.assertNotIn(EOS, a)

    def test_generate_greedy(self):
        lm = NGramLanguageModel(n=2, k=0.1).fit(self.train)
        out = lm.generate(max_len=8, greedy=True)
        self.assertIsInstance(out, list)

    def test_arabic_language_model(self):
        lm = NGramLanguageModel(n=2, k=0.1).fit(ARABIC_DEMO_CORPUS)
        self.assertTrue(math.isfinite(lm.perplexity(ARABIC_DEMO_CORPUS)))
        self.assertGreater(lm.prob("نور", ["العلم"]), 0)

    def test_invalid_params_and_unfitted(self):
        with self.assertRaises(ValueError):
            NGramLanguageModel(n=0)
        with self.assertRaises(ValueError):
            NGramLanguageModel(k=0)
        with self.assertRaises(RuntimeError):
            NGramLanguageModel().prob("x")
        with self.assertRaises(ValueError):
            NGramLanguageModel().fit([])


class TestSeq2Seq(unittest.TestCase):
    def setUp(self):
        self.model = EncoderDecoderAttention(
            src_vocab_size=30, tgt_vocab_size=25,
            emb_dim=8, hidden_dim=16, seed=0)

    def test_softmax(self):
        probs = softmax(np.array([1000.0, 1001.0, 999.0]))
        self.assertAlmostEqual(probs.sum(), 1.0)
        self.assertEqual(int(np.argmax(probs)), 1)

    def test_scaled_dot_attention_weights(self):
        query = np.array([1.0, 0.0])
        keys = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        context, weights = scaled_dot_product_attention(query, keys, keys)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertEqual(int(np.argmax(weights)), 0)
        self.assertEqual(context.shape, (2,))

    def test_attention_mask_zeroes_position(self):
        query = np.array([1.0, 0.0])
        keys = np.array([[1.0, 0.0], [1.0, 0.0]])
        _, weights = scaled_dot_product_attention(
            query, keys, keys, mask=np.array([1, 0]))
        self.assertAlmostEqual(weights[1], 0.0, places=12)
        self.assertAlmostEqual(weights[0], 1.0, places=12)

    def test_forward_shapes_bahdanau(self):
        logits, attn = self.model.forward([3, 4, 5, 6], [2, 7, 8])
        self.assertEqual(logits.shape, (3, 25))
        self.assertEqual(attn.shape, (3, 4))
        np.testing.assert_allclose(attn.sum(axis=1), np.ones(3), atol=1e-9)

    def test_forward_shapes_dot_attention(self):
        model = EncoderDecoderAttention(30, 25, emb_dim=8, hidden_dim=16,
                                        attention="dot", seed=1)
        logits, attn = model.forward([3, 4], [2, 7, 8, 9])
        self.assertEqual(logits.shape, (4, 25))
        np.testing.assert_allclose(attn.sum(axis=1), np.ones(4), atol=1e-9)

    def test_bad_attention_name(self):
        with self.assertRaises(ValueError):
            EncoderDecoderAttention(10, 10, attention="cross")

    def test_encode_shapes(self):
        states, final = self.model.encode([1, 2, 3])
        self.assertEqual(states.shape, (3, 16))
        np.testing.assert_array_equal(states[-1], final)

    def test_greedy_decode_bounded_and_deterministic(self):
        a = self.model.greedy_decode([3, 4, 5], bos_id=2, eos_id=3,
                                     max_len=12)
        b = self.model.greedy_decode([3, 4, 5], bos_id=2, eos_id=3,
                                     max_len=12)
        self.assertEqual(a, b)
        self.assertLessEqual(len(a), 12)
        self.assertNotIn(3, a)

    def test_sequence_loss_finite_positive(self):
        loss = self.model.sequence_loss([3, 4, 5], [2, 7, 8, 3])
        self.assertTrue(math.isfinite(loss) and loss > 0)
        with self.assertRaises(ValueError):
            self.model.sequence_loss([3], [2])

    def test_parameter_count_positive(self):
        self.assertGreater(self.model.parameter_count(), 0)


class TestCorporaAndBenchmark(unittest.TestCase):
    def test_generate_corpus_deterministic(self):
        self.assertEqual(generate_corpus(20, seed=1),
                         generate_corpus(20, seed=1))
        self.assertNotEqual(generate_corpus(20, seed=1),
                            generate_corpus(20, seed=2))
        self.assertEqual(len(generate_corpus(37, seed=0)), 37)

    def test_arabic_demo_corpus(self):
        self.assertGreaterEqual(len(ARABIC_DEMO_CORPUS), 20)
        for sentence in ARABIC_DEMO_CORPUS:
            self.assertTrue(tokenize_words(sentence))

    def test_run_benchmark_structure_and_label(self):
        results = run_benchmark(seed=42)
        self.assertEqual(results["label"], "measured")
        for section in ("tokenizers", "vectorizers", "embeddings",
                        "language_model", "seq2seq"):
            self.assertIn(section, results)
        self.assertTrue(results["tokenizers"]["bpe_roundtrip_ok"])
        lm = results["language_model"]
        self.assertGreater(lm["1gram"]["test_perplexity"],
                           lm["3gram"]["test_perplexity"])
        self.assertAlmostEqual(
            results["seq2seq"]["attention_row_sum_max"], 1.0, places=5)

    def test_run_benchmark_writes_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "nlp_benchmark.json")
            run_benchmark(seed=42, output_path=path)
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            self.assertEqual(loaded["label"], "measured")
            self.assertIn("nearest_neighbours", loaded["embeddings"])


if __name__ == "__main__":
    unittest.main()
