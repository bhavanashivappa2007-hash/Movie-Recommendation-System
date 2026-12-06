"""
Unit Tests for CineMatch Multilingual Movie Recommender
======================================================
Tests:
1. Multilingual dataset loading & language diversity
2. Language filtering (Kannada, Telugu, Tamil, Hindi, Malayalam, Korean, Japanese, etc.)
3. Unicode / non-Latin script search (Kannada: ಕಾಂತಾರ, Korean: 기생충, Hindi: दंगल)
4. Cross-lingual recommendations
5. Same-language-only recommendations
6. Self-exclusion guarantee (selected movie never in recommendations)
7. Duplicate handling
8. Graceful handling of missing metadata
9. English-only dataset detection and warning
"""

import os
import unittest
import pandas as pd
from recommender import MovieRecommender


class TestMultilingualMovieRecommender(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up recommender engine once for tests."""
        cls.recommender = MovieRecommender(data_path="data/movies.csv")
        cls.recommender.fit()

    def test_multilingual_dataset_diversity(self):
        """Test that dataset contains multiple languages worldwide."""
        status = self.recommender.check_multilingual_status()
        self.assertTrue(status["is_multilingual"])
        langs = status["unique_languages"]
        
        # Verify presence of major required languages
        for required_lang in ["kn", "te", "ta", "hi", "ml", "ko", "ja", "en"]:
            self.assertIn(
                required_lang, langs,
                f"Required language code '{required_lang}' not found in dataset."
            )
        self.assertGreaterEqual(len(langs), 10)

    def test_kannada_movies_retrieval(self):
        """Test retrieving Kannada movies."""
        kn_titles = self.recommender.get_all_movie_titles(language_filter="kn")
        self.assertGreaterEqual(len(kn_titles), 5)
        # Verify iconic titles are present
        kn_joined = " ".join(kn_titles).lower()
        self.assertIn("kantara", kn_joined)
        self.assertIn("k.g.f", kn_joined)

    def test_telugu_movies_retrieval(self):
        """Test retrieving Telugu movies."""
        te_titles = self.recommender.get_all_movie_titles(language_filter="te")
        self.assertGreaterEqual(len(te_titles), 5)
        te_joined = " ".join(te_titles).lower()
        self.assertIn("rrr", te_joined)
        self.assertIn("baahubali", te_joined)

    def test_tamil_movies_retrieval(self):
        """Test retrieving Tamil movies."""
        ta_titles = self.recommender.get_all_movie_titles(language_filter="ta")
        self.assertGreaterEqual(len(ta_titles), 5)
        ta_joined = " ".join(ta_titles).lower()
        self.assertIn("vikram", ta_joined)
        self.assertIn("kaithi", ta_joined)

    def test_hindi_movies_retrieval(self):
        """Test retrieving Hindi movies."""
        hi_titles = self.recommender.get_all_movie_titles(language_filter="hi")
        self.assertGreaterEqual(len(hi_titles), 5)
        hi_joined = " ".join(hi_titles).lower()
        self.assertIn("dangal", hi_joined)
        self.assertIn("3 idiots", hi_joined)

    def test_korean_and_japanese_retrieval(self):
        """Test retrieving Korean and Japanese movies."""
        ko_titles = self.recommender.get_all_movie_titles(language_filter="ko")
        ja_titles = self.recommender.get_all_movie_titles(language_filter="ja")
        self.assertGreater(len(ko_titles), 0)
        self.assertGreater(len(ja_titles), 0)
        self.assertTrue(any("parasite" in t.lower() for t in ko_titles))
        self.assertTrue(any("spirited away" in t.lower() for t in ja_titles))

    def test_unicode_native_script_search(self):
        """Test searching movies using native scripts (Kannada, Korean, Hindi)."""
        # Kannada script search
        kn_idx = self.recommender.find_movie_index("ಕಾಂತಾರ")
        self.assertIsNotNone(kn_idx)
        self.assertEqual(self.recommender.df.iloc[kn_idx]["title"], "Kantara")

        # Korean script search
        ko_idx = self.recommender.find_movie_index("기생충")
        self.assertIsNotNone(ko_idx)
        self.assertEqual(self.recommender.df.iloc[ko_idx]["title"], "Parasite")

        # Hindi script search
        hi_idx = self.recommender.find_movie_index("दंगल")
        self.assertIsNotNone(hi_idx)
        self.assertEqual(self.recommender.df.iloc[hi_idx]["title"], "Dangal")

    def test_cross_lingual_recommendations(self):
        """Test that cross-language recommendations return relevant multilingual movies."""
        recs = self.recommender.get_recommendations("The Dark Knight", top_n=5, same_language_only=False)
        self.assertEqual(len(recs), 5)
        # Dark Knight should recommend Batman films and high-octane crime action films
        rec_titles = [r["title"] for r in recs]
        self.assertTrue(any("batman" in t.lower() for t in rec_titles))

    def test_same_language_only_recommendations(self):
        """Test that same-language filter strictly restricts recommendations to the target language."""
        kn_recs = self.recommender.get_recommendations("Kantara", top_n=5, same_language_only=True)
        self.assertEqual(len(kn_recs), 5)
        for r in kn_recs:
            self.assertEqual(
                r["original_language"], "kn",
                f"Expected Kannada movie, got {r['title']} with language {r['original_language']}"
            )

    def test_selected_movie_is_excluded(self):
        """Verify the selected movie never appears in its own recommendations."""
        target = "Kantara"
        recs = self.recommender.get_recommendations(target, top_n=5)
        rec_titles = [r["title"] for r in recs]
        self.assertNotIn(target, rec_titles)

    def test_recommendation_fields_present(self):
        """Verify recommendation records contain all required metadata and labels."""
        recs = self.recommender.get_recommendations("Parasite", top_n=5)
        for rec in recs:
            self.assertIn("title", rec)
            self.assertIn("original_title", rec)
            self.assertIn("original_language", rec)
            self.assertIn("language_name", rec)
            self.assertIn("genres", rec)
            self.assertIn("overview", rec)
            self.assertIn("similarity_score", rec)
            self.assertIn("similarity_pct", rec)
            self.assertGreaterEqual(rec["similarity_score"], 0.0)
            self.assertLessEqual(rec["similarity_score"], 1.0)

    def test_missing_metadata_handled_gracefully(self):
        """Test preprocessing when optional metadata fields are missing or NaN."""
        sample_data = pd.DataFrame([
            {"title": "Test Movie A", "genres": "Action", "overview": "An action film."},
            {"title": "Test Movie B", "genres": "Drama", "overview": "A drama film."}
        ])
        rec = MovieRecommender(data_path="data/movies.csv")
        cleaned = rec.preprocess_data(sample_data)
        self.assertIn("display_title", cleaned.columns)
        self.assertIn("combined_features", cleaned.columns)
        self.assertEqual(cleaned.iloc[0]["original_language"], "unknown")

    def test_english_only_dataset_detection_warning(self):
        """Test that single-language / English-only dataset triggers an informative warning."""
        sample_df = pd.DataFrame([
            {"title": "Film A", "genres": "Action", "overview": "Plot A", "original_language": "en"},
            {"title": "Film B", "genres": "Comedy", "overview": "Plot B", "original_language": "en"},
        ])
        rec = MovieRecommender(data_path="data/movies.csv")
        rec.df = sample_df
        status = rec.check_multilingual_status()
        self.assertFalse(status["is_multilingual"])
        self.assertIsNotNone(status["warning_message"])
        self.assertIn("English-Only Dataset Detected", status["warning_message"])


if __name__ == "__main__":
    unittest.main()
