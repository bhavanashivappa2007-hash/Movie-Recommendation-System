"""
CineMatch - Multilingual Movie Recommender Engine
=================================================
Content-Based Movie Recommendation System supporting movies from worldwide languages
(Kannada, Telugu, Tamil, Hindi, Malayalam, Korean, Japanese, Chinese, Spanish, French,
German, Italian, Arabic, Turkish, Portuguese, English, etc.).

Uses Unicode-aware TF-IDF Vectorization and Cosine Similarity.
"""

import os
import re
import sys
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure UTF-8 stdout encoding on Windows console
if hasattr(sys.stdout, "reconfigure") and sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class MovieRecommender:
    """
    Multilingual Content-Based Movie Recommender System.
    
    Extracts features from titles, original Unicode titles, genres, overviews,
    keywords, directors, cast, and language metadata, computing Cosine Similarity
    across multi-language feature vectors.
    """

    REQUIRED_COLUMNS = ["title", "genres", "overview"]
    OPTIONAL_COLUMNS = [
        "movie_id", "original_title", "original_language", "keywords",
        "director", "cast", "release_year", "vote_average", "poster_url", "country"
    ]

    # Human-readable and native script names for ISO language codes
    LANGUAGE_MAP: Dict[str, Dict[str, str]] = {
        "kn": {"name": "Kannada", "native": "ಕನ್ನಡ"},
        "te": {"name": "Telugu", "native": "తెలుగు"},
        "ta": {"name": "Tamil", "native": "தமிழ்"},
        "hi": {"name": "Hindi", "native": "हिन्दी"},
        "ml": {"name": "Malayalam", "native": "മലയാളം"},
        "bn": {"name": "Bengali", "native": "বাংলা"},
        "mr": {"name": "Marathi", "native": "मराठी"},
        "pa": {"name": "Punjabi", "native": "ਪੰਜਾਬੀ"},
        "gu": {"name": "Gujarati", "native": "ગુજરાતી"},
        "en": {"name": "English", "native": "English"},
        "ko": {"name": "Korean", "native": "한국어"},
        "ja": {"name": "Japanese", "native": "日本語"},
        "zh": {"name": "Chinese", "native": "中文"},
        "es": {"name": "Spanish", "native": "Español"},
        "fr": {"name": "French", "native": "Français"},
        "de": {"name": "German", "native": "Deutsch"},
        "it": {"name": "Italian", "native": "Italiano"},
        "ar": {"name": "Arabic", "native": "العربية"},
        "tr": {"name": "Turkish", "native": "Türkçe"},
        "pt": {"name": "Portuguese", "native": "Português"},
        "ru": {"name": "Russian", "native": "Русский"},
    }

    def __init__(
        self,
        data_path: str = "data/movies.csv",
        max_features: int = 8000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 1,
    ):
        """
        Initialize the Multilingual Movie Recommender.
        
        Args:
            data_path: File path to the movies CSV dataset.
            max_features: Maximum number of TF-IDF vocabulary features.
            ngram_range: Range of n-values for n-grams.
            min_df: Minimum document frequency for TF-IDF terms.
        """
        self.data_path = data_path
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df

        self.df: Optional[pd.DataFrame] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.similarity_matrix: Optional[np.ndarray] = None

        # Lookup caches for fast retrieval
        self.title_to_index: Dict[str, int] = {}
        self.orig_title_to_index: Dict[str, int] = {}
        self.display_to_index: Dict[str, int] = {}
        self.is_fitted: bool = False

    @classmethod
    def get_language_display_name(cls, code: str) -> str:
        """
        Convert ISO language code to human-readable format.
        Example: 'kn' -> 'Kannada (ಕನ್ನಡ)', 'en' -> 'English'.
        """
        if not code or not isinstance(code, str):
            return "Unknown"
        clean_code = code.strip().lower()
        if clean_code in cls.LANGUAGE_MAP:
            info = cls.LANGUAGE_MAP[clean_code]
            if info["name"] == info["native"]:
                return info["name"]
            return f"{info['name']} ({info['native']})"
        return clean_code.upper()

    @classmethod
    def get_language_short_name(cls, code: str) -> str:
        """
        Convert ISO language code to plain English name.
        Example: 'kn' -> 'Kannada', 'ko' -> 'Korean'.
        """
        if not code or not isinstance(code, str):
            return "Unknown"
        clean_code = code.strip().lower()
        if clean_code in cls.LANGUAGE_MAP:
            return cls.LANGUAGE_MAP[clean_code]["name"]
        return clean_code.upper()

    def load_data(self) -> pd.DataFrame:
        """
        Load dataset from CSV file with UTF-8 encoding support.
        
        Returns:
            pd.DataFrame: Cleaned raw movie dataset.
            
        Raises:
            FileNotFoundError: If the CSV file does not exist.
            ValueError: If required columns are missing or file is empty.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Dataset not found at '{self.data_path}'. Please ensure 'data/movies.csv' exists."
            )

        # Attempt UTF-8 read first, with utf-8-sig fallback
        try:
            df = pd.read_csv(self.data_path, encoding="utf-8")
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(self.data_path, encoding="utf-8-sig")
            except Exception as e:
                raise ValueError(f"Failed to decode CSV dataset from '{self.data_path}': {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to read CSV dataset from '{self.data_path}': {str(e)}")

        if df.empty:
            raise ValueError(f"The dataset at '{self.data_path}' is empty.")

        # Validate required columns
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Dataset is missing required columns: {missing_cols}. Required: {self.REQUIRED_COLUMNS}"
            )

        # Ensure optional columns exist
        for col in self.OPTIONAL_COLUMNS:
            if col not in df.columns:
                if col in ["release_year", "vote_average", "movie_id"]:
                    df[col] = 0
                elif col == "original_language":
                    df[col] = "unknown"
                elif col == "original_title":
                    df[col] = df["title"]
                else:
                    df[col] = ""

        return df

    def check_multilingual_status(self) -> Dict[str, Any]:
        """
        Check whether the dataset contains movies from multiple languages.
        
        Returns:
            Dict containing:
                - is_multilingual (bool)
                - language_counts (dict)
                - unique_languages (list)
                - warning_message (Optional[str])
        """
        if self.df is None:
            raw_df = self.load_data()
        else:
            raw_df = self.df

        if "original_language" not in raw_df.columns:
            return {
                "is_multilingual": False,
                "language_counts": {},
                "unique_languages": [],
                "warning_message": "Dataset lacks an 'original_language' column. All movies are treated as a single language.",
            }

        counts = raw_df["original_language"].fillna("unknown").value_counts().to_dict()
        unique_langs = list(counts.keys())
        is_multi = len(unique_langs) > 1 and not (len(unique_langs) == 1 and unique_langs[0] == "en")

        msg = None
        if not is_multi:
            msg = (
                "⚠️ English-Only Dataset Detected: The loaded dataset contains only English movies (or a single language). "
                "To explore Indian languages (Kannada, Telugu, Tamil, Hindi, Malayalam) and international cinema, "
                "the dataset must be expanded with multilingual records."
            )

        return {
            "is_multilingual": is_multi,
            "language_counts": counts,
            "unique_languages": unique_langs,
            "warning_message": msg,
        }

    @staticmethod
    def _clean_unicode_text(text: Any) -> str:
        """
        Clean text while strictly preserving all Unicode scripts
        (Kannada, Telugu, Tamil, Devanagari, Hangul, CJK, Arabic, etc.).
        """
        if text is None or not isinstance(text, str):
            return ""
        # Lowercase and strip
        s = text.lower().strip()
        # Replace delimiters with spaces
        s = re.sub(r"[,;|/]", " ", s)
        # Remove non-word punctuation while preserving all Unicode alphanumeric characters (\w)
        s = re.sub(r"[^\w\s\-]", " ", s, flags=re.UNICODE)
        return " ".join(s.split())

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean missing values, normalize multilingual text, build display titles,
        and construct the multi-attribute feature soup.
        
        Args:
            df: Raw DataFrame.
            
        Returns:
            pd.DataFrame: Cleaned DataFrame with 'combined_features', 'display_title', and 'language_name'.
        """
        df = df.copy()

        # Ensure essential columns exist even if raw dataframe didn't pass load_data
        if "title" not in df.columns:
            df["title"] = "Untitled"
        if "original_title" not in df.columns:
            df["original_title"] = df["title"]
        if "original_language" not in df.columns:
            df["original_language"] = "unknown"

        # Fill missing values
        text_cols = ["genres", "overview", "keywords", "director", "cast", "poster_url", "country", "original_title", "original_language"]
        for col in text_cols:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str).str.strip()

        # Handle numeric values
        if "release_year" in df.columns:
            df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(0).astype(int)
        else:
            df["release_year"] = 0

        if "vote_average" in df.columns:
            df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).astype(float)
        else:
            df["vote_average"] = 0.0

        # Human-readable language column
        df["language_name"] = df["original_language"].apply(self.get_language_display_name)
        df["language_short"] = df["original_language"].apply(self.get_language_short_name)

        # Construct clear display title distinguishing remakes and language versions
        def build_display_title(row):
            title = str(row["title"]).strip()
            orig = str(row["original_title"]).strip()
            lang = str(row["language_short"]).strip()
            year = int(row["release_year"])
            
            year_str = f", {year}" if year > 0 else ""
            if orig and orig.lower() != title.lower():
                return f"{title} ({orig}) [{lang}{year_str}]"
            return f"{title} [{lang}{year_str}]"

        df["display_title"] = df.apply(build_display_title, axis=1)

        # De-duplicate by unique movie identifier if available, otherwise display_title
        if "movie_id" in df.columns and df["movie_id"].nunique() > 0:
            df = df.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)
        else:
            df = df.drop_duplicates(subset=["display_title"]).reset_index(drop=True)

        # Multilingual Feature Soup:
        # 1. Cleaned genres (weighted x3)
        # 2. Cleaned keywords (weighted x2)
        # 3. Cleaned director (weighted x2)
        # 4. Cleaned cast (weighted x1)
        # 5. Cleaned plot overview (weighted x1)
        # 6. Title and Original Script Title (weighted x2)
        # 7. Language code token
        clean_genres = df["genres"].apply(self._clean_unicode_text)
        clean_keywords = df["keywords"].apply(self._clean_unicode_text)
        clean_director = df["director"].apply(self._clean_unicode_text)
        clean_cast = df["cast"].apply(self._clean_unicode_text)
        clean_overview = df["overview"].apply(self._clean_unicode_text)
        clean_title = df["title"].apply(self._clean_unicode_text)
        clean_orig_title = df["original_title"].apply(self._clean_unicode_text)
        clean_lang = df["original_language"].apply(lambda x: f"lang_{str(x).lower().strip()}")

        df["combined_features"] = (
            (clean_title + " ") * 2 +
            (clean_orig_title + " ") * 2 +
            (clean_genres + " ") * 3 +
            (clean_keywords + " ") * 2 +
            (clean_director + " ") * 2 +
            clean_cast + " " +
            clean_overview + " " +
            clean_lang
        ).str.strip()

        # Fallback for movies with empty metadata
        df["combined_features"] = df["combined_features"].apply(
            lambda x: x if len(x) > 0 else "cinema movie film"
        )

        return df

    def fit(self) -> "MovieRecommender":
        """
        Fit the TF-IDF vectorizer and calculate pairwise Cosine Similarity.
        Uses Unicode-aware token pattern `(?u)\\b\\w+\\b` to index non-Latin scripts.
        """
        raw_df = self.load_data()
        self.df = self.preprocess_data(raw_df)

        # Unicode-enabled TF-IDF Vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            token_pattern=r"(?u)\b\w+\b",  # (?u) activates Python Unicode word matching
        )

        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.df["combined_features"])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # Build comprehensive title and Unicode lookup maps
        self.title_to_index = {}
        self.orig_title_to_index = {}
        self.display_to_index = {}

        for idx, row in self.df.iterrows():
            title_key = row["title"].strip().lower()
            orig_key = row["original_title"].strip().lower()
            display_key = row["display_title"].strip().lower()

            if title_key not in self.title_to_index:
                self.title_to_index[title_key] = idx
            if orig_key and orig_key not in self.orig_title_to_index:
                self.orig_title_to_index[orig_key] = idx
            self.display_to_index[display_key] = idx

        self.is_fitted = True
        return self

    def find_movie_index(self, query_str: str) -> Optional[int]:
        """
        Flexible search for movie index matching display title, English title,
        native Unicode script title, or substring.
        """
        if not self.is_fitted or self.df is None:
            raise RuntimeError("Recommender model has not been fitted. Call fit() first.")

        query = query_str.strip().lower()

        # 1. Exact match on display_title
        if query in self.display_to_index:
            return self.display_to_index[query]

        # 2. Exact match on English title
        if query in self.title_to_index:
            return self.title_to_index[query]

        # 3. Exact match on native script original_title (e.g. 'ಕಾಂತಾರ', '기생충')
        if query in self.orig_title_to_index:
            return self.orig_title_to_index[query]

        # 4. Strip brackets or parentheses and re-check
        clean_base = re.sub(r"\s*\[.*?\]|\s*\(.*?\)", "", query).strip()
        if clean_base in self.title_to_index:
            return self.title_to_index[clean_base]
        if clean_base in self.orig_title_to_index:
            return self.orig_title_to_index[clean_base]

        # 5. Substring match across display titles
        for disp, idx in self.display_to_index.items():
            if query in disp or clean_base in disp:
                return idx

        return None

    def get_movie_details(self, movie_name: str) -> Optional[Dict[str, Any]]:
        """Retrieve full metadata record for a selected movie."""
        idx = self.find_movie_index(movie_name)
        if idx is None or self.df is None:
            return None
        return self.df.iloc[idx].to_dict()

    def get_recommendations(
        self,
        movie_name: str,
        top_n: int = 5,
        genre_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        same_language_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Generate top N movie recommendations based on Cosine Similarity.
        
        Args:
            movie_name: The selected movie title, original script title, or display title.
            top_n: Number of recommendations to return (default: 5).
            genre_filter: Optional genre string (e.g., 'Action').
            language_filter: Optional language code or name to filter recommendations.
            same_language_only: If True, forces recommendations to share the selected movie's language.
            
        Returns:
            List[Dict[str, Any]]: Recommended movies with similarity score and metadata.
            
        Raises:
            ValueError: If the movie cannot be found in the dataset.
        """
        if not self.is_fitted or self.similarity_matrix is None or self.df is None:
            raise RuntimeError("Recommender model has not been fitted. Call fit() first.")

        idx = self.find_movie_index(movie_name)
        if idx is None:
            raise ValueError(f"Movie '{movie_name}' was not found in the dataset.")

        selected_row = self.df.iloc[idx]
        selected_lang = selected_row["original_language"].lower().strip()

        # Extract similarity scores vector
        sim_scores = list(enumerate(self.similarity_matrix[idx]))

        # Sort descending by similarity score
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        recommendations: List[Dict[str, Any]] = []

        for movie_idx, score in sim_scores:
            # Prevent selected movie from appearing in its own recommendations
            if movie_idx == idx:
                continue

            movie_row = self.df.iloc[movie_idx]
            movie_lang = movie_row["original_language"].lower().strip()

            # Same-language constraint
            if same_language_only and movie_lang != selected_lang:
                continue

            # Target language filter constraint
            if language_filter and language_filter.lower() not in ["all", "all languages"]:
                lang_target = language_filter.lower().strip()
                match_lang = (
                    movie_lang == lang_target or
                    movie_row["language_name"].lower().startswith(lang_target) or
                    movie_row["language_short"].lower() == lang_target
                )
                if not match_lang:
                    continue

            # Genre filter constraint
            if genre_filter and genre_filter.lower() not in ["all", "all genres"]:
                movie_genres = [g.strip().lower() for g in movie_row["genres"].split(",")]
                if genre_filter.lower() not in movie_genres:
                    continue

            rec_dict = movie_row.to_dict()
            rec_dict["similarity_score"] = float(score)
            rec_dict["similarity_pct"] = round(float(score) * 100, 1)
            recommendations.append(rec_dict)

            if len(recommendations) >= top_n:
                break

        return recommendations

    def get_all_movie_titles(self, language_filter: Optional[str] = None) -> List[str]:
        """
        Get sorted list of display titles, optionally filtered by language.
        
        Args:
            language_filter: Optional language code or name. If 'All' or None, returns all movies.
            
        Returns:
            List[str]: Display titles.
        """
        if not self.is_fitted or self.df is None:
            return []

        if not language_filter or language_filter.lower() in ["all", "all languages"]:
            subset = self.df
        else:
            l_query = language_filter.lower().strip()
            mask = (
                (self.df["original_language"].str.lower() == l_query) |
                (self.df["language_name"].str.lower().str.startswith(l_query)) |
                (self.df["language_short"].str.lower() == l_query)
            )
            subset = self.df[mask]

        return sorted(subset["display_title"].tolist(), key=lambda s: s.lower())

    def get_available_languages(self) -> List[Dict[str, Any]]:
        """
        Get list of all languages present in the dataset with movie counts.
        
        Returns:
            List of dicts: [{'code': 'kn', 'display': 'Kannada (ಕನ್ನಡ)', 'count': 10}, ...]
        """
        if not self.is_fitted or self.df is None:
            return []

        counts = self.df["original_language"].value_counts()
        results = []
        for code, count in counts.items():
            results.append({
                "code": str(code),
                "display": self.get_language_display_name(str(code)),
                "short": self.get_language_short_name(str(code)),
                "count": int(count),
            })
        # Sort by movie count descending
        return sorted(results, key=lambda x: x["count"], reverse=True)

    def get_all_genres(self) -> List[str]:
        """Get sorted list of all unique individual genres."""
        if not self.is_fitted or self.df is None:
            return []

        genres_set = set()
        for g_str in self.df["genres"].dropna():
            for g in str(g_str).split(","):
                cleaned = g.strip()
                if cleaned:
                    genres_set.add(cleaned)
        return sorted(list(genres_set))

    def get_stats(self) -> Dict[str, Any]:
        """Get dataset and model statistics."""
        if not self.is_fitted or self.df is None:
            return {}

        years = self.df["release_year"][self.df["release_year"] > 0]
        return {
            "total_movies": len(self.df),
            "unique_languages": self.df["original_language"].nunique(),
            "unique_genres": len(self.get_all_genres()),
            "year_min": int(years.min()) if not years.empty else 0,
            "year_max": int(years.max()) if not years.empty else 0,
            "vocab_size": self.tfidf_matrix.shape[1] if self.tfidf_matrix is not None else 0,
        }


# Direct script execution test
if __name__ == "__main__":
    print("=" * 65)
    print(" CineMatch Multilingual Engine - Quick Validation Test")
    print("=" * 65)

    engine = MovieRecommender(data_path="data/movies.csv")
    engine.fit()

    stats = engine.get_stats()
    print(f"[OK] Total movies loaded: {stats['total_movies']}")
    print(f"[OK] Unique languages represented: {stats['unique_languages']}")
    print(f"[OK] Vocabulary features: {stats['vocab_size']}")

    langs = engine.get_available_languages()
    print("\nLanguages in dataset:")
    for l in langs:
        print(f"  - {l['display']} ({l['code']}): {l['count']} movies")

    test_queries = [
        ("Kantara", False),
        ("Kantara", True),
        ("Parasite", False),
        ("The Dark Knight", False),
    ]

    for title, same_lang in test_queries:
        mode = "Same Language" if same_lang else "Cross-Language"
        print(f"\nRecommendations for: {title} ({mode})")
        recs = engine.get_recommendations(title, top_n=5, same_language_only=same_lang)
        for i, r in enumerate(recs, 1):
            print(
                f"  {i}. {r['title']} ({r['original_title']}) [{r['language_name']}] | "
                f"Similarity Score: {r['similarity_pct']}% | Genres: {r['genres']}"
            )
    print("\n[SUCCESS] Multilingual engine operational!")
