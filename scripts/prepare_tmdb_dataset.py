"""
Dataset Preparation & Expansion Script
======================================
This utility script processes the public TMDB 5000 Movie Dataset from Kaggle
(tmdb_5000_movies.csv & tmdb_5000_credits.csv) and converts it into the
standard format expected by CineMatch: data/movies.csv.

Instructions:
1. Download TMDB 5000 dataset from Kaggle:
   https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Place 'tmdb_5000_movies.csv' and 'tmdb_5000_credits.csv' into the 'data/' folder.
3. Run this script:
   python scripts/prepare_tmdb_dataset.py
4. The script will generate / update 'data/movies.csv' automatically.
"""

import ast
import json
import os
import sys
import pandas as pd


def parse_names(obj, max_items=5):
    """Extract list of names from stringified JSON lists."""
    if not isinstance(obj, str) or not obj.strip():
        return ""
    try:
        data = ast.literal_eval(obj)
        if isinstance(data, list):
            names = [item["name"] for item in data if isinstance(item, dict) and "name" in item]
            return ", ".join(names[:max_items])
    except Exception:
        pass
    return ""


def parse_director(obj):
    """Extract director name from stringified crew list."""
    if not isinstance(obj, str) or not obj.strip():
        return ""
    try:
        data = ast.literal_eval(obj)
        if isinstance(data, list):
            directors = [
                item["name"]
                for item in data
                if isinstance(item, dict) and item.get("job") == "Director"
            ]
            return ", ".join(directors)
    except Exception:
        pass
    return ""


def main():
    print("=" * 60)
    print(" CineMatch - TMDB 5000 Dataset Processor")
    print("=" * 60)

    movies_path = os.path.join("data", "tmdb_5000_movies.csv")
    credits_path = os.path.join("data", "tmdb_5000_credits.csv")
    output_path = os.path.join("data", "movies.csv")

    if not os.path.exists(movies_path) or not os.path.exists(credits_path):
        print("\n[INFO] Full TMDB 5000 raw files not found:")
        if not os.path.exists(movies_path):
            print(f"  - Missing: {movies_path}")
        if not os.path.exists(credits_path):
            print(f"  - Missing: {credits_path}")

        print("\n--> CineMatch already includes a curated dataset at 'data/movies.csv'!")
        print("    You can run 'streamlit run app.py' immediately without downloading anything.")
        print("\n--> If you wish to expand the dataset to 5,000 movies in the future:")
        print("    1. Download 'tmdb_5000_movies.csv' and 'tmdb_5000_credits.csv' from Kaggle:")
        print("       https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
        print("    2. Place both CSV files into the 'data/' folder.")
        print("    3. Re-run: python scripts/prepare_tmdb_dataset.py")
        sys.exit(0)

    print(f"\n[1/4] Reading {movies_path} and {credits_path}...")
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)

    print(f"[2/4] Merging datasets on movie title...")
    # Standardize column name
    if "movie_id" in credits_df.columns:
        credits_df = credits_df.rename(columns={"movie_id": "id"})
    merged = movies_df.merge(credits_df[["id", "cast", "crew"]], on="id", how="left")

    print("[3/4] Parsing JSON features (genres, keywords, cast, director)...")
    cleaned = pd.DataFrame()
    cleaned["movie_id"] = merged["id"]
    cleaned["title"] = merged["title"]
    cleaned["genres"] = merged["genres"].apply(lambda x: parse_names(x, max_items=5))
    cleaned["overview"] = merged["overview"].fillna("")
    cleaned["keywords"] = merged["keywords"].apply(lambda x: parse_names(x, max_items=8))
    cleaned["director"] = merged["crew"].apply(parse_director)
    cleaned["cast"] = merged["cast"].apply(lambda x: parse_names(x, max_items=6))

    # Extract release year
    cleaned["release_year"] = pd.to_datetime(merged["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
    cleaned["vote_average"] = merged["vote_average"].fillna(0.0)
    cleaned["poster_url"] = ""  # TMDB raw dataset does not include direct poster paths

    # Filter out empty entries
    cleaned = cleaned.dropna(subset=["title"]).drop_duplicates(subset=["title"])

    print(f"[4/4] Saving cleaned dataset to {output_path} ({len(cleaned)} movies)...")
    cleaned.to_csv(output_path, index=False)
    print("\n[SUCCESS] Dataset prepared successfully!")


if __name__ == "__main__":
    main()
