# 🎬 CineMatch – Multilingual Movie Recommendation System

> **A Multilingual Content-Based Movie Recommendation Web Application built with Python, Scikit-learn, Pandas, and Streamlit.**  
> *Developed as an Artificial Intelligence & Machine Learning (AIML) Engineering College Mini Project.*

---

## 📌 Table of Contents

1. [Project Overview](#project-overview)
2. [Why Multilingual Recommendation?](#why-multilingual-recommendation)
3. [Supported Languages Worldwide](#supported-languages-worldwide)
4. [Dataset Architecture & CSV Columns](#dataset-architecture--csv-columns)
5. [How Multilingual Machine Learning Works](#how-multilingual-machine-learning-works)
   - [Unicode-Preserving Text Preprocessing](#unicode-preserving-text-preprocessing)
   - [Multilingual Feature Soup](#multilingual-feature-soup)
   - [Unicode-Enabled TF-IDF Vectorization](#unicode-enabled-tf-idf-vectorization)
   - [Cosine Similarity & Cross-Lingual vs Same-Language Matching](#cosine-similarity--cross-lingual-vs-same-language-matching)
6. [Interactive User Interface Features](#interactive-user-interface-features)
7. [Installation & Setup Guide](#installation--setup-guide)
8. [How to Run the Application](#how-to-run-the-application)
9. [Running Automated Tests](#running-automated-tests)
10. [How to Add More Languages & Movies](#how-to-add-more-languages--movies)
11. [Troubleshooting & Common Errors](#troubleshooting--common-errors)
12. [Known Limitations & Future Scope](#known-limitations--future-scope)
13. [Academic Disclaimer](#academic-disclaimer)

---

## 1. Project Overview

**CineMatch** is an intelligent, content-based movie recommendation platform capable of discovering and recommending cinema from **across the globe**. Unlike traditional systems that restrict users to English Hollywood titles, CineMatch seamlessly analyzes and recommends films from **Indian regional cinema** (Kannada, Telugu, Tamil, Hindi, Malayalam, Bengali, Marathi, Punjabi, Gujarati) as well as **international cinema** (Korean, Japanese, Chinese, Spanish, French, German, Italian, Arabic, Turkish, Portuguese, and English).

The system uses **Natural Language Processing (NLP)** to map movies into a high-dimensional vector space. Users can explore cross-lingual narrative connections (e.g., finding how an Indian folklore action thriller relates to international epics) or restrict recommendations exclusively to their chosen language.

---

## 2. Why Multilingual Recommendation?

Conventional movie datasets (such as generic samples) are almost entirely English-dominated and lack native-script representations. When applied naively:
1. Standard regex tokenizers (`[A-Za-z0-9]`) strip non-Latin characters, destroying titles written in Kannada (ಕನ್ನಡ), Telugu (తెలుగు), Tamil (தமிழ்), Devanagari (हिन्दी), Hangul (한국어), or CJK (日本語/中文).
2. Users who speak regional languages cannot discover cinema in their mother tongue.
3. Cross-cultural recommendations are lost.

CineMatch solves this by integrating **Unicode-aware text tokenization**, **native-script preservation**, **language ISO metadata**, and a **curated 166-movie multilingual dataset**.

---

## 3. Supported Languages Worldwide

CineMatch dynamically discovers languages directly from the dataset's `original_language` column. Currently, **20 languages** are verified and included:

### 🇮🇳 Indian Languages:
| Language | Native Script | Code | Example Titles in Dataset |
| :--- | :--- | :--- | :--- |
| **Kannada** | ಕನ್ನಡ | `kn` | *Kantara* (ಕಾಂತಾರ), *K.G.F: Chapter 1 & 2* (ಕೆ.ಜಿ.ಎಫ್), *777 Charlie* (೭೭೭ ಚಾರ್ಲಿ), *Lucia* (ಲೂಸಿಯಾ), *Ulidavaru Kandanthe* (ಉಳಿದವರು ಕಂಡಂತೆ), *Kirik Party* (ಕಿರಿಕ್ ಪಾರ್ಟಿ) |
| **Telugu** | తెలుగు | `te` | *RRR* (రౌద్రం రణం రుధిరం), *Baahubali: 1 & 2* (బాహుబలి), *Pushpa: The Rise* (పుష్ప), *Eega* (ఈగ), *Jersey* (జెర్సీ), *Sita Ramam* (సీతా రామం) |
| **Tamil** | தமிழ் | `ta` | *Vikram* (விக்ரம்), *Kaithi* (கைதி), *Asuran* (அசுரன்), *Super Deluxe* (சூப்பர் டீலக்ஸ்), *96* (96), *Jai Bhim* (ஜெய் பீம்) |
| **Hindi** | हिन्दी | `hi` | *Dangal* (दंगल), *3 Idiots* (३ इडियट्स), *Gangs of Wasseypur* (गैंग्स ऑफ वासेपुर), *Taare Zameen Par* (तारे ज़मीन पर), *Andhadhun* (अंधाधुन), *Tumbbad* (तुम्बाड) |
| **Malayalam** | മലയാളം | `ml` | *Manjummel Boys* (മഞ്ഞുമ്മൽ ബോയ്സ്), *Drishyam* (ദൃശ്യം), *Kumbalangi Nights* (കുമ്പളങ്ങി നൈറ്റ്സ്), *Premam* (പ്രേമം), *Bangalore Days* (ബാംഗ്ലൂർ ഡേയ്സ്), *Aavesham* (ആവേശം) |
| **Bengali** | বাংলা | `bn` | *Pather Panchali* (পথের পাঁচালী) |
| **Marathi** | मराठी | `mr` | *Sairat* (सैराट) |
| **Punjabi** | ਪੰਜਾਬੀ | `pa` | *Carry On Jatta* (ਕੈਰੀ ਆਨ ਜੱਟਾ) |
| **Gujarati** | ગુજરાતી | `gu` | *Hellaro* (હેಲ್ಲારો) |

### 🌏 International Languages:
| Language | Native Script | Code | Example Titles in Dataset |
| :--- | :--- | :--- | :--- |
| **Korean** | 한국어 | `ko` | *Parasite* (기생충), *Train to Busan* (부산행), *Oldboy* (올드보이), *Memories of Murder* (살인의 추억), *The Handmaiden* (아가씨) |
| **Japanese** | 日本語 | `ja` | *Spirited Away* (千と千尋の神隠し), *Your Name* (君の名は。), *Princess Mononoke* (もののけ姫), *Seven Samurai* (七人の侍), *Demon Slayer: Mugen Train* (鬼滅の刃) |
| **Chinese** | 中文 | `zh` | *Crouching Tiger, Hidden Dragon* (卧虎藏龙), *In the Mood for Love* (花样年华) |
| **Spanish** | Español | `es` | *Pan's Labyrinth* (El laberinto del fauno), *Roma*, *The Secret in Their Eyes* (El secreto de sus ojos) |
| **French** | Français | `fr` | *Amélie* (Le Fabuleux Destin d'Amélie Poulain), *The Intouchables* (Intouchables) |
| **German** | Deutsch | `de` | *The Lives of Others* (Das Leben der Anderen), *Run Lola Run* (Lola rennt), *Downfall* (Der Untergang) |
| **Italian** | Italiano | `it` | *Cinema Paradiso* (Nuovo Cinema Paradiso), *Life Is Beautiful* (La vita è bella) |
| **Arabic** | العربية | `ar` | *Capernaum* (كفرناحوم) |
| **Turkish** | Türkçe | `tr` | *Miracle in Cell No. 7* (7. Koğuştaki Mucize) |
| **Portuguese** | Português | `pt` | *City of God* (Cidade de Deus) |
| **English** | English | `en` | *Inception*, *The Dark Knight*, *Interstellar*, *The Avengers*, *Toy Story*, *Pulp Fiction*, *The Matrix*, etc. |

---

## 4. Dataset Architecture & CSV Columns

The dataset is stored in UTF-8 encoding at `data/movies.csv` with the following schema:

| Column Name | Type | Description | Example |
| :--- | :--- | :--- | :--- |
| `movie_id` | Integer | Unique TMDB / catalog identifier | `961323` |
| `title` | String | Transliterated or international English title | `Kantara` |
| `original_title`| String | Movie title in native Unicode script | `ಕಾಂತಾರ` |
| `original_language`| String | ISO 639-1 two-letter language code | `kn` |
| `genres` | String | Comma-separated genre labels | `Action, Adventure, Drama, Thriller` |
| `overview` | String | Thematic plot summary | `In the coastal forests of Karnataka...` |
| `keywords` | String | Key narrative motifs and thematic tags | `demigod, bhoota kola, folklore, land conflict` |
| `director` | String | Director name(s) | `Rishab Shetty` |
| `cast` | String | Key actors and actresses | `Rishab Shetty, Sapthami Gowda, Kishore` |
| `release_year` | Integer | Year of theatrical release | `2022` |
| `vote_average` | Float | Viewer rating score (out of 10) | `8.1` |
| `poster_url` | String | High-resolution poster URL | `https://image.tmdb.org/t/p/w500/...` |
| `country` | String | Country of origin | `India` |

---

## 5. How Multilingual Machine Learning Works

```
Raw Multilingual CSV (data/movies.csv)
  [Titles, Native Scripts, Genres, Keywords, Director, Cast, Overview, Language]
                        │
                        ▼
    Unicode-Aware Normalization (re.UNICODE)
    Preserves Kannada, Telugu, Tamil, Devanagari, Hangul, CJK
                        │
                        ▼
    Weighted Metadata Feature Soup
    (Title x2) + (OrigTitle x2) + (Genres x3) + (Keywords x2) + (Director x2) + Cast + Overview + LangToken
                        │
                        ▼
    Unicode TF-IDF Vectorizer
    token_pattern = r"(?u)\b\w+\b", Unigrams + Bigrams (1, 2)
                        │
                        ▼
    High-Dimensional Sparse Vector Matrix (8,000 Features)
                        │
                        ▼
    Pairwise Cosine Similarity Matrix: S = (A · B) / (||A|| ||B||)
                        │
                        ▼
    Ranking & Post-Filtering Engine
    - Self-Exclusion: Query movie dropped
    - Same-Language Filter: Restricts to selected movie language (Optional)
    - Genre Filter: Restricts to selected genre (Optional)
    - Output: Top 5 Recommendations with Similarity Score %
```

### 1. Unicode-Preserving Text Preprocessing
Standard regex `[a-zA-Z0-9]` strips non-Latin scripts. In CineMatch, text cleaning uses Python's `re.UNICODE` flag:
```python
# Preserves all Unicode alphanumeric characters across all scripts:
re.sub(r"[^\w\s\-]", " ", text, flags=re.UNICODE)
```

### 2. Multilingual Feature Soup
We construct a rich textual representation:
$$\text{Soup} = (\text{Title} \times 2) + (\text{OriginalTitle} \times 2) + (\text{Genres} \times 3) + (\text{Keywords} \times 2) + (\text{Director} \times 2) + \text{Cast} + \text{Overview} + \text{LangToken}$$
- Multiplying genres and director amplifies thematic consistency.
- Including native script titles (`ಕಾಂತಾರ`, `기생충`) ensures users can search in their mother tongue.

### 3. Unicode-Enabled TF-IDF Vectorization
In `scikit-learn`, the default regex only captures two-letter ASCII tokens. We pass:
```python
TfidfVectorizer(
    stop_words="english",
    token_pattern=r"(?u)\b\w+\b",  # (?u) enables Unicode token extraction
    ngram_range=(1, 2),
    max_features=8000
)
```

### 4. Cosine Similarity & Cross-Lingual vs Same-Language Matching
Cosine similarity measures the angle between movie vectors:
$$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
- **Cross-Lingual Mode (Default)**: Finds thematically similar cinema worldwide regardless of language (e.g. matching *The Dark Knight* with Tamil vigilante-crime thriller *Vikram*).
- **Same-Language Mode**: Users can toggle `"Same Language Only"` to restrict recommendations exclusively to the selected film's language (e.g., getting only Kannada films for *Kantara*).

---

## 6. Interactive User Interface Features

- 🌐 **Language Filter Dropdown**: Displays readable language names (e.g. `Kannada (ಕನ್ನಡ) (10 movies)`) instead of raw codes (`kn`).
- 🔄 **Dynamic Catalog Filtering**: Selecting a language instantly updates the movie dropdown to show only films belonging to that language. Choosing "All Languages" shows the full global catalog.
- 🔤 **Bilingual Search Box**: Search titles by typing in English or native script (e.g., `Kantara` or `ಕಾಂತಾರ`, `Parasite` or `기생충`, `Dangal` or `दंगल`).
- 🎯 **Selected Movie Spotlight**: Highlights the chosen movie's poster, English & original title, language badge, country, release year, rating, director, cast, and overview.
- 🍿 **Responsive 5-Card Grid**: Displays recommendations with posters (and local SVG fallback), language pill, star rating, genre tags, expandable plot synopsis, and **Similarity Score %** (clearly labeled as similarity score, not probability).
- 🔒 **Same Language Only Toggle**: Optional checkbox in the sidebar for users who prefer regional language suggestions.
- ⚠️ **English-Only Dataset Warning**: Automatically detects if an imported dataset contains only English movies and displays an alert advising dataset expansion.

---

## 7. Installation & Setup Guide

### Step 1: Open Terminal in VS Code
```powershell
cd "c:\Users\Bhavana S\OneDrive\Desktop\movie recommendation system"
```

### Step 2: Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Required Packages
```powershell
pip install -r requirements.txt
```

---

## 8. How to Run the Application

Launch the Streamlit web app:

```powershell
streamlit run app.py
```
*(Or via virtual environment path: `.\venv\Scripts\streamlit.exe run app.py`)*

Open your browser at:
👉 **`http://localhost:8501`**

---

## 9. Running Automated Tests

Run the unit test suite to verify language retrieval, Unicode search, and recommendation filters:

```powershell
python -m unittest test_recommender.py -v
```

**Verification Results (13/13 Passed):**
```
test_cross_lingual_recommendations ... ok
test_english_only_dataset_detection_warning ... ok
test_hindi_movies_retrieval ... ok
test_kannada_movies_retrieval ... ok
test_korean_and_japanese_retrieval ... ok
test_missing_metadata_handled_gracefully ... ok
test_multilingual_dataset_diversity ... ok
test_recommendation_fields_present ... ok
test_same_language_only_recommendations ... ok
test_selected_movie_is_excluded ... ok
test_tamil_movies_retrieval ... ok
test_telugu_movies_retrieval ... ok
test_unicode_native_script_search ... ok

Ran 13 tests in 0.175s
OK
```

---

## 10. How to Add More Languages & Movies

To add more regional or international titles to CineMatch:

1. Open `data/movies.csv` in VS Code or Excel (save with **UTF-8** encoding).
2. Add a new row following this template:
   ```csv
   movie_id,title,original_title,original_language,genres,overview,keywords,director,cast,release_year,vote_average,poster_url,country
   999999,Title Name,ಮೂಲ ಶೀರ್ಷಿಕೆ,kn,"Action, Drama","Plot synopsis in English or native language...","keywords, separated, by comma",Director Name,"Actor 1, Actor 2",2024,8.0,https://image.tmdb.org/t/p/w500/...,India
   ```
3. Save the file and restart Streamlit. The application will automatically detect the new language and update all dropdowns and similarity matrices!

---

## 11. Troubleshooting & Common Errors

### 1. `UnicodeEncodeError: 'charmap' codec can't encode characters` in Windows Terminal
- **Cause**: Windows command prompt defaults to CP1252 character encoding instead of UTF-8.
- **Solution**: In Python scripts, add:
  ```python
  import sys
  if hasattr(sys.stdout, "reconfigure"):
      sys.stdout.reconfigure(encoding="utf-8")
  ```
  In Streamlit, the web browser handles UTF-8 automatically.

### 2. Non-English titles showing question marks (`???`)
- **Cause**: The CSV was saved in ANSI or ASCII format instead of UTF-8.
- **Solution**: Save `data/movies.csv` using UTF-8 encoding in VS Code (click the encoding in the bottom right status bar and select *Save with Encoding* $\rightarrow$ *UTF-8*).

### 3. Movie posters not displaying when offline
- **Solution**: CineMatch includes [`assets/poster_placeholder.svg`](file:///c:/Users/Bhavana%20S/OneDrive/Desktop/movie%20recommendation%20system/assets/poster_placeholder.svg) as an automatic local fallback. The app continues to function seamlessly without internet access.

---

## 12. Known Limitations & Future Scope

### Limitations:
1. **Lexical Matching**: TF-IDF relies on token overlap; it does not map semantic word embeddings across non-overlapping words without an overview bridge.
2. **Catalog Scope**: The bundled offline dataset contains 166 verified movies across 20 languages.

### Future Scope:
- 🚀 **Multilingual Sentence Transformers**: Integrate `paraphrase-multilingual-MiniLM-L12-v2` for cross-lingual zero-shot semantic matching.
- 🚀 **Live TMDB Multilingual API**: Real-time fetching of regional teasers, trailers, and streaming provider links.
- 🚀 **Voice Search**: Allow users to speak movie titles in Kannada, Telugu, Tamil, or Hindi.

---

## 13. Academic Disclaimer

This project is developed for **academic and educational purposes** in an Artificial Intelligence & Machine Learning engineering curriculum. All trademarks, poster artworks, and copyrights belong to their respective film producers and TMDB.
