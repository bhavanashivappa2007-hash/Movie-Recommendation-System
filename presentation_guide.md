# 🎓 CineMatch – Multilingual College Project Presentation & Viva Guide

> **Project Name:** CineMatch – Multilingual Movie Recommendation System Using Python and Machine Learning  
> **Course:** Bachelor of Engineering (B.E. / B.Tech) in Artificial Intelligence & Machine Learning  
> **Core Concepts:** Multilingual Natural Language Processing (NLP), TF-IDF Vectorization, Unicode Script Preservation, Cosine Similarity  

---

## 📌 Executive Summary for Viva Examinations

> **Fundamental Principle:**  
> **CineMatch is a RECOMMENDATION SYSTEM based on multidimensional feature similarity, NOT a predictive model forecasting movie success or revenue.**  
> It analyzes textual and metadata features across 20 worldwide languages (including Kannada, Telugu, Tamil, Hindi, Malayalam, Korean, Japanese, and English) to find films sharing comparable themes, genres, directorial styles, and narrative elements.

---

## 1. Problem Statement

Commercial streaming platforms and naive recommendation engines are largely **English-centric**. Most open datasets and algorithms:
1. Strip non-Latin scripts (Brahmic scripts for Indian languages, Hangul, CJK), rendering regional titles unrecognizable.
2. Force users into English-only search spaces.
3. Ignore regional Indian cinema (Kannada, Telugu, Tamil, Hindi, Malayalam) and prominent foreign cinema (Korean, Japanese, European).

**Our Proposed Solution:**  
A lightweight, transparent, and offline-capable **Multilingual Content-Based Recommendation System** that preserves Unicode native scripts, supports cross-lingual thematic recommendations as well as regional same-language filtering, and operates without paid third-party API dependencies.

---

## 2. Key Objectives

1. Support movies across **Indian regional languages** and **international cinema**.
2. Preserve native Unicode characters (`kn`, `te`, `ta`, `hi`, `ml`, `ko`, `ja`, `zh`, etc.) throughout data ingestion, preprocessing, and vectorization.
3. Provide intuitive language filtering with human-readable language names (e.g. `Kannada (ಕನ್ನಡ)`, `Korean (한국어)`).
4. Implement both **Cross-Language Matching** (discovering global cinema sharing similar themes) and **Same-Language Filtering** (confining recommendations to the selected movie's language).
5. Ensure robust error handling, offline poster fallbacks, and single-language dataset warnings.

---

## 3. System Architecture & Multilingual Pipeline

```
                               +-----------------------------------+
                               |     User Browser (Streamlit)      |
                               +-----------------+-----------------+
                                                 |
                       +-------------------------+-------------------------+
                       |                                                   |
                       v                                                   v
         +---------------------------+                       +---------------------------+
         |     Language Selector     |                       |    Bilingual Search Box   |
         |  - All Languages          |                       |  - Type in English        |
         |  - Kannada (ಕನ್ನಡ)        |                       |  - Type in Native Script  |
         |  - Telugu (తెలుగు)...     |                       |    (ಕಾಂತಾರ, 기생충, etc.)  |
         +-------------+-------------+                       +-------------+-------------+
                       |                                                   |
                       +-------------------------+-------------------------+
                                                 |
                                                 v
                               +-----------------------------------+
                               |       Multilingual ML Engine      |
                               |          (recommender.py)         |
                               +-----------------+-----------------+
                                                 |
                                                 v
                               +-----------------------------------+
                               |   Unicode Text Cleaning & Soup    |
                               |   re.UNICODE regex (?u)\b\w+\b    |
                               |   (Preserves Non-Latin Scripts)   |
                               +-----------------+-----------------+
                                                 |
                                                 v
                               +-----------------------------------+
                               |      Unicode TF-IDF Matrix        |
                               |       (8,000 Dimensions)          |
                               +-----------------+-----------------+
                                                 |
                                                 v
                               +-----------------------------------+
                               |     Cosine Similarity Matrix      |
                               |    S = (A · B) / (||A|| ||B||)    |
                               +-----------------+-----------------+
                                                 |
                       +-------------------------+-------------------------+
                       |                                                   |
                       v                                                   v
         +---------------------------+                       +---------------------------+
         |    Cross-Language Mode    |                       |    Same-Language Mode     |
         | (Global Thematic Matches) |                       | (Restricted to same lang) |
         +---------------------------+                       +---------------------------+
```

---

## 4. How Multilingual NLP Works in This Project

### 1. The Tokenization Challenge
Standard tokenizers in Scikit-learn use regex patterns like `r"\b\w\w+\b"`. Under ASCII defaults, characters from non-Latin scripts (such as Kannada `ಕಾಂತಾರ` or Korean `기생충`) are treated as non-word symbols and stripped away!

**Our Solution:**  
We configure the vectorizer with:
```python
token_pattern = r"(?u)\b\w+\b"
```
The `(?u)` flag commands Python's regex engine to run in **Unicode mode**, recognizing all characters in the Unicode character database (including Brahmic, Hangul, Devanagari, and CJK alphabets) as valid word characters.

### 2. The Semantic Bridge for Cross-Lingual Recommendations
*How can an algorithm recommend a Korean movie for a Tamil movie if they are in different scripts?*

In our feature soup:
- The **plot overview**, **genres**, and **keywords** describe the movie's themes (e.g. *"crime"*, *"class conflict"*, *"undercover agent"*, *"revenge"*).
- Because these thematic attributes are indexed alongside director styles and titles, the vectorizer identifies that:
  - *Parasite* (Korean) and *Super Deluxe* (Tamil) both feature themes of dark comedy, societal deception, and thriller twists.
  - *The Dark Knight* (English) and *Vikram* (Tamil) both share high-intensity themes of vigilante justice, black-ops agents, and drug cartels.

---

## 5. Live Demonstration Scenarios

### Scenario A: Regional Kannada Cinema
- **Input**: `Kantara (ಕಾಂತಾರ) [Kannada, 2022]`
- **Mode 1 - Cross-Language**:
  1. *Ulidavaru Kandanthe (ಉಳಿದವರು ಕಂಡಂತೆ)* [Kannada] – ~15.1%
  2. *Kirik Party (ಕಿರಿಕ್ ಪಾರ್ಟಿ)* [Kannada] – ~14.1%
  3. *Garuda Gamana Vrishabha Vahana (ಗರುಡ ಗಮನ ವೃಷಭ ವಾಹನ)* [Kannada] – ~11.5%
  4. *RangiTaranga (ರಂಗಿತರಂಗ)* [Kannada] – ~9.6%
  5. *Crouching Tiger, Hidden Dragon (卧虎藏龙)* [Chinese] – ~7.0%
- **Mode 2 - Same-Language Only Toggle**:
  - Restricts recommendations strictly to Kannada films (*Ulidavaru Kandanthe*, *Kirik Party*, *Garuda Gamana Vrishabha Vahana*, *RangiTaranga*, *777 Charlie*).

### Scenario B: Korean Masterpiece
- **Input**: `Parasite (기생충) [Korean, 2019]`
- **Recommendations**:
  1. *Memories of Murder (살인의 추억)* [Korean] – ~17.9% (Same director Bong Joon-ho, suspense crime thriller)
  2. *Super Deluxe (சூப்பர் டீലக்ஸ்)* [Tamil] – ~7.9% (Dark comedy crime drama)
  3. *Andhadhun (अंधाधुन)* [Hindi] – ~7.7% (Dark comedy murder thriller)
  4. *Train to Busan (부산행)* [Korean] – ~5.7% (Thriller, class tension)

### Scenario C: Global Superhero / Action
- **Input**: `The Dark Knight [English, 2008]`
- **Recommendations**:
  - *The Dark Knight Rises* [English] (38.5%)
  - *Batman Begins* [English] (31.4%)
  - *The Batman* [English] (21.6%)
  - *Vikram (விக்ரம்)* [Tamil] (10.1% – vigilante justice, secret agents, crime syndicate)
  - *Kaithi (கைதி)* [Tamil] (8.8% – relentless crime thriller siege)

---

## 6. Frequently Asked Examiner Questions & Answers

### Q1: Why did your previous system only recommend English movies?
> **Answer:** Two reasons:  
> 1. The original dataset contained only English Hollywood movies and lacked an `original_language` attribute.  
> 2. The earlier preprocessing regex (`[A-Za-z0-9]`) stripped all non-Latin Unicode characters.  
> We resolved this by creating a diverse 166-movie multilingual dataset across 20 languages and upgrading the tokenizer to `(?u)\b\w+\b`.

### Q2: How does CineMatch handle searching in Kannada or Korean scripts?
> **Answer:** In `recommender.py`, we build bidirectional lookup maps for English titles, native script titles, and combined display titles. When a user types `"ಕಾಂತಾರ"` or `"기생충"`, the search engine matches the native script string against the indexed Unicode keys.

### Q3: What is the difference between Cross-Language and Same-Language recommendations?
> **Answer:**  
> - **Cross-Language**: Measures content similarity across all movies in the dataset. A viewer who enjoys psychological thrillers can discover similar films from Korean, Tamil, Hindi, or Hollywood cinema.  
> - **Same-Language**: Applies a post-filtering constraint (`movie_lang == query_lang`), restricting recommendations to films sharing the exact language of the query movie.

### Q4: Why is TF-IDF appropriate for this project rather than deep learning embeddings?
> **Answer:** TF-IDF is deterministic, computationally lightweight, runs locally without GPU acceleration, and delivers sub-millisecond response times. It provides complete explainability for a college mini-project. For future work, deep multilingual sentence transformers like `paraphrase-multilingual-MiniLM-L12-v2` can be explored.

### Q5: How do you verify that the dataset is truly multilingual?
> **Answer:** We created an automated check `check_multilingual_status()` in the recommender engine. It evaluates the number of unique languages in `original_language`. If the dataset only contains a single language or English, it triggers an informative warning banner informing the user that the dataset needs expansion.

### Q6: Can a user add their own regional movies to this project?
> **Answer:** Yes. The architecture is modular. By simply appending new rows with UTF-8 encoding to `data/movies.csv` containing the title, native script title, language code, and plot summary, the application automatically indexes the new titles and updates all dropdowns.
