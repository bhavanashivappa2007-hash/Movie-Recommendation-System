"""
CineMatch – Multilingual Movie Recommendation System
====================================================
A modern, content-based movie recommendation web application supporting movies
from multiple languages worldwide (Kannada, Telugu, Tamil, Hindi, Malayalam,
Korean, Japanese, Chinese, Spanish, French, German, Italian, English, etc.).

Author: AIML Engineering Student
Project: College Mini Project
"""

import os
import time
from typing import Dict, Any, List, Optional
import streamlit as st
from recommender import MovieRecommender

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch – Multilingual Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 2. Custom CSS & Styling (Dark Cinematic Theme)
# -----------------------------------------------------------------------------
def load_custom_css():
    """Inject custom CSS for dark cinematic look and feel."""
    css_path = os.path.join("assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <style>
            .stApp { background-color: #0e1117; color: #f8fafc; }
            </style>
            """,
            unsafe_allow_html=True,
        )

load_custom_css()

# -----------------------------------------------------------------------------
# 3. Model & Data Initialization (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_recommender() -> MovieRecommender:
    """Initialize and fit the multilingual MovieRecommender engine."""
    engine = MovieRecommender(data_path="data/movies.csv")
    engine.fit()
    return engine


engine: Optional[MovieRecommender] = None
load_error: Optional[str] = None

try:
    with st.spinner("Initializing CineMatch Multilingual Machine Learning Engine..."):
        engine = load_recommender()
except FileNotFoundError:
    load_error = "Dataset file 'data/movies.csv' was not found. Please ensure the CSV file is located in the 'data/' folder."
except Exception as e:
    load_error = f"Error initializing recommender system: {str(e)}"

# -----------------------------------------------------------------------------
# 4. Session State Management
# -----------------------------------------------------------------------------
if "selected_movie" not in st.session_state:
    st.session_state["selected_movie"] = None
if "show_recommendations" not in st.session_state:
    st.session_state["show_recommendations"] = False
if "lang_filter" not in st.session_state:
    st.session_state["lang_filter"] = "All Languages"

# -----------------------------------------------------------------------------
# 5. Helper Functions
# -----------------------------------------------------------------------------
def get_safe_poster(poster_url: Any) -> str:
    """Return valid poster URL or fallback to local SVG placeholder."""
    if poster_url and isinstance(poster_url, str) and poster_url.startswith("http"):
        return poster_url
    return os.path.join("assets", "poster_placeholder.svg")


# -----------------------------------------------------------------------------
# 6. Sidebar Navigation & Multilingual Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎬 CineMatch Hub")
    st.caption("Multilingual AI/ML Recommendation Project")

    st.markdown("---")

    # Interactive Preference Controls
    st.markdown("#### ⚙️ Recommendation Preferences")
    
    top_n = st.slider(
        "Number of Recommendations",
        min_value=3,
        max_value=10,
        value=5,
        help="Choose how many similar movies you want to retrieve."
    )

    same_language_only = st.checkbox(
        "🔒 Same Language Only",
        value=False,
        help="Restricts recommendations exclusively to the selected movie's language (e.g. only Kannada movies for a Kannada selection)."
    )

    # Optional genre filter
    genre_options = ["All Genres"]
    if engine and engine.is_fitted:
        genre_options.extend(engine.get_all_genres())

    selected_genre_filter = st.selectbox(
        "Filter by Genre (Optional)",
        options=genre_options,
        index=0,
        help="Optionally restrict recommendations to a specific genre."
    )

    show_match_score = st.checkbox("Show Similarity Score Percentage", value=True)

    st.markdown("---")

    # Multilingual Dataset Statistics
    if engine and engine.is_fitted:
        stats = engine.get_stats()
        st.markdown("#### 📊 Dataset Statistics")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.metric("Total Movies", stats.get("total_movies", 0))
            st.metric("Languages", stats.get("unique_languages", 0))
        with col_s2:
            st.metric("Unique Genres", stats.get("unique_genres", 0))
            st.metric("Vocabulary", stats.get("vocab_size", 0))

        # Language distribution list
        with st.expander("🌐 Languages Represented"):
            avail_langs = engine.get_available_languages()
            for l_info in avail_langs:
                st.write(f"• **{l_info['display']}**: `{l_info['count']} movies`")

    st.markdown("---")

    # How it Works Section
    st.markdown("#### 🧠 Multilingual NLP Approach")
    st.info(
        """
        **Unicode-Aware Content Filtering:**
        1. **Script Preservation**: Text is processed using Unicode regex `(?u)\\b\\w+\\b`, protecting non-Latin alphabets (Kannada, Telugu, Tamil, Devanagari, Hangul, CJK).
        2. **Multi-attribute Soup**: Combines native script titles, transliterations, genres, directors, and plot overviews.
        3. **TF-IDF & Cosine Similarity**: Computes angular similarity between vector embeddings.
        """
    )
    st.latex(r"\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}")

    st.markdown("---")

    # Viva Voce Quick Revision Guide
    with st.expander("🎓 Viva / Presentation Guide"):
        st.markdown(
            """
            **Key Viva Points:**
            - **Recommendation vs Classification**: CineMatch calculates vector proximity; it does not predict success or box-office profit.
            - **Why Multilingual TF-IDF?**: Preserves native titles while allowing thematic cross-lingual matching (e.g. matching an Indian folklore action movie with international action/fantasy epics).
            - **Cold-Start Resilience**: Content-based filtering requires zero user interaction history, allowing newly added foreign films to be recommended immediately.
            """
        )

# -----------------------------------------------------------------------------
# 7. Main Application Header & Description
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-container">
        <span class="hero-badge">Worldwide Cinema AI Recommender</span>
        <h1 class="hero-title">CineMatch – Movie Recommendation System</h1>
        <p class="hero-subtitle">
            Discover extraordinary cinema across <b>Indian languages</b> (Kannada, Telugu, Tamil, Hindi, Malayalam, Bengali, Marathi) 
            and <b>international cinema</b> (Korean, Japanese, Spanish, French, German, Italian, English). 
            Select any movie to analyze its thematic essence and receive five tailored recommendations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# If dataset failed to load, display clear warning and exit gracefully
if load_error:
    st.error(f"⚠️ **Application Initialization Error:** {load_error}")
    st.info("Please place a valid `movies.csv` file inside the `data/` folder and refresh the page.")
    st.stop()

# Multilingual Dataset Check & Warning
multi_status = engine.check_multilingual_status()
if not multi_status["is_multilingual"] and multi_status.get("warning_message"):
    st.warning(multi_status["warning_message"])

# -----------------------------------------------------------------------------
# 8. Interactive Language & Movie Selection Controls
# -----------------------------------------------------------------------------
st.markdown("### 🔍 Select Language and Movie")

# Build language dropdown options
avail_languages = engine.get_available_languages()
lang_dropdown_options = ["All Languages (Explore Worldwide)"]
lang_code_map = {"All Languages (Explore Worldwide)": "All"}

for l_item in avail_languages:
    label = f"{l_item['display']} ({l_item['count']} movies)"
    lang_dropdown_options.append(label)
    lang_code_map[label] = l_item["code"]

col_lang, col_movie = st.columns([1.5, 3.5], gap="medium")

with col_lang:
    selected_lang_label = st.selectbox(
        "🌐 Filter by Movie Language:",
        options=lang_dropdown_options,
        index=0,
        help="Filter the movie list below by language or choose 'All Languages' to search globally."
    )
    active_lang_code = lang_code_map.get(selected_lang_label, "All")

with col_movie:
    # Filter movie list dynamically based on language selection
    movie_list = engine.get_all_movie_titles(language_filter=active_lang_code)
    
    if not movie_list:
        st.warning("No movies available for the selected language filter.")
        movie_list = engine.get_all_movie_titles()

    # Smart default selection
    default_idx = 0
    # Try to pick a movie matching the language or Inception / Kantara
    if active_lang_code == "kn":
        k_indices = [i for i, m in enumerate(movie_list) if "kantara" in m.lower()]
        default_idx = k_indices[0] if k_indices else 0
    elif active_lang_code == "ko":
        p_indices = [i for i, m in enumerate(movie_list) if "parasite" in m.lower()]
        default_idx = p_indices[0] if p_indices else 0
    elif active_lang_code == "te":
        r_indices = [i for i, m in enumerate(movie_list) if "rrr" in m.lower()]
        default_idx = r_indices[0] if r_indices else 0

    chosen_movie = st.selectbox(
        "🎬 Choose a Movie (Type in English or Native Script to Search):",
        options=movie_list,
        index=default_idx,
        help="Type to search movie title in English or original script (e.g. Kantara, ಕಾಂತಾರ, Parasite, 기생충, Dangal, दंगल)."
    )

# Action Buttons
col_btn1, col_btn2, col_space = st.columns([1.5, 1.5, 4], gap="small")
with col_btn1:
    recommend_clicked = st.button("🍿 Recommend Movies", type="primary", use_container_width=True)
with col_btn2:
    clear_clicked = st.button("🔄 Clear Selection", use_container_width=True)

if clear_clicked:
    st.session_state["show_recommendations"] = False
    st.session_state["selected_movie"] = None
    st.rerun()

if recommend_clicked:
    st.session_state["show_recommendations"] = True
    st.session_state["selected_movie"] = chosen_movie

# -----------------------------------------------------------------------------
# 9. Movie Spotlight & Recommendations Presentation
# -----------------------------------------------------------------------------
current_movie = st.session_state.get("selected_movie") or chosen_movie

if st.session_state.get("show_recommendations") and current_movie:
    selected_details = engine.get_movie_details(current_movie)

    if selected_details:
        st.markdown("---")
        st.markdown("### 🎯 Currently Selected Movie")
        
        spot_col1, spot_col2 = st.columns([1, 4], gap="medium")
        with spot_col1:
            st.image(
                get_safe_poster(selected_details.get("poster_url")),
                caption=selected_details.get("display_title"),
                use_container_width=True,
            )
        with spot_col2:
            orig_t = selected_details.get("original_title", "")
            title_t = selected_details.get("title", "")
            title_header = f"## **{title_t}**"
            if orig_t and orig_t.lower() != title_t.lower():
                title_header += f" *({orig_t})*"
            st.markdown(title_header)

            lang_display = selected_details.get("language_name", "Unknown")
            country_display = selected_details.get("country", "")
            year_val = selected_details.get("release_year", "")
            rating_val = selected_details.get("vote_average", 0.0)
            genres_val = selected_details.get("genres", "N/A")
            director_val = selected_details.get("director", "N/A")
            cast_val = selected_details.get("cast", "N/A")

            meta_pills = f"🌐 **Language:** `{lang_display}`"
            if country_display:
                meta_pills += f" &nbsp;|&nbsp; 📍 **Country:** `{country_display}`"
            if year_val:
                meta_pills += f" &nbsp;|&nbsp; 📅 **Year:** `{year_val}`"
            if rating_val:
                meta_pills += f" &nbsp;|&nbsp; ⭐ **Rating:** `{rating_val} / 10`"

            st.markdown(meta_pills)
            st.markdown(f"🎭 **Genres:** `{genres_val}` &nbsp;|&nbsp; 🎬 **Director:** `{director_val}`")
            if cast_val:
                st.markdown(f"👥 **Cast:** *{cast_val}*")
            st.markdown(f"**Overview:** {selected_details.get('overview', 'No overview available.')}")

    # Generate Recommendations
    st.markdown("---")
    mode_text = " (Same Language Only)" if same_language_only else " (Worldwide Cross-Language Matches)"
    st.markdown(f"### 🍿 Top {top_n} Movies Recommended for You{mode_text}")

    with st.spinner("Analyzing multilingual vectors and computing Cosine Similarities..."):
        time.sleep(0.3)
        try:
            filter_val = None if selected_genre_filter == "All Genres" else selected_genre_filter
            recommendations = engine.get_recommendations(
                movie_name=current_movie,
                top_n=top_n,
                genre_filter=filter_val,
                same_language_only=same_language_only,
            )
        except Exception as e:
            st.error(f"Could not generate recommendations: {str(e)}")
            recommendations = []

    if not recommendations:
        st.warning(
            f"No matching recommendations found for '{current_movie}' with the active filters. "
            "Try disabling 'Same Language Only' or selecting 'All Genres'."
        )
    else:
        # Display recommendations in responsive columns
        cols = st.columns(len(recommendations), gap="medium")

        for idx, (col, rec) in enumerate(zip(cols, recommendations)):
            with col:
                with st.container():
                    # 1. Poster
                    st.image(get_safe_poster(rec.get("poster_url")), use_container_width=True)

                    # 2. Movie Title & Original Script Title
                    rec_title = rec.get("title", "Unknown Title")
                    rec_orig = rec.get("original_title", "")
                    rec_year = rec.get("release_year", "")
                    
                    header_line = f"##### **{rec_title}**"
                    if rec_year:
                        header_line += f" ({rec_year})"
                    st.markdown(header_line)

                    if rec_orig and rec_orig.lower() != rec_title.lower():
                        st.caption(f"*{rec_orig}*")

                    # 3. Badges: Language, Similarity Score, Rating
                    rec_lang_short = rec.get("language_short", rec.get("original_language", "")).upper()
                    rec_pct = rec.get("similarity_pct", 0.0)
                    rec_rating = rec.get("vote_average", 0.0)

                    badges_line = f"`🌐 {rec_lang_short}` "
                    if show_match_score:
                        # Clearly labeled as Similarity Score (not probability)
                        badges_line += f"`🎯 Sim: {rec_pct}%` "
                    if rec_rating:
                        badges_line += f"`⭐ {rec_rating}`"
                    st.markdown(badges_line)

                    # 4. Genres
                    rec_genres = rec.get("genres", "")
                    if rec_genres:
                        st.caption(f"🎭 {rec_genres}")

                    # 5. Director
                    rec_dir = rec.get("director", "")
                    if rec_dir:
                        st.caption(f"🎬 *Dir: {rec_dir}*")

                    # 6. Expandable Plot Synopsis
                    rec_overview = rec.get("overview", "")
                    if rec_overview:
                        with st.expander("📖 Synopsis", expanded=False):
                            st.write(rec_overview)
                            if rec.get("cast"):
                                st.caption(f"**Cast:** {rec.get('cast')}")
                    else:
                        st.caption("No overview available.")

else:
    # Initial Friendly Showcase across different languages
    st.info("👆 Select a language and movie from the catalog above and click **'Recommend Movies'** to explore cinematic similarities!")
    
    st.markdown("#### 🌟 Featured Multilingual Masterpieces:")
    preview_cols = st.columns(5, gap="medium")
    preview_titles = [
        "Kantara",
        "RRR",
        "Parasite",
        "Spirited Away",
        "The Dark Knight",
    ]
    
    for p_col, p_title in zip(preview_cols, preview_titles):
        p_details = engine.get_movie_details(p_title)
        if p_details:
            with p_col:
                st.image(get_safe_poster(p_details.get("poster_url")), use_container_width=True)
                disp_title = p_details.get("title")
                disp_orig = p_details.get("original_title", "")
                st.markdown(f"**{disp_title}** ({p_details.get('release_year')})")
                if disp_orig and disp_orig != disp_title:
                    st.caption(f"*{disp_orig}*")
                st.markdown(f"`{p_details.get('language_name')}`")

# -----------------------------------------------------------------------------
# 10. Educational Footer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-container">
        <p>
            🎓 <b>CineMatch</b> — Multilingual College Mini Project | Developed for 
            <span class="footer-highlight">AI & Machine Learning Engineering</span> Coursework.
        </p>
        <p style="font-size: 0.8rem; margin-top: 0.3rem;">
            Powered by <b>Python</b>, <b>Scikit-learn</b>, <b>Unicode TF-IDF Vectorization</b>, and <b>Cosine Similarity</b>.
            Supports Indian cinema and international cinema without requiring paid API keys.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
