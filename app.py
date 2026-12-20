
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics.pairwise import linear_kernel


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BookNest | Discover Your Next Read",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #FAF8F3;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif;
    color: #30251F;
}

.hero {
    background: linear-gradient(120deg, #35251F, #76533D);
    padding: 45px 38px;
    border-radius: 18px;
    color: white;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #F0E4D6;
    font-size: 17px;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 27px;
    color: #30251F;
    margin-top: 22px;
    margin-bottom: 15px;
}

.book-card {
    background: #FFFFFF;
    padding: 13px;
    border-radius: 14px;
    border: 1px solid #EAE2D9;
    margin-bottom: 8px;
    min-height: 120px;
}

.book-title {
    font-weight: 700;
    color: #30251F;
    font-size: 15px;
    margin-top: 8px;
}

.book-author {
    color: #81746B;
    font-size: 13px;
}

.book-meta {
    color: #9A765A;
    font-size: 12px;
}

div.stButton > button {
    background-color: #76533D;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 8px 15px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #4A3328;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #F0E9DF;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #EAE2D9;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD SAVED MODEL
# =========================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hybrid_recommendation_model.pkl"
)


@st.cache_resource
def load_model():

    components = joblib.load(MODEL_PATH)

    return components


try:
    model = load_model()

except Exception as e:
    st.error("Unable to load the recommendation model.")
    st.error(str(e))
    st.stop()


user_to_index = model["user_to_index"]
book_to_index = model["book_to_index"]

user_factors = model["user_factors"]
book_factors = model["book_factors"]

train_data = model["train_data"]
book_popularity = model["book_popularity"]

content_data = model["content_data"]
content_isbn_to_index = model["content_isbn_to_index"]

tfidf = model["tfidf"]
tfidf_matrix = model["tfidf_matrix"]

books = model["books"]


# =========================================================
# 4. PREPARE BOOK CATALOGUE
# =========================================================

catalogue = books.copy()

catalogue["ISBN"] = catalogue["ISBN"].astype(str)

catalogue = catalogue.drop_duplicates(
    subset="ISBN"
).copy()

popularity_info = book_popularity[
    ["ISBN", "Rating_Count", "Average_Rating"]
].copy()

popularity_info["ISBN"] = popularity_info["ISBN"].astype(str)

catalogue = catalogue.merge(
    popularity_info,
    on="ISBN",
    how="left"
)

catalogue["Rating_Count"] = catalogue["Rating_Count"].fillna(0)

catalogue["Average_Rating"] = catalogue["Average_Rating"].fillna(0)


# =========================================================
# 5. SESSION STATE
# =========================================================

if "wishlist" not in st.session_state:
    st.session_state.wishlist = []

if "selected_book" not in st.session_state:
    st.session_state.selected_book = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "recommendation_user" not in st.session_state:
    st.session_state.recommendation_user = None


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def get_book(isbn):

    result = catalogue[catalogue["ISBN"] == str(isbn)]

    if result.empty:
        return None

    return result.iloc[0]


def get_cover_url(book):

    if book is None:
        return None

    for column in ["Image-URL-M", "Image-URL-L", "Image-URL-S"]:

        if column in book.index:

            url = book[column]

            if pd.notna(url):

                url = str(url).strip()

                if url.startswith("http"):
                    return url

    return None


def get_rating(book):

    if book is None:
        return "Not available"

    rating = book.get("Average_Rating", 0)

    if pd.notna(rating) and rating > 0:
        return f"{rating:.1f}/10"

    return "Not rated"


def open_book(isbn):

    st.session_state.selected_book = str(isbn)
    st.session_state.nav = "Book Details"


# =========================================================
# 7. HYBRID RECOMMENDATION ENGINE
# =========================================================

def recommend_books_hybrid(user_id, n=10):

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[user_id]

    history = train_data[
        train_data["User-ID"] == user_id
    ].copy()

    if history.empty:
        return pd.DataFrame()

    rated_isbns = set(history["ISBN"].astype(str))

    weights = {
        "SVD": 0.50,
        "Content": 0.30,
        "Popularity": 0.20
    }

    final_scores = {}

    # -----------------------------------------
    # A. SVD RECOMMENDATIONS
    # -----------------------------------------

    svd_scores = np.dot(
        user_factors[user_index],
        book_factors
    )

    user_rated_indices = [
        book_to_index[isbn]
        for isbn in rated_isbns
        if isbn in book_to_index
    ]

    svd_scores[user_rated_indices] = -np.inf

    top_svd_indices = np.argsort(
        svd_scores
    )[::-1][:50]

    svd_isbns = []

    for idx in top_svd_indices:

        isbn = next(
            (key for key, value in book_to_index.items()
             if value == idx),
            None
        )

        if isbn is not None:
            svd_isbns.append(str(isbn))

    # -----------------------------------------
    # B. CONTENT-BASED RECOMMENDATIONS
    # -----------------------------------------

    content_scores = {}

    top_history = history.sort_values(
        "Book-Rating",
        ascending=False
    ).head(5)

    for _, row in top_history.iterrows():

        isbn = str(row["ISBN"])

        content_index = content_isbn_to_index.get(isbn)

        if content_index is None:
            continue

        similarities = linear_kernel(
            tfidf_matrix[content_index],
            tfidf_matrix
        ).flatten()

        candidate_indices = np.argsort(
            similarities
        )[::-1][:200]

        for idx in candidate_indices:

            candidate = str(content_data.iloc[idx]["ISBN"])

            if candidate in rated_isbns:
                continue

            if candidate not in book_to_index:
                continue

            similarity = similarities[idx]

            content_scores[candidate] = (
                content_scores.get(candidate, 0)
                + similarity * float(row["Book-Rating"])
            )

    content_ranked = sorted(
        content_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:50]

    content_isbns = [
        isbn for isbn, score in content_ranked
    ]

    # -----------------------------------------
    # C. POPULARITY RECOMMENDATIONS
    # -----------------------------------------

    popular = book_popularity[
        book_popularity["Rating_Count"] >= 5
    ].sort_values(
        ["Average_Rating", "Rating_Count"],
        ascending=False
    )

    popular_isbns = [
        str(isbn)
        for isbn in popular["ISBN"].tolist()
        if str(isbn) not in rated_isbns
        and str(isbn) in book_to_index
    ][:50]

    # -----------------------------------------
    # D. WEIGHTED RECIPROCAL RANK FUSION
    # -----------------------------------------

    recommendation_lists = {
        "SVD": svd_isbns,
        "Content": content_isbns,
        "Popularity": popular_isbns
    }

    for model_name, isbn_list in recommendation_lists.items():

        weight = weights[model_name]

        for rank, isbn in enumerate(isbn_list, start=1):

            if isbn in rated_isbns:
                continue

            final_scores[isbn] = (
                final_scores.get(isbn, 0)
                + weight / (60 + rank)
            )

    ranked_recommendations = sorted(
        final_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for isbn, score in ranked_recommendations:

        book = get_book(isbn)

        if book is None:
            continue

        results.append({
            "ISBN": isbn,
            "Book-Title": book.get("Book-Title", "Unknown"),
            "Book-Author": book.get("Book-Author", "Unknown"),
            "Year-Of-Publication": book.get(
                "Year-Of-Publication", "Unknown"
            ),
            "Average_Rating": book.get("Average_Rating", 0),
            "Hybrid_Score": score
        })

        if len(results) >= n:
            break

    return pd.DataFrame(results)


# =========================================================
# 8. BOOK CARD DISPLAY
# =========================================================

def display_books(data, columns=4):

    if data is None or len(data) == 0:
        st.info("No books found.")
        return

    items = list(data["ISBN"].astype(str))

    for start in range(0, len(items), columns):

        row_items = items[start:start + columns]

        cols = st.columns(columns)

        for col, isbn in zip(cols, row_items):

            book = get_book(isbn)

            if book is None:
                continue

            title = str(book.get("Book-Title", "Unknown"))
            author = str(book.get("Book-Author", "Unknown"))

            cover = get_cover_url(book)

            with col:

                with st.container(border=True):

                    if cover:
                        st.image(
                            cover,
                            use_container_width=True
                        )
                    else:
                        st.markdown(
                            "<div style='height:210px;display:flex;"
                            "align-items:center;justify-content:center;"
                            "background:#F0E9DF;border-radius:10px;"
                            "font-size:55px;'>📚</div>",
                            unsafe_allow_html=True
                        )

                    st.markdown(
                        f"<div class='book-title'>{title}</div>",
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"<div class='book-author'>{author}</div>",
                        unsafe_allow_html=True
                    )

                    rating = get_rating(book)

                    st.caption(f"⭐ Rating: {rating}")

                    if st.button(
                        "View Details",
                        key=f"details_{isbn}",
                        use_container_width=True
                    ):
                        open_book(isbn)
                        st.rerun()


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    """
    <h1 style='font-family:Playfair Display;color:#76533D;'>
    📚 BookNest
    </h1>
    <p style='color:#81746B;'>Discover stories you'll love.</p>
    """,
    unsafe_allow_html=True
)

if "nav" not in st.session_state:
    st.session_state.nav = "Home"

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Discover Books",
        "For You",
        "Wishlist",
        "Book Details"
    ],
    key="nav"
)

st.sidebar.divider()

st.sidebar.markdown("### About BookNest")

st.sidebar.write(
    "BookNest uses a Hybrid Machine Learning Recommendation "
    "System combining Collaborative Filtering, Content-Based "
    "Filtering and Popularity-Based recommendations."
)

st.sidebar.caption("Powered by Python, Machine Learning and Streamlit.")


# =========================================================
# 10. HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero">
            <h1>Find Your Next Favourite Book.</h1>
            <p>
                Explore new worlds, discover inspiring authors,
                and find books selected just for you.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    total_books = catalogue["ISBN"].nunique()

    st.markdown("### Welcome to BookNest")

    c1, c2, c3 = st.columns(3)

    c1.metric("Books in Catalogue", f"{total_books:,}")
    c2.metric("Recommendation Models", "3")
    c3.metric("Hybrid Model", "50 : 30 : 20")

    st.markdown(
        '<div class="section-title">Popular Books</div>',
        unsafe_allow_html=True
    )

    popular_home = book_popularity.sort_values(
        ["Average_Rating", "Rating_Count"],
        ascending=False
    ).head(12)

    display_books(popular_home, columns=4)

    st.divider()

    st.markdown("### How BookNest Works")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### 📖 Discover")
        st.write("Explore books from our catalogue.")

    with c2:
        st.markdown("#### 🤖 Personalize")
        st.write("Get recommendations based on your reading history.")

    with c3:
        st.markdown("#### ❤️ Save")
        st.write("Keep your favourite books in your wishlist.")


# =========================================================
# 11. DISCOVER BOOKS PAGE
# =========================================================

elif page == "Discover Books":

    st.title("Discover Books")

    st.write("Search our catalogue and find your next read.")

    search = st.text_input(
        "🔍 Search by book title or author",
        placeholder="Enter a book title or author name..."
    )

    col1, col2 = st.columns(2)

    with col1:
        sort_option = st.selectbox(
            "Sort books",
            [
                "Most Popular",
                "Highest Rated",
                "Book Title A-Z"
            ]
        )

    with col2:
        min_rating = st.slider(
            "Minimum average rating",
            0.0,
            10.0,
            0.0,
            0.5
        )

    filtered = catalogue.copy()

    if search.strip():

        filtered = filtered[
            filtered["Book-Title"].astype(str).str.contains(
                search,
                case=False,
                na=False
            )
            |
            filtered["Book-Author"].astype(str).str.contains(
                search,
                case=False,
                na=False
            )
        ]

    filtered = filtered[
        filtered["Average_Rating"] >= min_rating
    ]

    if sort_option == "Most Popular":

        filtered = filtered.sort_values(
            ["Rating_Count", "Average_Rating"],
            ascending=False
        )

    elif sort_option == "Highest Rated":

        filtered = filtered.sort_values(
            ["Average_Rating", "Rating_Count"],
            ascending=False
        )

    else:

        filtered = filtered.sort_values(
            "Book-Title",
            key=lambda s: s.astype(str).str.lower()
        )

    st.write(f"**{len(filtered):,} books found**")

    display_books(filtered.head(40), columns=4)


# =========================================================
# 12. PERSONALIZED RECOMMENDATIONS PAGE
# =========================================================

elif page == "For You":

    st.title("Your Personal Recommendations")

    st.write(
        "Enter your User ID to receive recommendations "
        "generated by our Hybrid Machine Learning Model."
    )

    user_id = st.number_input(
        "Enter your User ID",
        min_value=1,
        step=1,
        value=276747
    )

    if st.button("✨ Generate My Recommendations"):

        if user_id not in user_to_index:

            st.warning(
                "This User ID is not available in the trained model. "
                "Please enter an existing User ID from the dataset."
            )

        else:

            with st.spinner("Finding books you'll love..."):

                recommendations = recommend_books_hybrid(
                    int(user_id),
                    n=12
                )

                st.session_state.recommendations = recommendations
                st.session_state.recommendation_user = int(user_id)

    if st.session_state.recommendations is not None:

        st.divider()

        st.markdown(
            f"### Recommendations for User "
            f"{st.session_state.recommendation_user}"
        )

        st.caption(
            "Generated using SVD (50%), Content-Based (30%) "
            "and Popularity-Based (20%)."
        )

        display_books(
            st.session_state.recommendations,
            columns=4
        )


# =========================================================
# 13. WISHLIST PAGE
# =========================================================

elif page == "Wishlist":

    st.title("❤️ My Wishlist")

    st.write("Your saved books are collected here.")

    if not st.session_state.wishlist:

        st.info(
            "Your wishlist is empty. Visit Discover Books "
            "and open a book to add it."
        )

    else:

        wishlist_data = pd.DataFrame({
            "ISBN": st.session_state.wishlist
        })

        display_books(wishlist_data, columns=4)


# =========================================================
# 14. BOOK DETAILS PAGE
# =========================================================

elif page == "Book Details":

    st.title("Book Details")

    selected_isbn = st.session_state.selected_book

    if selected_isbn is None:

        st.info(
            "Select a book using the View Details button "
            "on any book card."
        )

    else:

        book = get_book(selected_isbn)

        if book is None:

            st.error("Book details are not available.")

        else:

            cover = get_cover_url(book)

            left, right = st.columns([1, 2])

            with left:

                if cover:
                    st.image(
                        cover,
                        use_container_width=True
                    )
                else:
                    st.markdown("## 📚")

            with right:

                st.markdown(
                    f"## {book.get('Book-Title', 'Unknown')}"
                )

                st.markdown(
                    f"**Author:** {book.get('Book-Author', 'Unknown')}"
                )

                st.markdown(
                    f"**ISBN:** {selected_isbn}"
                )

                st.markdown(
                    f"**Publisher:** {book.get('Publisher', 'Unknown')}"
                )

                st.markdown(
                    f"**Publication Year:** "
                    f"{book.get('Year-Of-Publication', 'Unknown')}"
                )

                st.markdown(
                    f"**Average Rating:** {get_rating(book)}"
                )

                st.markdown(
                    f"**Number of Ratings:** "
                    f"{int(book.get('Rating_Count', 0))}"
                )

                if selected_isbn in st.session_state.wishlist:

                    if st.button(
                        "❤️ Remove from Wishlist",
                        use_container_width=True
                    ):

                        st.session_state.wishlist.remove(
                            selected_isbn
                        )

                        st.rerun()

                else:

                    if st.button(
                        "🤍 Add to Wishlist",
                        use_container_width=True
                    ):

                        st.session_state.wishlist.append(
                            selected_isbn
                        )

                        st.success("Added to your wishlist!")

                        st.rerun()

                if st.button(
                    "← Back to Home",
                    use_container_width=True
                ):

                    st.session_state.nav = "Home"
                    st.rerun()


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style='text-align:center;color:#81746B;padding:15px;'>
        <h3 style='color:#76533D;'>📚 BookNest</h3>
        Discover. Read. Repeat.<br>
        <small>Hybrid Machine Learning Book Recommendation System</small>
    </div>
    """,
    unsafe_allow_html=True
)
