
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from typing import List, Tuple

st.set_page_config(page_title="Netflix Data Explorer + Chat", layout="wide")

# -----------------------------
# Helpers & Data Loading
# -----------------------------

@st.cache_data
def load_data(path: str = "netflix_titles.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Ensure expected columns, fillna for uniformity
    for col in ["cast", "listed_in", "director", "duration", "type", "title", "release_year", "rating", "description"]:
        if col not in df.columns:
            df[col] = np.nan
    df["cast"] = df["cast"].fillna("")
    df["listed_in"] = df["listed_in"].fillna("")
    df["director"] = df["director"].fillna("")
    df["duration"] = df["duration"].fillna("")
    df["description"] = df["description"].fillna("")
    return df

def explode_column(df: pd.DataFrame, col: str, new_col: str) -> pd.DataFrame:
    f = df.copy()
    f[new_col] = f[col].astype(str).str.split(",")
    f[new_col] = f[new_col].apply(lambda xs: [x.strip() for x in xs if x and x.strip()])
    f = f.explode(new_col)
    return f

def get_top_actors(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    actors = explode_column(df, "cast", "actor").dropna(subset=["actor"])
    top = (actors.groupby("actor").size().reset_index(name="count")
                 .sort_values("count", ascending=False).head(n))
    return top

def get_top_genres_over_time(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    genres = explode_column(df, "listed_in", "genre").dropna(subset=["genre"])
    by_year_genre = (genres.groupby(["release_year", "genre"])
                            .size().reset_index(name="count"))
    # top N by overall volume
    top_genres = (by_year_genre.groupby("genre")["count"].sum()
                                .sort_values(ascending=False).head(n).index)
    return by_year_genre[by_year_genre["genre"].isin(top_genres)].copy()

def get_top_tv_by_seasons(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    tv = df[df["type"] == "TV Show"].copy()
    tv["num_seasons"] = pd.to_numeric(tv["duration"].str.extract(r"(\d+)")[0], errors="coerce")
    top_tv = tv.dropna(subset=["num_seasons"]).sort_values("num_seasons", ascending=False).head(n)
    return top_tv[["title", "num_seasons", "director", "cast", "release_year", "listed_in", "description"]]

def search_titles_by_actor(df: pd.DataFrame, actor_query: str) -> pd.DataFrame:
    mask = df["cast"].str.contains(actor_query, case=False, na=False)
    return df[mask].sort_values(["type", "release_year", "title"], ascending=[True, False, True])

def search_titles_by_genre_year(df: pd.DataFrame, genre_query: str, year: int) -> pd.DataFrame:
    mask = (df["listed_in"].str.contains(genre_query, case=False, na=False)) & (df["release_year"] == year)
    return df[mask].sort_values(["type", "title"])

def search_director_filmography(df: pd.DataFrame, director_query: str) -> pd.DataFrame:
    mask = df["director"].str.contains(director_query, case=False, na=False)
    return df[mask].sort_values(["type", "release_year"], ascending=[True, False])

def parse_year(text: str) -> int | None:
    import re
    m = re.search(r"(19|20)\d{2}", text)
    return int(m.group(0)) if m else None

def guess_genre(df: pd.DataFrame, text: str) -> str | None:
    # try to find any listed_in token contained in text
    genres = explode_column(df, "listed_in", "genre")["genre"].dropna().unique().tolist()
    text_lower = text.lower()
    for g in sorted(genres, key=lambda x: -len(x)):
        if g.lower() in text_lower:
            return g
    return None

def guess_name(text: str) -> str:
    # crude heuristic: take the part after keyword
    lower = text.lower()
    for key in ["actor", "actress", "director", "by", "about"]:
        if key in lower:
            idx = lower.index(key) + len(key)
            return text[idx:].strip(" :,-")
    # fallback
    return text.strip()

# -----------------------------
# Data & Controls
# -----------------------------

df = load_data()

st.title("🎬 Netflix Data Explorer + 💬 Chatbot (Offline)")

with st.sidebar:
    st.header("Global Filters")
    # Type filter
    all_types = sorted(df["type"].dropna().unique().tolist())
    selected_types = st.multiselect("Type", all_types, default=all_types)
    # Years
    min_year, max_year = int(df["release_year"].min()), int(df["release_year"].max())
    year_range = st.slider("Release Year Range", min_year, max_year, (min_year, max_year), step=1)

mask_global = (df["type"].isin(selected_types)) & (df["release_year"].between(year_range[0], year_range[1]))
dfg = df[mask_global].copy()

tab_dash, tab_chat = st.tabs(["📊 Dashboard", "💬 Chatbot"])

# -----------------------------
# 📊 DASHBOARD
# -----------------------------
with tab_dash:

    # ---- 1) Top 10 Most Popular Actors ----
    st.subheader("Top 10 Most Popular Actors (by number of titles)")
    top_n_actors = st.slider("Top N Actors", 5, 20, 10, key="top_n_actors")
    top_actors = get_top_actors(dfg, n=top_n_actors)

    actor_bar = alt.Chart(top_actors).mark_bar().encode(
        x=alt.X("count:Q", title="Count"),
        y=alt.Y("actor:N", sort="-x", title="Actor"),
        tooltip=["actor", "count"]
    ).properties(height=30 * len(top_actors))

    st.altair_chart(actor_bar, use_container_width=True)

    picked_actor = st.selectbox("Select an actor to view their titles", ["(choose)"] + top_actors["actor"].tolist())
    if picked_actor and picked_actor != "(choose)":
        titles = search_titles_by_actor(dfg, picked_actor)
        st.markdown(f"**{len(titles)}** titles featuring **{picked_actor}**:")
        st.dataframe(titles[["title", "type", "release_year", "director", "listed_in", "rating"]].reset_index(drop=True), use_container_width=True)

    st.divider()

    # ---- 2) Top 10 Genres Over Time + Year Picker ----
    st.subheader("Top 10 Genres by Volume Across the Years")
    top_n_genres = st.slider("Top N Genres", 5, 20, 10, key="top_n_genres")
    genre_over_time = get_top_genres_over_time(dfg, n=top_n_genres)

    line = alt.Chart(genre_over_time).mark_line(point=True).encode(
        x=alt.X("release_year:O", title="Year"),
        y=alt.Y("count:Q", title="Volume"),
        color=alt.Color("genre:N", legend=alt.Legend(title="Genre")),
        tooltip=["release_year", "genre", "count"]
    ).properties(height=380)

    st.altair_chart(line, use_container_width=True)

    # Year + genre drill-down
    distinct_years = sorted(dfg["release_year"].dropna().unique().tolist())
    drill_year = st.selectbox("Choose a year to drill down", distinct_years, index=len(distinct_years)-1 if distinct_years else 0)
    # For the selected year, find the top N genres by volume and let user pick one
    year_slice = genre_over_time[genre_over_time["release_year"] == drill_year]
    year_top_genres = (year_slice.groupby("genre")["count"].sum().sort_values(ascending=False).head(top_n_genres).index.tolist())
    drill_genre = st.selectbox("Choose a genre in that year", year_top_genres if year_top_genres else ["(none)"])

    if year_top_genres and drill_genre:
        drill_titles = search_titles_by_genre_year(dfg, drill_genre, drill_year)
        st.markdown(f"**{len(drill_titles)}** titles in **{drill_genre}** for **{drill_year}**:")
        st.dataframe(drill_titles[["title", "type", "director", "rating", "listed_in"]].reset_index(drop=True), use_container_width=True)

    st.divider()

    # ---- 3) Top 10 Shows by Number of Seasons ----
    st.subheader("Top 10 TV Shows by Number of Seasons")
    top_tv = get_top_tv_by_seasons(dfg, n=10)

    tv_bar = alt.Chart(top_tv).mark_bar().encode(
        x=alt.X("num_seasons:Q", title="Seasons"),
        y=alt.Y("title:N", sort="-x", title="TV Show"),
        tooltip=["title", "num_seasons", "release_year"]
    ).properties(height=30 * len(top_tv))

    st.altair_chart(tv_bar, use_container_width=True)
    st.markdown("Details of the selected top shows:")
    st.dataframe(top_tv.reset_index(drop=True), use_container_width=True)

# -----------------------------
# 💬 CHATBOT (Offline rule-based)
# -----------------------------
with tab_chat:
    st.subheader("Ask about actors, genres by year, or director filmography")
    st.caption("This chatbot is offline and rule-based (no external API). Try: "
               "**'Actor Adam Sandler'**, **'Shows by genre Drama in 2018'**, "
               "**'Director Steven Spielberg'**")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    # Small instruction block to help parsing
    st.markdown(
        """
        **Supported intents:**
        - `Actor <name>` → list titles for that actor
        - `Director <name>` → list titles by that director
        - `Genre <name> Year <YYYY>` or `Shows by genre <name> in <YYYY>` → list titles for that genre & year
        """
    )

    user_input = st.chat_input("Type your question...")

    def respond(query: str) -> str | pd.DataFrame:
        q = query.strip()
        q_lower = q.lower()

        # 1) Actor intent
        if q_lower.startswith("actor") or " actor " in f" {q_lower} " or "actress" in q_lower:
            name = guess_name(q)
            if not name or len(name) < 2:
                return "Please provide the actor's name, e.g., 'Actor Viola Davis'."
            results = search_titles_by_actor(dfg, name)
            if results.empty:
                return f"No titles found for actor '{name}' in the current filters."
            return results[["title", "type", "release_year", "director", "listed_in"]].reset_index(drop=True)

        # 2) Director intent
        if q_lower.startswith("director") or " director " in f" {q_lower} ":
            name = guess_name(q)
            if not name or len(name) < 2:
                return "Please provide the director's name, e.g., 'Director Alfonso Cuarón'."
            results = search_director_filmography(dfg, name)
            if results.empty:
                return f"No filmography found for director '{name}' in the current filters."
            return results[["title", "type", "release_year", "listed_in"]].reset_index(drop=True)

        # 3) Genre + Year intent
        if "genre" in q_lower or "by genre" in q_lower:
            yr = parse_year(q_lower)
            genre = guess_genre(dfg, q_lower) or guess_name(q)  # attempt to pull a genre token
            if yr is None or not genre:
                return "Please provide both a genre and a 4-digit year, e.g., 'Shows by genre Drama in 2019'."
            results = search_titles_by_genre_year(dfg, genre, yr)
            if results.empty:
                return f"No titles found for genre '{genre}' in {yr} under the current filters."
            return results[["title", "type", "director", "rating"]].reset_index(drop=True)

        # Fallback help
        return ("I can help with:\n"
                "- Actor <name>\n"
                "- Director <name>\n"
                "- Shows by genre <name> in <YYYY>")

    # Render chat history
    for m in st.session_state["chat_messages"]:
        with st.chat_message(m["role"]):
            if isinstance(m["content"], pd.DataFrame):
                st.dataframe(m["content"], use_container_width=True)
            else:
                st.write(m["content"])

    if user_input:
        st.session_state["chat_messages"].append({"role": "user", "content": user_input})
        answer = respond(user_input)
        st.session_state["chat_messages"].append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            if isinstance(answer, pd.DataFrame):
                st.dataframe(answer, use_container_width=True)
            else:
                st.write(answer)

st.caption("Data source: Netflix Titles dataset. Note: some titles may have missing cast/director info; TV 'duration' represents seasons while movies use minutes.")
