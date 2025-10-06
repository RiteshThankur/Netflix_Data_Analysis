import streamlit as st
import pandas as pd
from recommender import build_recommender, get_recommendations, load_data
from sentiment_analysis import analyze_sentiment, plot_sentiment
from utils import show_kpis, plot_eda_charts

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Netflix AI Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Load Dataset ----------------
df = load_data(r"C:\Users\rk871\Desktop\Netflix_AI_Analytics_Full_Project\data\netflix_data.csv")

# ---------------- Clean release_year ----------------
df['release_year'] = pd.to_numeric(df['release_year'], errors='coerce')
df = df[df['release_year'].notna()]
df['release_year'] = df['release_year'].astype(int)

# ---------------- Sidebar ----------------
st.sidebar.title("🎬 Netflix AI Analytics")
st.sidebar.markdown("Analyze Netflix movies & TV shows with AI insights.")

# ---------------- Sidebar Filters ----------------
st.sidebar.subheader("🔍 Filters")
years = st.sidebar.slider(
    "Select Year Range",
    int(df['release_year'].min()),
    int(df['release_year'].max()),
    (2010, 2023)
)
types = st.sidebar.multiselect(
    "Select Type",
    df['type'].unique(),
    default=df['type'].unique()
)
genres = st.sidebar.multiselect(
    "Select Genres",
    sorted(set(g.strip() for g in df['listed_in'].dropna().str.split(',').sum())),
    default=None
)

# Apply Filters
filtered_df = df[(df['release_year'] >= years[0]) & (df['release_year'] <= years[1])]
if types: filtered_df = filtered_df[filtered_df['type'].isin(types)]
if genres:
    filtered_df = filtered_df[filtered_df['listed_in'].apply(lambda x: any(g in x for g in genres if x))]

# ---------------- Pages ----------------
page = st.sidebar.radio("Go to", ["Overview", "Recommender", "Sentiment", "Data"])

# ---------------- Overview ----------------
if page == "Overview":
    st.markdown("<h1 style='text-align: center; color: #e50914;'>Netflix AI Analytics</h1>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.subheader("📊 Key Metrics")
    show_kpis(filtered_df)

    st.subheader("📈 Data Visualizations")
    plot_eda_charts(filtered_df)

    st.subheader("🏆 Top Rated Shows/Movies")
    top_n = st.slider("Select Top N", 5, 20, 10)
    top_rated = filtered_df.sort_values('rating', ascending=False).head(top_n)
    st.dataframe(top_rated[['title','release_year','type','listed_in','rating']])

# ---------------- Recommender ----------------
elif page == "Recommender":
    st.markdown("<h2 style='color: #e50914;'>Content-Based Recommender</h2>", unsafe_allow_html=True)
    st.markdown("Select a title and get similar Netflix shows/movies (Top N).")

    # Dropdown instead of text input
    title = st.selectbox(
        "Select a Netflix title:",
        sorted(filtered_df['title'].dropna().unique())
    )

    top_n_rec = st.slider("Number of Recommendations", 1, 10, 5)
    
    if st.button("Get Recommendations"):
        if title.strip() == "":
            st.warning("⚠️ Please select a title.")
        else:
            cosine_sim, df_indexed = build_recommender(filtered_df)
            recs = get_recommendations(title.strip(), df_indexed, cosine_sim, top_n=top_n_rec)
            if recs.empty:
                st.info("ℹ️ No recommendations found — try another title or check spelling.")
            else:
                for i, row in recs.iterrows():
                    with st.expander(f"{row['title']} ({row.get('release_year', '')})"):
                        st.markdown(f"**Type:** {row.get('type','')}  |  **Genres:** {row.get('listed_in','')}")
                        st.markdown(f"**Description:** {row.get('description','')}")
                        st.markdown("---")

# ---------------- Sentiment Analysis ----------------
elif page == "Sentiment":
    st.markdown("<h2 style='color: #e50914;'>Sentiment Analysis of Descriptions</h2>", unsafe_allow_html=True)
    st.markdown("Analyze the tone of Netflix movie/TV show descriptions.")
    
    df_sent = analyze_sentiment(filtered_df)
    plot_sentiment(df_sent)

# ---------------- Data Preview ----------------
elif page == "Data":
    st.markdown("<h2 style='color: #e50914;'>Dataset Preview</h2>", unsafe_allow_html=True)
    st.write("Preview filtered/cleaned dataset (first 200 rows).")
    
    st.dataframe(filtered_df.head(200), use_container_width=True)
    st.download_button(
        "📥 Download Filtered CSV",
        data=filtered_df.to_csv(index=False).encode('utf-8'),
        file_name="netflix_filtered.csv"
    )

