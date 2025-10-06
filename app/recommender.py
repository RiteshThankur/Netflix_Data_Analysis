import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(path="data/netflix_titles.csv"):
    df = pd.read_csv(path)
    # Basic cleaning and feature engineering
    df['description'] = df['description'].fillna('')
    df['listed_in'] = df['listed_in'].fillna('')
    df['combined'] = (df['listed_in'] + ' ' + df['description']).str.replace('|', ' ')
    # keep a copy with index as column
    df = df.reset_index().rename(columns={'index':'orig_index'})
    return df

def build_recommender(df):
    """
    Returns cosine similarity matrix and dataframe with index mapping.
    """
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['combined'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim, df

def get_recommendations(title, df, cosine_sim, top_n=5):
    """
    title: exact title string to match in df['title']
    df: dataframe returned by load_data
    cosine_sim: cosine similarity matrix from build_recommender
    """
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    if title not in indices:
        return pd.DataFrame()  # empty
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1: top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df.iloc[movie_indices][['title', 'type', 'release_year', 'listed_in', 'description']]
