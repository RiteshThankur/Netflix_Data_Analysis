# Netflix_AI_Analytics

A full-featured Netflix analytics platform:
- EDA + Dashboard (Streamlit + Plotly)
- Content-based Recommender (TF-IDF + Cosine Similarity)
- Sentiment analysis of descriptions (TextBlob)
- Ready for local run and deployment

## Project Structure
See the repository structure in the root of this package.

## How to run locally

1. Put `netflix_titles.csv` inside the `data/` folder.
   - Dataset: https://www.kaggle.com/datasets/shivamb/netflix-shows

2. Install dependencies:
```bash
pip install -r requirements.txt
python -m textblob.download_corpora
```

3. Run the Streamlit app:
```bash
streamlit run app/app.py
```

## Notes
- The recommender expects exact or very close title matches; you can enhance it with fuzzy matching.
- For posters/extra metadata, integrate The Movie Database (TMDB) API.    