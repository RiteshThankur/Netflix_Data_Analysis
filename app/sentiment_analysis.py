import pandas as pd
from textblob import TextBlob
import streamlit as st
import plotly.express as px

def analyze_sentiment(df):
    # Compute polarity for each description
    df = df.copy()
    def get_polarity(t):
        try:
            return TextBlob(t).sentiment.polarity
        except:
            return 0.0
    df['polarity'] = df['description'].fillna('').apply(get_polarity)
    def sentiment_label(p):
        if p > 0.1:
            return "Positive"
        elif p < -0.1:
            return "Negative"
        else:
            return "Neutral"
    df['sentiment'] = df['polarity'].apply(sentiment_label)
    return df

def plot_sentiment(df):
    st.subheader("Sentiment distribution")
    dist = df['sentiment'].value_counts().reset_index()
    dist.columns = ['sentiment', 'count']
    fig = px.pie(dist, names='sentiment', values='count', title='Sentiment of Descriptions')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Polarity histogram")
    fig2 = px.histogram(df, x='polarity', nbins=50, title='Polarity Distribution')
    st.plotly_chart(fig2, use_container_width=True)
