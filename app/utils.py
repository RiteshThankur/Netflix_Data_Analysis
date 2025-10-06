import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# -------------------- KPI Function --------------------
def show_kpis(df):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Titles", int(df.shape[0]))
    col2.metric("Movies", int(df[df['type']=='Movie'].shape[0] if 'type' in df else 0))
    col3.metric("TV Shows", int(df[df['type']=='TV Show'].shape[0] if 'type' in df else 0))
    col4.metric("Unique Countries", int(df['country'].nunique() if 'country' in df else 0))

# -------------------- EDA Charts --------------------
def plot_eda_charts(df):
    plot_release_year_trend(df)
    plot_top_genres(df)
    plot_rating_distribution(df)
    plot_type_year_heatmap(df)

# -------------------- Individual Charts --------------------
def plot_release_year_trend(df):
    year_count = df['release_year'].dropna().astype(int).value_counts().sort_index()
    fig = px.bar(
        x=year_count.index,
        y=year_count.values,
        labels={'x':'Release Year', 'y':'Number of Shows'},
        title='Number of Shows/Movies Released per Year',
        color=year_count.values,
        color_continuous_scale='Blues'
    )
    st.plotly_chart(fig, use_container_width=True)

def plot_top_genres(df, top_n=10):
    genres = df['listed_in'].dropna().str.split(',').explode().str.strip()
    top_genres = genres.value_counts().head(top_n)
    fig = px.pie(
        values=top_genres.values,
        names=top_genres.index,
        title=f'Top {top_n} Genres',
        color_discrete_sequence=px.colors.sequential.RdBu
    )
    st.plotly_chart(fig, use_container_width=True)

def plot_rating_distribution(df):
    if 'rating' in df.columns:
        fig = px.histogram(
            df,
            x='rating',
            title='Distribution of Ratings',
            color='type' if 'type' in df.columns else None,
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)

def plot_type_year_heatmap(df):
    if 'release_year' in df.columns and 'type' in df.columns:
        heat_data = df.groupby(['release_year','type']).size().unstack(fill_value=0)
        fig = go.Figure(data=go.Heatmap(
            z=heat_data.values,
            x=heat_data.columns,
            y=heat_data.index,
            colorscale='Viridis'
        ))
        fig.update_layout(title='Show/Movies Count by Type per Year', xaxis_title='Type', yaxis_title='Year')
        st.plotly_chart(fig, use_container_width=True)

# -------------------- WordCloud --------------------
def plot_wordcloud(df, column='description'):
    if column in df.columns:
        text = ' '.join(df[column].dropna().tolist())
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
