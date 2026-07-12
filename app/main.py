from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pickle
import pandas as pd
import numpy as np
from difflib import get_close_matches

app = FastAPI()

from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pickle
import pandas as pd
import numpy as np
from difflib import get_close_matches
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

templates = Jinja2Templates(
    directory=os.path.join(BASE_DIR, "app", "templates")
)

# Load Content Based models
similarity = pickle.load(open(os.path.join(BASE_DIR, 'model', 'similarity.pkl'), 'rb'))
movies_df = pickle.load(open(os.path.join(BASE_DIR, 'model', 'movies.pkl'), 'rb'))

# Load Collaborative models
svd = pickle.load(open(os.path.join(BASE_DIR, 'model', 'svd_model.pkl'), 'rb'))
movies_ml = pickle.load(open(os.path.join(BASE_DIR, 'model', 'movies_ml.pkl'), 'rb'))
ratings = pickle.load(open(os.path.join(BASE_DIR, 'model', 'ratings.pkl'), 'rb'))

all_movies = movies_df['title'].tolist()
templates = Jinja2Templates(directory="app/templates")

similarity = pickle.load(open('model/similarity.pkl', 'rb'))
movies_df = pickle.load(open('model/movies.pkl', 'rb'))
svd = pickle.load(open('model/svd_model.pkl', 'rb'))
movies_ml = pickle.load(open('model/movies_ml.pkl', 'rb'))
ratings = pickle.load(open('model/ratings.pkl', 'rb'))

all_movies = movies_df['title'].tolist()

def find_movie(title):
    if title in all_movies:
        return title
    for movie in all_movies:
        if movie.lower() == title.lower():
            return movie
    matches = get_close_matches(title, all_movies, n=1, cutoff=0.6)
    if matches:
        return matches[0]
    return None

def recommend_content(movie_title):
    actual_title = find_movie(movie_title)
    if not actual_title:
        return [], None
    
    idx = movies_df[movies_df['title'] == actual_title].index[0]
    distances = sorted(
        list(enumerate(similarity[idx])),
        reverse=True,
        key=lambda x: x[1]
    )[1:21]
    
    filtered = [(i, score) for i, score in distances 
                if movies_df.iloc[i]['vote_count'] >= 100]
    sorted_movies = sorted(
        filtered, 
        key=lambda x: movies_df.iloc[x[0]]['vote_average'], 
        reverse=True
    )[:10]
    
    results = []
    for movie_idx, score in sorted_movies:
        results.append({
            'title': movies_df.iloc[movie_idx]['title'],
            'rating': movies_df.iloc[movie_idx]['vote_average'],
            'similarity': round(score, 3)
        })
    return results, actual_title

def recommend_collab(user_id):
    try:
        user_id = int(user_id)
    except:
        return []
    
    all_movie_ids = ratings['movieId'].unique()
    rated_movies = ratings[ratings['userId'] == user_id]['movieId'].values
    unrated_movies = [m for m in all_movie_ids if m not in rated_movies]
    
    predictions = []
    for movie_id in unrated_movies:
        pred = svd.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))
    
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    results = []
    for movie_id, rating in predictions[:10]:
        title = movies_ml[movies_ml['movieId'] == movie_id]['title'].values
        if len(title) > 0:
            results.append({
                'title': title[0],
                'predicted_rating': round(rating, 2)
            })
    return results

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "all_movies": all_movies
    })

@app.post("/recommend/content", response_class=HTMLResponse)
async def content_recommend(request: Request):
    form = await request.form()
    movie_title = form.get('movie_title', '')
    recommendations, actual_title = recommend_content(movie_title)
    return templates.TemplateResponse(request, "index.html", {
        "all_movies": all_movies,
        "content_results": recommendations,
        "searched_movie": actual_title,
        "original_search": movie_title,
        "not_found": not actual_title
    })

@app.post("/recommend/collab", response_class=HTMLResponse)
async def collab_recommend(request: Request):
    form = await request.form()
    user_id = form.get('user_id', '')
    recommendations = recommend_collab(user_id)
    return templates.TemplateResponse(request, "index.html", {
        "all_movies": all_movies,
        "collab_results": recommendations,
        "searched_user": user_id,
    })