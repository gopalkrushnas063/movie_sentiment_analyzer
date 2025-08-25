from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re
import nltk
import requests
from typing import List, Optional

# Download NLTK data
nltk.download('stopwords')

# --- Initialize FastAPI App ---
app = FastAPI(
    title="Movie Sentiment Analysis API", 
    description="An API that fetches movie data from OMDb and predicts sentiment of user reviews.", 
    version="2.0"
)

# --- Configuration ---
OMDB_API_KEY = "1e5920fc"  # REPLACE WITH YOUR ACTUAL API KEY
OMDB_BASE_URL = "http://www.omdbapi.com/"

# --- Load the Model and Assets ---
print("Loading model and vectorizer...")
try:
    lr_model = joblib.load('logistic_regression_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    print("Models loaded successfully!")
except FileNotFoundError:
    print("Model files not found. Please train the model first.")
    exit(1)

# Initialize text cleaning tools
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# --- Define Request/Response Models ---
class MovieRequest(BaseModel):
    movie_title: str
    year: Optional[str] = None

class MovieInfo(BaseModel):
    title: str
    year: str
    genre: str
    director: str
    actors: str
    plot: str
    imdb_rating: str
    poster: str

class ReviewSentiment(BaseModel):
    review_text: str
    sentiment: str
    confidence: float

class MovieSentimentResponse(BaseModel):
    movie_info: MovieInfo
    overall_sentiment: str
    positive_percentage: float
    negative_percentage: float
    total_reviews_analyzed: int
    review_examples: List[ReviewSentiment]

# --- Helper Functions ---
def clean_text(text):
    """Cleans and preprocesses text for sentiment analysis."""
    if not text or not isinstance(text, str):
        return ""
    
    # 1. Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # 2. Remove non-alphabetic characters and convert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    # 3. Remove stopwords and apply stemming
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

def analyze_sentiment(text):
    """Analyzes sentiment of a single text."""
    cleaned_text = clean_text(text)
    if not cleaned_text.strip():
        return "NEUTRAL", 0.5
    
    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = lr_model.predict(text_tfidf)[0]
    confidence = lr_model.predict_proba(text_tfidf)[0].max()
    
    return "POSITIVE" if prediction == 1 else "NEGATIVE", round(confidence, 4)

def fetch_movie_data(title: str, year: Optional[str] = None):
    """Fetches movie data from OMDb API."""
    params = {
        'apikey': OMDB_API_KEY,
        't': title,
        'plot': 'full'
    }
    
    if year:
        params['y'] = year
    
    try:
        response = requests.get(OMDB_BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get('Response') == 'False':
            raise HTTPException(status_code=404, detail=f"Movie not found: {data.get('Error')}")
        
        return data
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"OMDb API error: {str(e)}")

def get_sample_reviews(movie_title):
    """Generates sample reviews based on movie title (for demo purposes)."""
    # In a real application, you'd fetch actual reviews from IMDB/other sources
    sample_reviews = [
        f"{movie_title} was an amazing film with great acting and storytelling.",
        f"I really enjoyed {movie_title}. The cinematography was beautiful.",
        f"{movie_title} had a weak plot and poor character development.",
        f"Disappointed with {movie_title}. The ending was predictable and boring.",
        f"{movie_title} is a masterpiece that deserves all the awards!",
        f"Not my favorite. {movie_title} felt too long and drawn out.",
        f"Brilliant performance by the cast of {movie_title}. Highly recommended!",
        f"{movie_title} was okay, but nothing special compared to other films.",
        f"A must-watch! {movie_title} exceeded all my expectations.",
        f"{movie_title} had potential but failed to deliver a compelling story."
    ]
    return sample_reviews

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {
        "message": "Movie Sentiment Analysis API",
        "endpoints": {
            "GET /docs": "Interactive API documentation",
            "POST /analyze-movie": "Analyze sentiment for a movie",
            "GET /movie/{title}": "Get movie info only"
        }
    }

@app.get("/movie/{title}")
def get_movie_info(title: str, year: Optional[str] = None):
    """Get basic movie information from OMDb."""
    movie_data = fetch_movie_data(title, year)
    
    return MovieInfo(
        title=movie_data.get('Title', 'N/A'),
        year=movie_data.get('Year', 'N/A'),
        genre=movie_data.get('Genre', 'N/A'),
        director=movie_data.get('Director', 'N/A'),
        actors=movie_data.get('Actors', 'N/A'),
        plot=movie_data.get('Plot', 'N/A'),
        imdb_rating=movie_data.get('imdbRating', 'N/A'),
        poster=movie_data.get('Poster', 'N/A')
    )

@app.post("/analyze-movie", response_model=MovieSentimentResponse)
def analyze_movie_sentiment(request: MovieRequest):
    """
    Analyze sentiment for a movie by generating sample reviews and predicting sentiment.
    """
    # Fetch movie data from OMDb
    movie_data = fetch_movie_data(request.movie_title, request.year)
    
    # Get sample reviews (in real app, you'd fetch from IMDB/other sources)
    sample_reviews = get_sample_reviews(request.movie_title)
    
    # Analyze sentiment for each review
    analyzed_reviews = []
    positive_count = 0
    total_reviews = len(sample_reviews)
    
    for review in sample_reviews:
        sentiment, confidence = analyze_sentiment(review)
        analyzed_reviews.append(ReviewSentiment(
            review_text=review,
            sentiment=sentiment,
            confidence=confidence
        ))
        if sentiment == "POSITIVE":
            positive_count += 1
    
    # Calculate percentages
    positive_percentage = round((positive_count / total_reviews) * 100, 2)
    negative_percentage = round(100 - positive_percentage, 2)
    
    # Determine overall sentiment
    if positive_percentage > 60:
        overall_sentiment = "POSITIVE"
    elif positive_percentage < 40:
        overall_sentiment = "NEGATIVE"
    else:
        overall_sentiment = "MIXED"
    
    # Prepare movie info
    movie_info = MovieInfo(
        title=movie_data.get('Title', 'N/A'),
        year=movie_data.get('Year', 'N/A'),
        genre=movie_data.get('Genre', 'N/A'),
        director=movie_data.get('Director', 'N/A'),
        actors=movie_data.get('Actors', 'N/A'),
        plot=movie_data.get('Plot', 'N/A'),
        imdb_rating=movie_data.get('imdbRating', 'N/A'),
        poster=movie_data.get('Poster', 'N/A')
    )
    
    return MovieSentimentResponse(
        movie_info=movie_info,
        overall_sentiment=overall_sentiment,
        positive_percentage=positive_percentage,
        negative_percentage=negative_percentage,
        total_reviews_analyzed=total_reviews,
        review_examples=analyzed_reviews[:3]  # Return first 3 examples
    )

# Health check endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)