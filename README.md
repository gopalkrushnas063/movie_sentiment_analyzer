# 🎬 Movie Sentiment Analyzer

A powerful AI-powered web API that analyzes movie review sentiments using **Machine Learning** and integrates with **OMDb API** to fetch detailed movie information.

---

## ✨ Features

- **Sentiment Analysis**: Predicts whether movie reviews are positive or negative  
- **OMDb Integration**: Fetches movie details (title, year, cast, plot, etc.) from OMDb API  
- **RESTful API**: Built with **FastAPI** for blazing-fast performance  
- **Machine Learning**: Supports **Logistic Regression** and **Neural Network** models  
- **Interactive Docs**: Explore API via **Swagger UI** at `/docs` and **ReDoc** at `/redoc`  

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OMDb API Key ([Get it here](http://www.omdbapi.com/apikey.aspx))

### Installation

Clone the repository and navigate into it:
```bash
git clone https://github.com/your-username/movie-sentiment-analyzer.git
cd movie-sentiment-analyzer

Create a virtual environment and activate it:

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install dependencies:

pip install -r requirements.txt


Set up environment variables:

echo "OMDB_API_KEY=your_omdb_api_key_here" > .env


(Optional) Train the models — pre-trained ones are already included:

jupyter notebook Sentiment_Analysis_Model.ipynb
# Run all cells to train and save models


Run the API:

uvicorn main:app --reload


Open in your browser:

http://localhost:8000
http://localhost:8000/docs   # Swagger UI
http://localhost:8000/redoc  # ReDoc

📊 API Endpoints
🔍 Get Movie Information
GET /movie/{title}?year=2020

🎯 Analyze Movie Sentiment
POST /analyze-movie
Content-Type: application/json

{
  "movie_title": "Inception",
  "year": "2010"
}

❤️ Health Check
GET /health

🧠 Machine Learning Models

This project includes two trained models:

Logistic Regression + TF-IDF → 87.9% accuracy

Neural Network + Embeddings (Keras/TensorFlow)

🛠️ Tech Stack

Backend: FastAPI, Uvicorn

Machine Learning: Scikit-Learn, TensorFlow, Keras

NLP: NLTK, TF-IDF Vectorization

Data Processing: Pandas, NumPy

Visualization: Matplotlib, Seaborn

External APIs: OMDb API

📁 Project Structure
movie-sentiment-analyzer/
├── main.py                       # FastAPI application
├── Sentiment_Analysis_Model.ipynb # Jupyter notebook for model training
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
├── README.md                     # Documentation
├── .env                          # Environment variables (create this)
└── venv/                         # Virtual environment (ignored in git)

🔧 Configuration

Create a .env file in the root directory:

OMDB_API_KEY=your_omdb_api_key_here


Example .env.example file for contributors:

# OMDb API Configuration
# Get your free API key from: http://www.omdbapi.com/apikey.aspx
OMDB_API_KEY=your_omdb_api_key_here

# Optional: Server configuration
# HOST=0.0.0.0
# PORT=8000
# DEBUG=True

🚀 Deployment
Local Development
uvicorn main:app --reload

Production (Gunicorn + Uvicorn)
pip install gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker main:app

Docker (optional)
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

🤝 Contributing

Fork the repository

Create a feature branch

git checkout -b feature/amazing-feature


Commit changes

git commit -m "Add amazing feature"


Push to branch

git push origin feature/amazing-feature


Open a Pull Request

📝 License

This project is licensed under the MIT License - see the LICENSE
 file for details.

🙏 Acknowledgments

OMDb API for movie data

IMDb for the review dataset

FastAPI for the awesome web framework