import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from textblob import TextBlob
import pickle
import os

MODEL_FILE = "kmeans_model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

def load_data():
    np.random.seed(42)
    complaints = [
        "The battery drains too quickly after the new update.",
        "My phone dies in 2 hours, battery life is terrible now.",
        "Battery is draining extremely fast.",
        "Need a fix for the battery issue, it's unacceptable.",
        "The app crashes every time I try to open the camera.",
        "Camera integration is broken, app freezes.",
        "When I click on upload photo, the app force closes.",
        "Camera bug is annoying, please fix the crash.",
        "Can't upload photos without the app crashing.",
        "UI is confusing, I don't know where to find settings.",
        "Navigation is terrible, too many clicks to get to my profile.",
        "The new redesign is cluttered and hard to use.",
        "Settings menu is hidden, please make it accessible.",
        "Love the new theme, looks very sleek!",
        "Customer service was very helpful.",
        "Great app, but the battery drain is a pain."
    ] * 20
    
    df = pd.DataFrame({"Review": complaints})
    df['Sentiment'] = df['Review'].apply(lambda x: TextBlob(x).sentiment.polarity)
    return df

class FeedbackModel:
    def __init__(self):
        self.df = load_data()
        self.vectorizer = None
        self.kmeans = None
        self.cluster_labels = {}
        self.initialize_models()

    def initialize_models(self):
        if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
            with open(VECTORIZER_FILE, 'rb') as vf:
                self.vectorizer = pickle.load(vf)
            with open(MODEL_FILE, 'rb') as mf:
                self.kmeans = pickle.load(mf)
            X = self.vectorizer.transform(self.df['Review'])
            self.df['Cluster'] = self.kmeans.predict(X)
            num_clusters = len(self.kmeans.cluster_centers_)
        else:
            self.vectorizer = TfidfVectorizer(stop_words='english')
            X = self.vectorizer.fit_transform(self.df['Review'])
            
            num_clusters = 3
            self.kmeans = KMeans(n_clusters=num_clusters, random_state=42)
            self.df['Cluster'] = self.kmeans.fit_predict(X)
            
            with open(VECTORIZER_FILE, 'wb') as vf:
                pickle.dump(self.vectorizer, vf)
            with open(MODEL_FILE, 'wb') as mf:
                pickle.dump(self.kmeans, mf)

        order_centroids = self.kmeans.cluster_centers_.argsort()[:, ::-1]
        terms = self.vectorizer.get_feature_names_out()
        
        for i in range(num_clusters):
            top_words = [terms[ind] for ind in order_centroids[i, :3]]
            self.cluster_labels[i] = " & ".join(top_words).title()
            
        self.df['Topic'] = self.df['Cluster'].map(self.cluster_labels)
        self.df['Sentiment_Label'] = pd.cut(self.df['Sentiment'], bins=[-1, -0.1, 0.1, 1], labels=['Negative', 'Neutral', 'Positive']).astype(str)

    def get_data(self):
        return self.df, self.cluster_labels

    def predict(self, user_review):
        if not user_review.strip():
            return {"error": "Empty review provided."}
            
        user_vec = self.vectorizer.transform([user_review])
        
        if user_vec.sum() == 0:
            return {"error": "The text appears to be gibberish, numbers only, or completely unrelated to our domain."}
            
        cluster_pred = int(self.kmeans.predict(user_vec)[0])
        topic_pred = self.cluster_labels.get(cluster_pred, "Unknown Topic")
        
        sentiment_score = TextBlob(user_review).sentiment.polarity
        if sentiment_score < -0.1:
            sent_label = "Negative 🔴"
        elif sentiment_score > 0.1:
            sent_label = "Positive 🟢"
        else:
            sent_label = "Neutral ⚪"
            
        return {
            "topic_pred": topic_pred,
            "sentiment_score": sentiment_score,
            "sentiment_label": sent_label
        }
