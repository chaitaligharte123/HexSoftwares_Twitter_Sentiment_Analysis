import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

data = pd.read_csv(
    r"C:\Users\kalpe\program\HexSoftwares_Twitter Sentiment Analysis\training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    header=None
)

print(data.head())   # STEP 4 output

stop_words = set(stopwords.words('english'))

def clean_tweet(tweet):
    tweet = re.sub(r"http\S+", "", tweet)
    tweet = re.sub(r"@\S+", "", tweet)
    tweet = re.sub(r"#\S+", "", tweet)
    tweet = re.sub(r"[^A-Za-z\s]", "", tweet)
    tweet = tweet.lower()
    tweet = " ".join(word for word in tweet.split() if word not in stop_words)
    return tweet

data['clean_tweet'] = data[5].apply(clean_tweet)

print(data[['clean_tweet']].head())   # STEP 5 output
from textblob import TextBlob

def get_sentiment(tweet):
    analysis = TextBlob(tweet)
    if analysis.sentiment.polarity > 0:
        return "Positive"
    elif analysis.sentiment.polarity < 0:
        return "Negative"
    else:
        return "Neutral"

data['predicted_sentiment'] = data['clean_tweet'].apply(get_sentiment)

print(data[['clean_tweet', 'predicted_sentiment']].head())
