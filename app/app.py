import os

print("Current Working Directory:")
print(os.getcwd())

from flask import Flask, render_template, request
import pandas as pd
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)
history = []
user_liked_songs = []
# Load dataset
data = pd.read_csv("data/songs_with_emotions.csv")

feature_columns = [
'danceability',
'energy',
'valence',
'tempo',
'anger',
'anticipation',
'disgust',
'fear',
'joy',
'sadness',
'surprise',
'trust',
'positive',
'negative'
]

features = data[feature_columns]

# Train KNN
knn = NearestNeighbors(
    n_neighbors=20,
    metric='euclidean'
)

knn.fit(features)


# Emotion Transition Playlist

data['emotion_score'] = (
    data['joy']
    + data['trust']
    + data['positive']
    - data['sadness']
    - data['fear']
    - data['negative']
)

songs_transition = data.sort_values(
    by='emotion_score'
)

def emotion_transition_playlist(
    current_mood="sad",
    target_mood="happy",
    steps=5
):

    mood_map = {
        "sad": -40,
        "neutral": 0,
        "happy": 40
    }

    start = mood_map[current_mood]

    end = mood_map[target_mood]

    playlist = []

    for i in range(steps):

        point = start + (
            (end-start)*i/(steps-1)
        )

        idx = (
            songs_transition['emotion_score']
            - point
        ).abs().idxmin()

        playlist.append(
            songs_transition.loc[idx,'track_name']
        )

    return playlist

def learn_preferences(liked_songs):

    user_profile = data[
        data['track_name'].isin(liked_songs)
    ]

    profile = user_profile[
        feature_columns
    ].mean()

    profile = profile / profile.sum()

    return profile.to_dict()


def recommend_with_wpm(song_name, weights, n=20):

    matches = data[
        data['track_name'].str.lower().str.strip()
        == song_name.lower().strip()
    ]

    if matches.empty:
        raise Exception("Song Not Found")

    song_index = matches.index[0]

    distances, indices = knn.kneighbors(
        features.iloc[[song_index]],
        n_neighbors=n
    )

    candidates = data.iloc[
        indices[0]
    ].copy()

    candidates = candidates[
        candidates['track_name'] != song_name
    ]

    def wpm_score(row):

        score = 1

        for feature, weight in weights.items():

            score *= (row[feature] + 1) ** weight

        return score

    candidates['wpm_score'] = candidates.apply(
        wpm_score,
        axis=1
    )

    candidates = candidates.sort_values(
        by='wpm_score',
        ascending=False
    )

    results = []

    for song in candidates['track_name'].head(5):

        spotify_url = (
            "https://open.spotify.com/search/" +
            song.replace(" ", "%20")
        )

        results.append({
            "name": song,
            "spotify_url": spotify_url
        })

    return results
@app.route("/")
def homepage():

    return render_template(
        "home.html"
    )


@app.route("/recommend", methods=["GET", "POST"])
def recommend_page():

    recommendations = []

    if request.method == "POST":

        song_name = request.form["song"].strip()

        # Check whether the song exists in the dataset
        songs = data['track_name'].str.strip().str.lower()

        if song_name.lower() not in songs.values:
            return render_template(
                "recommend.html",
                recommendations=["Song Not Found"]
            )

        if song_name not in user_liked_songs:
            user_liked_songs.append(song_name)

        liked_songs = user_liked_songs[-3:]

        weights = learn_preferences(
            liked_songs
        )

        print("Liked Songs:", liked_songs)
        print("Learned Weights:")
        print(weights)

        history.append(
            f"Recommended for: {song_name}"
        )

        history.append(
            "🎵 " + song_name
        )

        try:

            recommendations = recommend_with_wpm(
                song_name,
                weights
            )

        except Exception:

            recommendations = [
                "Song Not Found"
            ]

    return render_template(
        "recommend.html",
        recommendations=recommendations
    )


@app.route("/mood", methods=["GET", "POST"])
def mood_page():

    playlist = []

    if request.method == "POST":

        current = request.form["current_mood"]

        target = request.form["target_mood"]

        playlist = emotion_transition_playlist(
            current,
            target
        )

        history.append(
         f"😊 {current.title()} → {target.title()}"
      )

    return render_template(
        "mood.html",
        playlist=playlist
    )


@app.route("/library")
def library_page():

    return render_template(
        "library.html",
        history=history
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)