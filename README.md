# Tracklab | Spotify popularity classification

**[Open the live Streamlit app](https://spotifyclassification-jbhqv2wmtqj8cxq8izcw2c.streamlit.app/)** · [GitHub repository](https://github.com/kaderdemircan/SpotifyClassification)

**Kader Demircan** · Student number `0515230017`
Programming for Data Science · Term Project

## Research question

Can audio features and musical metadata separate High Popularity from Low Popularity in the supplied playlist collection? Explore the source records, compare distributions, inspect the fitted preprocessing and forest rankings, then compare classifiers and enter a profile in Prediction.

For playlist editors reviewing a large catalog, the results show the risk of screening tracks by sound alone. Even the more accurate model misses 196 of 265 High tracks in the test set.

## Run locally

Use Python 3.13 and open a terminal in the directory containing app.py. In PowerShell run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_app.py
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open the local URL printed by Streamlit. On macOS or Linux use python3 to create the environment and .venv/bin/python for the other commands. The first render trains both models. Streamlit caches the fitted pipelines in memory. Restart after replacing either CSV. No API token or downloaded model is required.

## Data and labels

[Solomon Ameh's Spotify Music Dataset on Kaggle](https://www.kaggle.com/datasets/solomonameh/spotify-music-dataset). The data directory contains copies of the two supplied CSVs under their canonical names. Both contain 29 fields in different orders. pandas aligns by name. The overview includes per-column types and null counts. Several integer-valued audio fields read as floats in Low because of missing data.

| Source | Rows | Score range | Exact duplicate rows | Repeated IDs beyond first | Rows at 68 |
|---|---:|---:|---:|---:|---:|---:|
| High | 1686 | 68–100 | 0 | 249 | 124 |
| Low | 3145 | 11–68 | 0 | 44 | 45 |

src/data_preprocessing.py assigns popularity_class from file membership (High 1, Low 0). All 169 entries at 68 are ambiguous by score and excluded. This resolves all 43 shared IDs. A Low entry scored 50 has no usable audio measurements and is removed to avoid manufacturing an entire profile. Of 4,661 remaining entries, 281 repeat a track_id. Keep the first occurrence in file order. Matching on ID preserves distinct recordings with similar names. Final sample: 4,380 tracks, 30 columns including the target, 1,325 High and 3,055 Low.

## Modeling choices

src/model_training.py selects ten continuous inputs (danceability, energy, valence, acousticness, instrumentalness, speechiness, liveness, tempo, loudness and duration_ms) plus musical key and mode. These can be entered without knowing a track's popularity. Time signature was omitted to keep the form compact. The allowlist excludes

- track_popularity, popularity_class and source information because they reveal the answer.
- track_id, id, uri, track_href, analysis_url and track_album_id because they identify records.
- playlist_id, playlist_name, playlist_genre and playlist_subgenre because collection choices may encode the sampling process.
- track_artist, track_name, track_album_name and track_album_release_date to reduce memorization and release-era effects. The type field describes the API object.

The same stratified 80/20 split (seed 42) gives 3,504 training and 876 test tracks. Each pipeline fits a separate ColumnTransformer on training rows only. Median imputation precedes numeric standardization. Categorical imputation uses the mode before one-hot encoding with unknown categories ignored. Complete training inputs mean the imputers are safeguards. Scaling makes Euclidean distances comparable. Trees share the transformation for consistency.

Random Forest uses 250 trees and seed 42. kNN uses 15 uniformly weighted neighbors. Both configurations are fixed without tuning on the test set. Forest impurity importance describes training splits only and does not select predictors. Correlated features can share importance. Rankings cannot demonstrate causal effects.

src/visualization.py normalizes each histogram within class. The classification tab shows actual classes by row and predictions by column plus per-class and averaged metrics. Prediction uses the fitted pipelines directly. Input bounds are interface limits. Predictions outside observed ranges warrant caution.

## Held-out results

| Model | Accuracy | Error rate | High precision | High recall | High F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 71.46% | 28.54% | 56.10% | 26.04% | 0.356 | 0.586 |
| kNN | 69.29% | 30.71% | 48.65% | 27.17% | 0.349 | 0.574 |

Of 611 Low and 265 High tracks, the forest correctly identified 557 Low and 69 High (54 false positives and 196 false negatives). kNN identified 535 Low and 72 High (76 false positives and 193 false negatives). Always choosing Low yields 69.75% accuracy and zero High recall. The forest gains 1.71 percentage points over this baseline and has higher High precision and F1 than kNN. kNN finds three more High tracks. Both miss nearly three quarters of High tracks, so evidence for reliable separation is weak.

These are results from a single random track split. Artists or alternate versions may recur across splits. Playlist sampling, class imbalance and excluding the shared boundary affect generalization. The study neither forecasts future popularity nor represents all Spotify tracks.

## Verification and deployment

Run `python test_app.py` in the environment with the dependencies installed. The test checks unique track IDs, class counts, the training sample count used by each scaler, all six tabs, six charts and both prediction flows. It compares the displayed accuracy and error rate with the held-out results for each classifier.

Streamlit Community Cloud runs `app.py` from the repository root on `main`. The project includes the CSV files, dependency versions and theme configuration. Local testing used Python 3.13.

## References

- Solomon Ameh, [Spotify Music Dataset](https://www.kaggle.com/datasets/solomonameh/spotify-music-dataset), Kaggle. Source of both popularity files.
- [Streamlit documentation](https://docs.streamlit.io/) for the dashboard and [AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest) for interface tests.
- Scikit-learn documentation for [pipelines](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) and [nearest neighbors](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html).
- Plotly Express documentation for [histograms](https://plotly.com/python/histograms/) and [box plots](https://plotly.com/python/box-plots/).

## AI Use Statement

OpenAI Codex inspected the CSVs, generated the preprocessing and model code, built the Streamlit interface, wrote tests and drafted this README. It also compared the project with the assignment requirements. Codex ran the automated checks described above and compared the reported metrics with the results from the supplied data. These checks cover implementation behavior. They do not establish that the model generalizes beyond this sample.
