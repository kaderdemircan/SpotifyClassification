from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
NUM = "danceability energy valence acousticness instrumentalness speechiness liveness tempo loudness duration_ms".split()
CAT = ["key", "mode"]
FEATURES = NUM + CAT
TARGET = "popularity_class"
LABELS = ["Low Popularity", "High Popularity"]


def load():
    high, low = [pd.read_csv(DATA / f"{name}_popularity_spotify_data.csv", keep_default_na=False, na_values=[""])
                 for name in ("high", "low")]
    if set(high) != set(low) or not set(FEATURES + ["track_id", "track_popularity"]) <= set(high):
        raise ValueError("Check the columns of both Spotify files.")
    raw = pd.concat([high.assign(popularity_class=1), low.assign(popularity_class=0)],
                    ignore_index=True)
    if raw.track_id.isna().any() or raw.track_popularity.isna().any():
        raise ValueError("Missing track ID or score.")
    valid = raw.loc[raw.track_popularity != 68].dropna(subset=FEATURES, how="all")
    if not valid.track_popularity.gt(68).eq(valid[TARGET]).all():
        raise ValueError("File labels conflict with the observed score boundary.")
    clean = valid.drop_duplicates("track_id").reset_index(drop=True)
    audit = pd.DataFrame({
        "Rows": [len(high), len(low)],
        "Exact duplicates": [d.duplicated().sum() for d in (high, low)],
        "Repeated IDs beyond first": [d.track_id.duplicated().sum() for d in (high, low)],
        "Score 68": [d.track_popularity.eq(68).sum() for d in (high, low)],
        "Missing cells": [d.isna().sum().sum() for d in (high, low)]
    }, index=["High", "Low"])
    schema = pd.DataFrame({"High type": high.dtypes.astype(str), "Low type": low.dtypes.astype(str),
                           "High missing": high.isna().sum(), "Low missing": low.isna().sum(),
                           "Clean missing": clean[high.columns].isna().sum()})
    return clean, audit, schema, len(set(high.track_id) & set(low.track_id))


