import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_preprocessing import load, NUM, CAT, LABELS, TARGET
from src.model_training import train
from src.visualization import distributions, show, GREEN

st.set_page_config(page_title="Tracklab | Spotify classification", layout="wide")
st.markdown("""<style>
.block-container{max-width:1320px;padding-top:3rem}
[data-testid="stMetric"]{background:#15231e;border:1px solid #284437;padding:16px;border-radius:14px}
[data-testid="stMetricValue"]{color:#56eea2}
h1{letter-spacing:-.045em}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def study():
    clean, audit, schema, overlap = load()
    return clean, audit, schema, overlap, train(clean)


try:
    data, audit, schema, overlap, result = study()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not prepare the Spotify study. {error}")
    st.stop()

x, models, scores, reports, matrices = result
forest = models["Random Forest"]
prep = forest[0]
notes = "C C♯ D D♯ E F F♯ G G♯ A A♯ B".split()
modes = ["Minor", "Major"]
st.markdown(":green[**TRACKLAB   /   SPOTIFY AUDIO STUDY**]")
st.title("What separates popular tracks?")
st.caption("Binary classification  ·  Spotify playlist sample  ·  Historical labels only")
st.markdown("""
<div style="
    background-color: #15231e;
    border: 1px solid #284437;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 20px;
">
    <span style="color: #56eea2; font-weight: 600;">
        STUDENT INFORMATION
    </span>
    <p style="color: white; margin: 8px 0 0 0;">
        Name Surname: Kader Demircan
        <br>
        Student Number: 0515230017
    </p>
</div>
""", unsafe_allow_html=True)
overview, charts, processing, importance, classification, prediction = st.tabs([
    "Data Overview", "Visualization", "Preprocessing", "Feature Importance / Selection",
    "Classification", "Prediction"])

with overview:
    st.write("Can audio features and musical metadata distinguish High Popularity from Low Popularity? "
             "We compare two classifiers on tracks collected from Spotify playlists. "
             "[Original Kaggle dataset](https://www.kaggle.com/datasets/solomonameh/spotify-music-dataset)")
    st.write("In Solomon Ameh’s Spotify Music Dataset, each cleaned row represents one unique track ID. "
             "Playlist editors can use this comparison to see how much audio alone tells them about "
             "historical popularity before relying on it to screen a large catalog. "
             "The sample does not measure promotion or listener exposure.")
    st.markdown("**Target** · `popularity_class` (High = 1, Low = 0)  \n"
                "**Numeric inputs** · " + ", ".join(NUM) + "  \n"
                "**Categorical inputs** · musical key and mode")
    with st.expander("Descriptive statistics for numeric inputs"):
        st.dataframe(data[NUM].describe().T.round(4))
    counts = data[TARGET].value_counts()
    for card, (name, value) in zip(st.columns(4), [
        ("Unique tracks", len(data)), ("Columns incl. target", len(data.columns)),
        ("High · 1", counts[1]), ("Low · 0", counts[0])]):
        card.metric(name, f"{value:,}")
    st.subheader("From playlist entries to tracks")
    st.dataframe(audit)
    st.write(f"The two files share {overlap} track IDs and 29 columns in different orders. "
             "We remove all 169 entries scored 68 because both labels occur there. "
             "We drop one row without audio and keep the first remaining entry per track ID. "
             "Scores above 68 are High and those below are Low.")
    with st.expander("Column types and missing values"):
        st.dataframe(schema)
    st.subheader("Cleaned sample")
    st.dataframe(data.sample(12, random_state=42).set_index(["track_name", TARGET]))

with charts:
    st.subheader("How the groups overlap")
    st.caption("In each histogram, each class totals 100% independently so the larger Low group does not dominate.")
    distributions(data)

with processing:
    st.subheader("Inside the training pipeline")
    audio = prep.named_transformers_["audio"]
    filled = pd.DataFrame(audio[0].transform(x[NUM]), columns=NUM)
    scaled = pd.DataFrame(audio.transform(x[NUM]), columns=NUM)
    st.write("Training medians fill missing numeric inputs. The most frequent category fills missing key or mode. "
             "These fallbacks preserve partial rows. No predictor gaps remain in this training split.")
    st.write("StandardScaler subtracts each training mean and divides by its standard deviation. "
             "This keeps duration in milliseconds from dominating kNN distances. Tree splits depend on ordering, so Random Forest does not require scaling. Both models use the same transformations for consistency.")
    st.dataframe(pd.DataFrame({"Missing before": x[NUM].isna().sum(), "Min": filled.min(), "Max": filled.max(), "Median": audio[0].statistics_,
                               "Missing after": filled.isna().sum(), "Mean before": filled.mean(),
                               "SD before": filled.std(ddof=0), "Mean after": scaled.mean(),
                               "SD after": scaled.std(ddof=0)}).round(4))
    st.subheader("Musical categories")
    st.write("One-hot encoding creates binary columns so numeric key codes do not imply an ordered distance. "
             "Key 0 is C. Mode 0 is minor and 1 is major.")
    music = prep.named_transformers_["music"]
    sample = x[CAT].head().reset_index(drop=True)
    st.dataframe(sample.join(pd.DataFrame(music.transform(sample), columns=music.get_feature_names_out())).astype(int))

with importance:
    names = dict(zip(prep.get_feature_names_out(), [n.replace("_", " ").title() for n in NUM]
                     + ["Key · " + n for n in notes] + modes))
    rank = pd.Series(forest[-1].feature_importances_, index=prep.get_feature_names_out()).rename(index=names)
    rank = rank.sort_values(ascending=False).rename_axis("Feature").reset_index(name="Importance")
    st.subheader("Which features drive forest splits?")
    st.write(", ".join(rank.Feature.head(3)) + " account for the largest average reductions in node impurity "
             "during training. This ranking can favor continuous variables and does not establish causation.")
    st.write("The forest can capture interactions between continuous measurements and binary indicators. "
             "The lowest-ranked indicators are " + ", ".join(rank.Feature.tail(3)) +
             ". Each describes only one category, so a low rank for a single indicator says little about the entire variable.")
    positions = {feature: i for i, feature in enumerate(rank.Feature, 1)}
    st.write(f"Loudness ranks {positions['Loudness']} and valence ranks {positions['Valence']} of {len(rank)}. "
             "Both histograms show higher medians for High tracks, but the overlap helps explain why "
             "the forest also uses other measurements.")
    fig = px.bar(rank, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[GREEN],
                 title="Random Forest · training importance", height=680)
    fig.update_yaxes(autorange="reversed")
    show(fig)
    st.dataframe(rank, hide_index=True)

with classification:
    st.subheader("Held-out performance")
    st.write(f"Shared stratified split · {len(x):,} training / {len(data)-len(x):,} test · seed 42. "
             "Precision, recall and F1 refer to High. Macro F1 weights both classes equally.")
    st.write("Random Forest combines 250 trees to capture interactions. kNN compares each profile with "
             "15 nearby training tracks to test whether similar recordings share a label. "
             "Each pipeline reuses its training scaler on test tracks and form inputs.")
    scores = scores.copy()
    scores.insert(1, "Error rate", 1 - scores.Accuracy)
    st.dataframe(scores.style.format("{:.2%}"))
    st.write(f"Always selecting Low gives {matrices['kNN'][0].sum()/matrices['kNN'].sum():.1%} accuracy. "
             "Compare High precision (how often a High call is correct) with recall (how many High tracks are found). "
             f"{scores['f1-score'].idxmax()} has the highest High F1 on this split.")
    for panel, name in zip(st.columns(2), models):
        with panel:
            show(px.imshow(matrices[name], x=LABELS, y=LABELS, text_auto=True, title=name,
                           labels=dict(x="Predicted", y="Actual", color="Tracks"),
                           color_continuous_scale=["#15231e", GREEN], aspect="auto"))
            st.dataframe(reports[name].round(3))
    st.caption("Playlist selection and repeated artists may influence performance. These results cannot establish future or platform-wide popularity.")

with prediction:
    st.subheader("Classify a track")
    st.write("Start with training medians or enter a track profile. The estimate concerns this dataset only.")
    selector, accuracy_card, error_card = st.columns(3)
    choice = selector.selectbox("Classifier", list(models))
    accuracy_card.metric("Test accuracy", f"{scores.loc[choice, 'Accuracy']:.2%}")
    error_card.metric("Test error rate", f"{scores.loc[choice, 'Error rate']:.2%}")
    st.caption(f"Across all test tracks, error rate equals 1 − accuracy. "
               f"This model found {scores.loc[choice, 'recall']:.1%} of High tracks.")
    with st.form("profile"):
        cols = st.columns(2)
        values = {"key": cols[0].selectbox("Musical key", range(12), format_func=notes.__getitem__),
                  "mode": cols[1].selectbox("Mode", range(2), format_func=modes.__getitem__)}
        cols = st.columns(3)
        for i, feature in enumerate(NUM[:7]):
            values[feature] = cols[i % 3].slider(feature.title(), 0., 1., round(float(x[feature].median()), 4), .0001, format="%.4f")
        for panel, feature, label, lo, hi in zip(st.columns(3), NUM[7:],
                ["Tempo (BPM)", "Loudness (dB)", "Duration (ms)"], [1., -80., 1.], [350., 10., 3600000.]):
            values[feature] = panel.number_input(label, lo, hi, float(x[feature].median()))
        submit = st.form_submit_button("Classify track", type="primary")
    if submit:
        row = pd.DataFrame([values])[x.columns]
        if row.isna().any().any():
            st.error("Complete every input.")
        else:
            if ((row[NUM] < x[NUM].min()) | (row[NUM] > x[NUM].max())).any().any():
                st.warning("Some inputs fall outside training ranges. Interpret cautiously.")
            model = models[choice]
            st.success(f"{choice} · {LABELS[model.predict(row)[0]]}")
            low, high = model.predict_proba(row)[0]
            st.write(f"Low {low:.1%}  ·  High {high:.1%}")
            st.caption("Uncalibrated model probabilities reflect tree estimates or neighbor votes. They are not odds of future success.")
