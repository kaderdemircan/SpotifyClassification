import plotly.express as px
import streamlit as st
from src.data_preprocessing import LABELS, TARGET

GREEN = "#36E58A"


def show(fig):
    fig.update_layout(margin=dict(l=10, r=15, t=60, b=15), legend_title_text="",
                      legend=dict(orientation="h", y=1.01, x=1, xanchor="right"),
                      title_font_size=18)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def distributions(data):
    for col, label in [("loudness", "Loudness (dB)"), ("valence", "Valence (0–1)")]:
        frame = data.assign(Group=data[TARGET].map(dict(enumerate(LABELS))))
        fig = px.histogram(frame, x=col, color="Group", histnorm="percent", barmode="overlay",
                           opacity=.66, nbins=45, labels={col: label},
                           color_discrete_map={LABELS[0]: "#939BFF", LABELS[1]: GREEN})
        fig.update_layout(title=f"{label} by class", yaxis_title="Tracks within class (%)")
        show(fig)
        low, high = data.groupby(TARGET)[col].median()
        concept = "Higher dB values indicate louder recordings." if col == "loudness" else "Higher valence describes a more positive musical tone."
        st.write(f"{concept} Median {col} is {high:.3f} for High and {low:.3f} for Low. "
                 "The distributions overlap, so a single cutoff would misclassify tracks.")


    duration = frame.assign(minutes=frame.duration_ms / 60000)
    box = px.box(duration, x="Group", y="minutes", color="Group", points="outliers",
                 labels={"Group": "Popularity class", "minutes": "Duration (minutes)"},
                 title="Track duration by class",
                 color_discrete_map={LABELS[0]: "#939BFF", LABELS[1]: GREEN})
    show(box.update_layout(showlegend=False))
    low, high = data.groupby(TARGET).duration_ms.median() / 60000
    st.write(f"The boxes show the middle half of track lengths, with medians of {high:.2f} minutes "
             f"for High and {low:.2f} for Low. The boxes overlap and some tracks run unusually long. "
             "Duration can help in combination with other features, but similar lengths occur in both groups.")
