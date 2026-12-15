"""Run from project root with python test_app.py."""
from streamlit.testing.v1 import AppTest
from src.data_preprocessing import load, FEATURES, TARGET
from src.model_training import train


def check():
    data, audit, schema, overlap = load()
    assert data.track_id.is_unique and not data.track_popularity.eq(68).any()
    assert data[TARGET].value_counts().to_dict() == {0: 3055, 1: 1325}
    assert data[FEATURES].notna().all().all()
    x, models, scores, reports, matrices = train(data)
    print(scores.to_string(), matrices, reports)
    for model in models.values():
        assert list(model.feature_names_in_) == FEATURES
        assert model[0].named_transformers_["audio"][1].n_samples_seen_ == len(x)
    app = AppTest.from_file("app.py", default_timeout=90).run()
    assert not app.exception and not app.error, (app.exception, app.error)
    print([tab.label for tab in app.tabs])
    assert len(app.tabs) == 6 and len(app.get("plotly_chart")) == 6
    for name in models:
        app.selectbox[0].select(name)
        app.slider[0].set_value(.72)
        app.number_input[0].set_value(123.)
        app.button[0].click().run()
        assert not app.exception and not app.error and name in app.success[0].value
        assert app.metric[-2].value == f"{scores.loc[name, 'Accuracy']:.2%}"
        assert app.metric[-1].value == f"{1 - scores.loc[name, 'Accuracy']:.2%}"
        print(app.success[0].value)


if __name__ == "__main__":
    check()
