import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src.data_preprocessing import FEATURES, NUM, CAT, TARGET, LABELS


def train(data):
    x, test, y, truth = train_test_split(data[FEATURES], data[TARGET], test_size=.2,
                                          random_state=42, stratify=data[TARGET])
    models, reports, matrices, scores = {}, {}, {}, {}
    for name, estimator in [("Random Forest", RandomForestClassifier(n_estimators=250, random_state=42)),
                            ("kNN", KNeighborsClassifier(n_neighbors=15))]:
        prep = ColumnTransformer([
            ("audio", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
            ("music", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                    OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CAT)
        ], verbose_feature_names_out=False)
        model = make_pipeline(prep, estimator).fit(x, y)
        pred = model.predict(test)
        report = classification_report(truth, pred, target_names=LABELS, output_dict=True, zero_division=0)
        scores[name] = {"Accuracy": report.pop("accuracy"), **report[LABELS[1]],
                        "Macro F1": report["macro avg"]["f1-score"]}
        reports[name] = pd.DataFrame(report).T
        matrices[name] = confusion_matrix(truth, pred)
        models[name] = model
    return x, models, pd.DataFrame(scores).T.drop(columns="support"), reports, matrices

