"""TF-IDF (mots + caractères) et régression logistique. Aucun réglage."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42


def build_model() -> Pipeline:
    common = dict(strip_accents="unicode", sublinear_tf=True, min_df=2)
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), **common)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 **common)),
    ])
    return Pipeline([
        ("tfidf", features),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                   max_iter=5000, random_state=SEED)),
    ])
