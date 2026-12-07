"""Load CVs, offers and labels from disk."""
import glob
import json


def load_cvs(folder="cv_benchmark/data/json"):
    cvs = []
    for path in sorted(glob.glob(folder + "/*.json")):
        with open(path, encoding="utf-8") as f:
            cvs.append(json.load(f))
    return cvs


def load_offers(folder="embedding/data/offers"):
    offers = []
    for path in sorted(glob.glob(folder + "/*.json")):
        with open(path, encoding="utf-8") as f:
            offers.append(json.load(f))
    return offers


def load_labels(path="embedding/data/labels.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)