"""Load CVs, offers and labels from disk."""
import glob
import json


def _read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def load_cvs(folder="cv_benchmark/data/json"):
    cvs = []
    for path in sorted(glob.glob(folder + "/*.json")):
        cvs.append(_read_json(path))
    return cvs


def load_offers(folder="embedding/data/offers"):
    offers = []
    for path in sorted(glob.glob(folder + "/*.json")):
        offers.append(_read_json(path))
    return offers


def load_labels(path="embedding/data/labels.json"):
    return _read_json(path)