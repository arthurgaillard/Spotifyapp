"""Récupère le pays des artistes du dataset via Wikidata -> artist_countries.csv.

Le dataset Kaggle ne contient pas la nationalité des artistes. On cherche chaque
artiste principal sur Wikidata (uniquement parmi les entités ayant un identifiant
d'artiste Spotify ou MusicBrainz, pour éviter les homonymes ; nom principal ou alias) et on lit :
  - P27  pays de nationalité (artistes solo)
  - P495 pays d'origine (groupes)
  - P740 lieu de formation -> P17 pays (groupes)
À lancer une seule fois : python build_artist_countries.py
"""
import json
import os
import ssl
import time
import urllib.parse
import urllib.request

import certifi
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "spotify-tracks-dataset-detailed.csv")
OUT_FILE = os.path.join(BASE_DIR, "artist_countries.csv")
# Bundle de certificats à jour (celui du système Python est périmé sur ce poste)
SSL_CTX = ssl.create_default_context(cafile=certifi.where())
ENDPOINT = "https://query.wikidata.org/sparql"
BATCH = 100
MIN_POPULARITY = 50

COUNTRIES = {"Q142": "France", "Q30": "États-Unis"}

QUERY = """
SELECT DISTINCT ?name ?a ?alias ?spotify ?country WHERE {
  VALUES ?name { %s }
  { ?a rdfs:label ?name BIND(false AS ?alias) } UNION { ?a skos:altLabel ?name BIND(true AS ?alias) }
  { ?a wdt:P1902 [] BIND(true AS ?spotify) } UNION { ?a wdt:P434 [] BIND(false AS ?spotify) }
  { ?a wdt:P27 ?country } UNION { ?a wdt:P495 ?country } UNION { ?a wdt:P740/wdt:P17 ?country }
}"""


def sparql_literal(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def query_batch(names):
    values = " ".join(f"{sparql_literal(n)}@{lang}" for n in names for lang in ("en", "fr", "mul"))
    body = urllib.parse.urlencode({"query": QUERY % values, "format": "json"}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={
        "User-Agent": "JdS-conference-demo/1.0 (educational)",
        "Content-Type": "application/x-www-form-urlencoded",
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
                return json.load(r)["results"]["bindings"]
        except Exception as e:
            print(f"  tentative {attempt + 1} échouée : {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Wikidata ne répond pas")


def main():
    df = pd.read_csv(DATA_FILE).dropna(subset=["artists"])
    # Seuls les titres assez populaires peuvent entrer dans l'app (marge sous le seuil de 60)
    df = df[df["popularity"] >= MIN_POPULARITY]
    artists = sorted(df["artists"].str.split(";").str[0].unique())
    print(f"{len(artists)} artistes à chercher")

    # matches[nom][(rang, entité)] = pays ; rang 0 = meilleure correspondance
    matches = {}
    for i in range(0, len(artists), BATCH):
        for row in query_batch(artists[i:i + BATCH]):
            val = lambda k: row[k]["value"]
            # Rang : nom principal avant alias, identifiant Spotify avant MusicBrainz
            rank = 2 * (val("alias") == "true") + (val("spotify") != "true")
            key = (rank, val("a"))
            matches.setdefault(val("name"), {}).setdefault(key, set()).add(val("country").rsplit("/", 1)[-1])
        print(f"  {min(i + BATCH, len(artists))}/{len(artists)}")
        time.sleep(1)

    def entity_label(found):
        # France prioritaire si double nationalité FR/US ; "Autre" si trouvé ailleurs
        return next((COUNTRIES[q] for q in COUNTRIES if q in found), "Autre")

    rows = []
    for artist in artists:
        by_entity = matches.get(artist, {})
        label = ""  # inconnu
        if by_entity:
            best = min(rank for rank, _ in by_entity)
            labels = {entity_label(c) for (rank, _), c in by_entity.items() if rank == best}
            # Plusieurs fiches homonymes de pays différents -> on ne tranche pas
            label = labels.pop() if len(labels) == 1 else "Ambigu"
        rows.append({"artist": artist, "country": label})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8")
    print(out["country"].replace("", "Inconnu").value_counts())


if __name__ == "__main__":
    main()
