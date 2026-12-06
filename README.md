# 🎧 IA & recommandation musicale

Application Streamlit interactive conçue pour une conférence de vulgarisation devant des lycéens :
**comment une IA peut-elle deviner la musique que tu vas aimer ?**

Le public explore un catalogue de près de 1 900 titres, voit comment un algorithme « entend » une
chanson, obtient des recommandations en direct, puis découvre les limites de l'approche.

## Le parcours

L'application suit les cinq étapes de la conférence (navigation dans le volet de gauche) :

1. **Comment l'IA « entend » une chanson** : chaque titre est réduit à 8 descripteurs audio calculés
   par Spotify (dansant, énergie, acoustique, joie, instrumental, parlé, volume, tempo). On compare
   deux chansons note par note, en rang percentile dans le catalogue.
2. **La carte de la musique** : projection t-SNE des 8 dimensions en 2D, colorable par genre, pays
   ou descripteur.
3. **Recommande-moi !** : recommandations par plus proches voisins (k-NN), à partir d'un ou deux
   artistes aimés ou d'un « son sur mesure » décrit avec des curseurs. L'importance de chaque
   critère se règle en direct et les recommandations bougent sur la carte.
4. **Les pièges de l'IA** : paires de titres quasi identiques pour l'algorithme mais très différents
   pour un humain (*Voyage voyage* de Desireless et *Losing My Religion* de R.E.M., par exemple),
   et un outil pour en chercher soi-même parmi des genres différents.
5. **Et dans la vraie vie ?** : ce que font vraiment les plateformes (filtrage collaboratif,
   traitement du langage, contexte d'écoute), le RGPD, la bulle de filtre et le *Discovery Mode*.

## Comment ça marche

### Données

- **Source** : le *Spotify Tracks Dataset* de Kaggle (environ 114 000 titres, 8 descripteurs audio
  et un genre par titre).
- **Nationalité des artistes** : absente du dataset, elle est récupérée sur Wikidata par
  [`build_artist_countries.py`](build_artist_countries.py) via des requêtes SPARQL par lots. Pour
  éviter les homonymes, seules les entités qui ont un identifiant Spotify ou MusicBrainz sont
  retenues. Le script lit la nationalité (P27) pour les artistes solo, et le pays d'origine (P495)
  ou le lieu de formation (P740) pour les groupes. Il classe ensuite les correspondances (nom
  principal avant alias, identifiant Spotify avant MusicBrainz) et marque « Ambigu » les cas où
  plusieurs fiches désignent des pays différents. Sur 6 362 artistes cherchés, environ 60 % ont un
  pays identifié.
- **Filtre « public lycéen »** : genres grand public, artistes français et américains uniquement,
  seuil de popularité par pays (50 pour la France, 60 pour les États-Unis, car la popularité Spotify
  est mondiale), exclusion manuelle de groupes de metal mal classés, et dédoublonnage des titres
  présents sur plusieurs albums ou en plusieurs versions.
- **Résultat** : `catalogue.parquet`, soit 1 873 titres, 675 artistes et 35 genres, avec les
  coordonnées t-SNE précalculées. C'est le seul fichier de données publié : l'application démarre
  instantanément, sans recalculer la carte.

### Recommandation

- Les 8 descripteurs sont **standardisés** (`StandardScaler`), sinon le tempo (en BPM) et le volume
  (en dB) écraseraient les autres.
- **Profil utilisateur** : la moyenne des titres des artistes choisis, ou le son décrit par les
  curseurs.
- **k-NN pondéré** : chaque descripteur est multiplié par le poids choisi (de 0 à 3). En option, la
  nationalité peut être ajoutée comme dimension supplémentaire.
- **Règles métier** : les artistes choisis sont exclus des candidats, un seul titre est retenu par
  artiste et six recommandations sont affichées.
- **Score de ressemblance** : 100 % pour un titre identique au profil, 0 % pour le titre le plus
  éloigné du catalogue.

### Interface

- Pochettes récupérées via l'API oEmbed publique de Spotify (en parallèle et mises en cache), et
  lecteur Spotify intégré pour écouter chaque extrait.
- Thème sombre et tailles de police agrandies pour rester lisible depuis le fond d'un amphithéâtre.
- Réglages conservés d'une page à l'autre pendant la présentation.
- Accès facultatif par code, lu dans les secrets Streamlit et comparé en temps constant.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pour protéger l'accès, créer `.streamlit/secrets.toml` (jamais publié) :

```toml
password = "mon-code"
```

Sans ce fichier, l'application est ouverte.

### Reconstruire les données (facultatif)

`catalogue.parquet` et `artist_countries.csv` sont fournis. Pour les régénérer, placez
`spotify-tracks-dataset-detailed.csv` (dataset Kaggle) à la racine, puis :

```bash
python build_artist_countries.py   # interroge Wikidata (quelques minutes)
rm catalogue.parquet               # force le recalcul du filtre et de la carte t-SNE
streamlit run app.py
```

## Structure

| Fichier | Rôle |
|---|---|
| `app.py` | Application Streamlit : chargement et filtrage des données, t-SNE, k-NN, les 5 pages |
| `build_artist_countries.py` | Enrichissement des nationalités des artistes via Wikidata (SPARQL) |
| `artist_countries.csv` | Correspondance artiste → pays générée par le script |
| `catalogue.parquet` | Catalogue filtré avec les coordonnées t-SNE |
| `.streamlit/config.toml` | Thème et taille de police |

## Stack

Python · Streamlit · pandas · NumPy · scikit-learn (StandardScaler, NearestNeighbors, t-SNE) ·
Plotly · Wikidata SPARQL · Spotify oEmbed. Prête pour un déploiement sur Streamlit Community Cloud.
