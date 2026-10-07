import hmac
import html
import json
import os
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import certifi
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="IA & Spotify - Live Demo", layout="wide")


# --- Code d'accès ---
# Le code est lu dans les secrets Streamlit (Settings > Secrets en ligne, .streamlit/secrets.toml en local) :
#   password = "mon-code"
# Sans code configuré, l'app est ouverte (pratique en local).
def access_code():
    try:
        return st.secrets.get("password")
    except Exception:
        return None


def check_access():
    code = access_code()
    if not code or st.session_state.get('access_ok'):
        return
    st.markdown("## 🔒 Accès réservé")
    entered = st.text_input("Code d'accès", type="password")
    if entered:
        if hmac.compare_digest(entered.strip(), str(code)):
            st.session_state['access_ok'] = True
            st.rerun()
        st.error("Code incorrect.")
    st.stop()


check_access()

# Dataset Kaggle "Spotify Tracks Dataset" (114 000 titres), dans le même dossier que ce script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "spotify-tracks-dataset-detailed.csv")
# Pays des artistes (absent du dataset Kaggle), généré via Wikidata par build_artist_countries.py
COUNTRIES_FILE = os.path.join(BASE_DIR, "artist_countries.csv")
# Catalogue filtré + coordonnées t-SNE, généré au premier lancement local : c'est le seul fichier
# de données publié en ligne (quelques centaines de Ko, démarrage instantané, pas de recalcul t-SNE)
CATALOG_FILE = os.path.join(BASE_DIR, "catalogue.parquet")
N_RECS = 6
# Poids de la nationalité dans le k-NN : écart ajouté entre un titre FR et un titre US,
# à comparer aux 8 métriques audio standardisées (écart-type 1 chacune).
# 1.0 = coup de pouce (un titre étranger très proche peut rester) ; >= 1.5 = quasi filtre
NATIONALITY_WEIGHT = 1.0

# --- Filtre "public lycéen" ---
# Genres grand public (pas de metal, hardcore, grindcore, goth, etc.)
ALLOWED_GENRES = [
    'pop', 'dance', 'hip-hop', 'r-n-b', 'french', 'rock', 'indie', 'indie-pop', 'alt-rock',
    'alternative', 'edm', 'electro', 'electronic', 'house', 'deep-house', 'progressive-house',
    'disco', 'funk', 'soul', 'reggae', 'reggaeton', 'latin', 'latino', 'k-pop', 'afrobeat',
    'dancehall', 'synth-pop', 'acoustic', 'singer-songwriter', 'chill', 'british', 'power-pop',
    'party', 'happy', 'disney', 'anime', 'rock-n-roll', 'spanish',
]
# Uniquement artistes français et américains ; popularité Spotify minimale (sur 100) par pays,
# plus basse pour la France car la popularité Spotify est mondiale
MIN_POPULARITY = {'France': 50, 'États-Unis': 60}
COUNTRY_FLAGS = {'France': '🇫🇷', 'États-Unis': '🇺🇸'}
# Groupes de metal classés "rock"/"alternative"/"french" par le dataset, donc non bloqués par les genres
EXCLUDED_ARTISTS = {
    'Gojira', 'Slipknot', 'Avenged Sevenfold', 'Metallica', 'Megadeth', 'Slayer', 'Pantera', 'Deftones',
    'TOOL', 'Marilyn Manson', 'Black Veil Brides', 'Bad Wolves', 'Breaking Benjamin', 'Alter Bridge', 'Skillet',
}

# Onglet "Les pièges de l'IA" : paires de titres très proches pour l'IA mais très différents pour un humain.
# Trouvées en cherchant, pour chaque titre, ses plus proches voisins d'un genre très différent.
# (artiste A, début du titre A, artiste B, début du titre B, ce qui saute aux oreilles d'un humain)
TRAPS = [
    ('Alonzo', 'TOUT VA BIEN', 'Kristen Bell', 'Love Is an Open Door',
     "Du rap français d'un côté, un duo de *La Reine des neiges* de l'autre. Les paroles, l'ambiance et le "
     "public n'ont rien à voir, mais le tempo, l'énergie et le côté dansant sont presque identiques."),
    ('Vegedream', 'Ramenez la coupe', 'Creedence Clearwater Revival', 'Have You Ever Seen The Rain',
     "Un chant de supporters pour la Coupe du monde 2018 contre une ballade rock américaine des années 70. "
     "Pour l'IA, ce sont presque des jumelles."),
    ('Indila', 'Tourner Dans Le Vide', 'Irene Cara', 'Flashdance',
     "Une chanson française mélancolique de 2014 contre un tube disco-pop des années 80 : "
     "ni la langue, ni l'époque, ni l'émotion ne comptent pour l'IA."),
    ('Desireless', 'Voyage voyage', 'R.E.M.', 'Losing My Religion',
     "Synth-pop française de 1986 contre rock américain de 1991 : des instruments et des voix très "
     "différents, mais des notes audio quasi identiques."),
    ('OneRepublic', "I Ain't Worried", 'Patrick Hernandez', 'Born to Be Alive',
     "Un tube de 2022 (bande originale de *Top Gun : Maverick*) contre un classique disco français de 1979. "
     "Plus de 40 ans d'écart, invisibles pour l'IA."),
    ('Eminem', 'Stan', 'Lil Nas X', 'THATS WHAT I WANT',
     "« Stan » raconte l'histoire sombre d'un fan obsessionnel ; la chanson de Lil Nas X est un tube pop-rock "
     "énergique. L'IA ne comprend pas les paroles, donc elle ne voit pas la différence d'histoire."),
    ('Polo & Pan', 'Nanã', 'Backstreet Boys', 'I Want It That Way',
     "Électro tropicale française contre boys band américain de 1999 : deux univers opposés, "
     "même empreinte sonore."),
]

GENRE_LABELS = {
    'hip-hop': 'Hip-hop', 'r-n-b': 'R&B', 'k-pop': 'K-pop', 'edm': 'EDM', 'alt-rock': 'Rock alternatif',
    'indie-pop': 'Indie pop', 'deep-house': 'Deep house', 'progressive-house': 'Progressive house',
    'synth-pop': 'Synth-pop', 'singer-songwriter': 'Auteur-compositeur', 'french': 'Français',
    'british': 'Britannique', 'spanish': 'Espagnol', 'latin': 'Latino', 'latino': 'Latino',
    'rock-n-roll': "Rock'n'roll", 'power-pop': 'Power pop',
}

# Les 8 "notes" que Spotify calcule pour chaque chanson : nom en français + explication simple
FEATURES = {
    'danceability': ("💃 Dansant", "À quel point on peut danser dessus : rythme régulier, beat bien marqué. 0 = impossible, 1 = irrésistible."),
    'energy': ("⚡ Énergie", "Intensité ressentie : rapide, fort, bruyant. 0 = très calme, 1 = explosif."),
    'acousticness': ("🎸 Acoustique", "Probabilité que ce soit joué avec de vrais instruments (guitare, piano) plutôt qu'avec de l'électronique."),
    'valence': ("😊 Joie", "Humeur de la chanson. 0 = triste ou sombre, 1 = joyeuse, euphorique."),
    'instrumentalness': ("🎹 Instrumental", "Probabilité qu'il n'y ait pas de voix du tout."),
    'speechiness': ("🗣️ Parlé", "Part de paroles parlées ou rappées plutôt que chantées."),
    'loudness': ("🔊 Volume", "Volume sonore moyen, en décibels (dB), mesuré par rapport au maximum qu'un fichier "
                 "numérique peut enregistrer (0 dB). C'est donc presque toujours **négatif** : -5 dB = très fort "
                 "(pop, rap, électro actuels), -15 dB = plus doux (acoustique, piano, vieux enregistrements)."),
    'tempo': ("🥁 Tempo", "Vitesse en battements par minute (BPM). 70 = lent, 120 = pas de marche rapide, 170 = très rapide."),
}
FEATURE_COLS = list(FEATURES)
LABEL = {f: FEATURES[f][0] for f in FEATURE_COLS}

# Curseurs du mode "Je crée mon son" : (min, max, pas, libellé gauche, libellé droit)
CREATE_SLIDERS = {
    'danceability': (0.0, 1.0, 0.05, "pas dansant", "très dansant"),
    'energy': (0.0, 1.0, 0.05, "calme", "explosif"),
    'acousticness': (0.0, 1.0, 0.05, "électronique", "acoustique"),
    'valence': (0.0, 1.0, 0.05, "triste", "joyeux"),
    'speechiness': (0.0, 0.5, 0.02, "chanté", "rappé / parlé"),
    'tempo': (60.0, 200.0, 5.0, "lent", "rapide"),
}

# CSS personnalisé pour l'amphi
st.markdown("""
    <style>
    .big-title { font-size: 2.5rem !important; font-weight: 800; text-align: center; color: #1DB954; }
    .subtitle { font-size: 1.2rem !important; text-align: center; margin-bottom: 15px; }
    .rec-card {
        background-color: #282828;
        border-left: 6px solid #00FFCC;
        padding: 12px 14px 10px 12px;
        margin-bottom: 4px;
        border-radius: 8px;
        color: white;
    }
    .rec-head { display: flex; gap: 14px; align-items: center; }
    .rec-cover {
        width: 112px; height: 112px; flex-shrink: 0; border-radius: 6px; object-fit: cover;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.5); background: #3E3E3E;
        display: flex; align-items: center; justify-content: center; font-size: 2rem;
    }
    .rec-info { min-width: 0; }
    .rec-artist { font-size: 1.2rem !important; font-weight: bold; color: #00FFCC; line-height: 1.25; }
    .rec-track { font-size: 1.02rem !important; font-weight: 600; color: #FFFFFF; line-height: 1.25; }
    .rec-genre { font-size: 0.85rem !important; color: #B3B3B3; }
    .rec-score { margin-top: 10px; font-size: 0.9rem; color: #B3B3B3; }
    .rec-score b { color: #FFFFFF; font-size: 1.05rem; }
    .rec-bar { height: 6px; background: #3E3E3E; border-radius: 3px; margin-top: 4px; overflow: hidden; }
    .rec-bar > div { height: 100%; border-radius: 3px; background: linear-gradient(90deg, #1DB954, #00FFCC); }
    /* Navigation du volet de gauche en gros, lisible depuis le fond de l'amphi */
    section[data-testid="stSidebar"] { min-width: 470px; }
    section[data-testid="stSidebar"] [role="radiogroup"] { gap: 10px; }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%; padding: 14px 16px; border-radius: 10px; background-color: #282828;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label p {
        font-size: 1.35rem !important; font-weight: 800; line-height: 1.3;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover p { color: #1DB954; }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background-color: #1DB954; }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #000000; }    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">🎧 IA & RECOMMANDATION MUSICALE</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Comment une IA peut-elle deviner la musique que tu vas aimer ?</p>', unsafe_allow_html=True)


@st.cache_data
def load_and_process_spotify_data():
    if os.path.exists(CATALOG_FILE):
        df = pd.read_parquet(CATALOG_FILE)
        scaler = StandardScaler()
        X = scaler.fit_transform(df[FEATURE_COLS])
        return df, X, scaler

    df = pd.read_csv(DATA_FILE).dropna(subset=['artists', 'track_name'])

    countries = pd.read_csv(COUNTRIES_FILE, keep_default_na=False).set_index('artist')['country']
    df['Pays'] = df['artists'].str.split(';').str[0].map(countries)

    # Filtre lycéens : genres grand public, artistes FR/US, titres populaires (mots crus autorisés)
    df = df[
        df['track_genre'].isin(ALLOWED_GENRES)
        & df['Pays'].isin(MIN_POPULARITY.keys())
        & (df['popularity'] >= df['Pays'].map(MIN_POPULARITY))
        & ~df['artists'].str.split(';').str[0].isin(EXCLUDED_ARTISTS)
    ].dropna(subset=FEATURE_COLS)

    # Un même titre apparaît dans plusieurs genres / albums : on garde une seule version
    df = df.sort_values('popularity', ascending=False).drop_duplicates('track_id')
    df['Artiste'] = df['artists'].str.split(';').str[0]
    title_key = df['track_name'].str.lower().str.replace(r"\s*[-(\[].*", "", regex=True).str.strip()
    df = df.loc[~pd.DataFrame({'a': df['Artiste'], 't': title_key}).duplicated()].reset_index(drop=True)

    df['Artistes'] = df['artists'].str.replace(';', ', ')
    df['Titre'] = df['track_name']
    df['Genre'] = df['track_genre'].map(GENRE_LABELS).fillna(df['track_genre'].str.capitalize())

    # Standardisation : tempo (BPM) et loudness (dB) ne doivent pas écraser les autres
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURE_COLS])

    # Projection t-SNE 2D (toujours sur l'audio seul, poids égaux)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    embeddings = tsne.fit_transform(X)

    df['x'] = embeddings[:, 0]
    df['y'] = embeddings[:, 1]
    df.to_parquet(CATALOG_FILE)
    return df, X, scaler


@st.cache_data(show_spinner=False)
def album_cover_url(track_id):
    # Pochette via l'API publique oEmbed de Spotify (sans compte) ; None si hors ligne
    url = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{track_id}"
    try:
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, timeout=4, context=ctx) as r:
            return json.load(r).get('thumbnail_url')
    except Exception:
        return None


def spotify_player(track_id, height=80):
    # Lecteur Spotify officiel (extrait de 30 s sans compte, titre complet si connecté)
    st.iframe(f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator", height=height)


def song_label(i):
    return f"{df.at[i, 'Titre']} — {df.at[i, 'Artistes']}"


# Chargement des données
try:
    with st.spinner("Calcul de la carte t-SNE (première exécution uniquement)..."):
        df, X, scaler = load_and_process_spotify_data()
except Exception as e:
    st.error(f"⚠️ Erreur lors du chargement de `{os.path.basename(DATA_FILE)}` dans {BASE_DIR} : {e}")
    st.stop()

# Rang en % de chaque titre sur chaque critère (ex. "plus dansant que 85 % des titres")
percentiles = df[FEATURE_COLS].rank(pct=True) * 100

# Artistes triés par nombre de titres (les plus représentés en haut de la liste)
all_artists = df['Artiste'].value_counts().index.tolist()

# =====================================================================
# ÉTAT DES RÉGLAGES
# Streamlit efface l'état d'un widget dès qu'il n'est plus affiché (changement de page) :
# on le ré-enregistre à chaque exécution pour que chaque page retrouve ses réglages.
# =====================================================================
MODES = ["🎤 À partir d'artistes que j'aime", "🎚️ Je crée mon son"]
DEFAULTS = {
    'mode': MODES[0],
    'artists': ['Billie Eilish'] if 'Billie Eilish' in all_artists else all_artists[:1],
    'nationality': False,
    'song_a': int(df.index[df['Titre'].str.startswith('Get Lucky')][0]) if df['Titre'].str.startswith('Get Lucky').any() else 0,
    'song_b': None,
    'color_by': LABEL['danceability'],
    'trap_choice': "Piège 1",
} | {f"w_{f}": 1.0 for f in FEATURE_COLS} | {
    f"create_{f}": float(np.clip(round(df[f].median() / step) * step, lo, hi))
    for f, (lo, hi, step, _, _) in CREATE_SLIDERS.items()
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
for k in list(DEFAULTS) + ['trap_probe']:
    if k in st.session_state:
        st.session_state[k] = st.session_state[k]


def reset_weights():
    for f in FEATURE_COLS:
        st.session_state[f"w_{f}"] = 1.0


# =====================================================================
# VOLET DE GAUCHE : navigation entre les étapes de la conférence
# =====================================================================
PAGES = ["Comment l'IA « entend » une chanson",
         "La carte de la musique",
         "Recommande-moi !",
         "Les pièges de l'IA",
         "Et dans la vraie vie ?"]
st.sidebar.markdown("## 🧭 Le parcours")
page = st.sidebar.radio("Étapes", PAGES, key='page', label_visibility='collapsed')

counts = df.drop_duplicates('Artiste')['Pays'].value_counts()
st.sidebar.divider()
st.sidebar.caption(f"Catalogue : {len(df):,} titres · {len(all_artists):,} artistes".replace(',', ' ') + " · "
                   + " · ".join(f"{flag} {counts.get(p, 0)}" for p, flag in COUNTRY_FLAGS.items()))


# =====================================================================
# MOTEUR DE RECOMMANDATION (k-NN)
# =====================================================================
def recommend(create_mode, selected_artists, custom_sound, weights, use_nationality):
    w = np.array([weights[f] for f in FEATURE_COLS])
    # Espace du k-NN : métriques audio standardisées x poids choisis (+ nationalité si activée)
    X_knn = X * w
    if use_nationality:
        X_knn = np.column_stack([X_knn, NATIONALITY_WEIGHT * (df['Pays'] == 'France').to_numpy()])

    rec_indices, similarity = [], {}
    user_profile = None
    is_selected = np.zeros(len(df), dtype=bool)
    is_candidate = np.ones(len(df), dtype=bool)

    if w.sum() == 0:
        pass  # tous les critères à 0 : l'IA n'a plus rien pour comparer
    elif create_mode:
        # Profil = le son décrit par les curseurs (critères sans curseur : valeur moyenne, poids 0 de toute façon)
        raw = pd.DataFrame([{f: custom_sound.get(f, df[f].mean()) for f in FEATURE_COLS}])
        user_profile = scaler.transform(raw) * w
    elif selected_artists:
        is_selected = df['Artiste'].isin(selected_artists).to_numpy()
        # Profil utilisateur = centroïde des titres choisis
        user_profile = X_knn[is_selected].mean(axis=0, keepdims=True)
        # k-NN uniquement sur les titres des AUTRES artistes -> on a toujours des recos
        is_candidate = ~df['artists'].str.split(';').apply(lambda a: any(x in selected_artists for x in a)).to_numpy()

    if user_profile is not None:
        candidate_idx = df.index[is_candidate]
        knn = NearestNeighbors(n_neighbors=min(50, len(candidate_idx)))
        knn.fit(X_knn[is_candidate])
        dist, neigh = knn.kneighbors(user_profile)

        # Score de ressemblance : 100 % = même son que ton profil,
        # 0 % = la chanson la plus éloignée de ton profil dans tout le catalogue
        max_dist = np.linalg.norm(X_knn[is_candidate] - user_profile, axis=1).max()

        # Un seul titre par artiste recommandé (le plus proche)
        seen = set()
        for pos, d in zip(neigh[0], dist[0]):
            idx = candidate_idx[pos]
            artist = df.at[idx, 'Artiste']
            if artist not in seen:
                seen.add(artist)
                rec_indices.append(idx)
                similarity[idx] = 100 * (1 - d / max_dist) if max_dist > 0 else 100.0
            if len(rec_indices) == N_RECS:
                break

    df_display = df.copy()
    df_display['Statut'] = 'Catalogue'
    df_display.loc[is_selected, 'Statut'] = 'Artistes choisis'
    df_display.loc[rec_indices, 'Statut'] = 'Recommandations IA'
    # Catalogue dessiné en premier, sélection et recos au-dessus
    df_display['_order'] = df_display['Statut'].map({'Catalogue': 0, 'Artistes choisis': 1, 'Recommandations IA': 2})
    df_display = df_display.sort_values('_order')
    return rec_indices, similarity, df_display, int(is_candidate.sum()), w.sum() == 0


MAP_AXES = dict(showgrid=False, zeroline=False, showticklabels=False, title='')
# Taille du texte des graphiques (en px, ne suit pas baseFontSize de .streamlit/config.toml)
PLOT_FONT = 19


def feature_bars(songs, key, height=620):
    # Barres des 8 notes (rang en % dans le catalogue) pour 1 ou 2 chansons
    fig_bars = go.Figure()
    for i, color in zip(songs, ['#1DB954', '#FF0055']):
        fig_bars.add_bar(
            y=[LABEL[f] for f in FEATURE_COLS], x=percentiles.loc[i, FEATURE_COLS], orientation='h',
            name=f"{df.at[i, 'Titre']} ({df.at[i, 'Artiste']})", marker_color=color,
            text=[f"{df.at[i, f]:.0f} BPM" if f == 'tempo' else f"{df.at[i, f]:.1f} dB" if f == 'loudness'
                  else f"{df.at[i, f]:.2f}" for f in FEATURE_COLS],
            textposition='outside',
            hovertemplate="%{y} : plus élevé que %{x:.0f} % des titres<extra></extra>",
        )
    fig_bars.update_layout(
        barmode='group', height=height, font=dict(size=PLOT_FONT), hoverlabel=dict(font_size=PLOT_FONT),
        xaxis=dict(title="Rang dans le catalogue (0 = le plus bas, 100 = le plus élevé)", range=[0, 115]),
        yaxis=dict(autorange='reversed'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_bars, width='stretch', key=key)


def find_song(artist, title_start):
    match = df.index[(df['Artiste'] == artist) & df['Titre'].str.startswith(title_start)]
    return match[0] if len(match) else None


def audio_similarity(i, j):
    # Même définition que le score des recommandations (poids égaux, audio seul) :
    # 100 % = même son, 0 % = la chanson du catalogue la plus éloignée de la chanson i
    return 100 * (1 - np.linalg.norm(X[i] - X[j]) / np.linalg.norm(X - X[i], axis=1).max())


def song_column(i):
    cover = album_cover_url(df.at[i, 'track_id'])
    cover_html = (f'<img class="rec-cover" src="{html.escape(cover)}" alt="">' if cover
                  else '<div class="rec-cover">🎵</div>')
    st.markdown(f"""
        <div class="rec-card">
            <div class="rec-head">
                {cover_html}
                <div class="rec-info">
                    <div class="rec-artist">{COUNTRY_FLAGS[df.at[i, 'Pays']]} {html.escape(df.at[i, 'Artistes'])}</div>
                    <div class="rec-track">« {html.escape(df.at[i, 'Titre'])} »</div>
                    <div class="rec-genre">Genre : {html.escape(df.at[i, 'Genre'])}</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    spotify_player(df.at[i, 'track_id'])


# =====================================================================
# PAGES : le parcours de la conférence (choisies dans le volet de gauche)
# =====================================================================
st.markdown(f"## {page}")

# --- Page 1 : une chanson = 8 notes -----------------------------------
if page == PAGES[0]:
    st.markdown("#### L'IA n'écoute pas la musique comme toi : pour elle, une chanson = **8 notes**")
    st.markdown("Spotify analyse le fichier audio et calcule pour chaque titre des mesures comme "
                "« à quel point c'est dansant » ou « à quel point c'est joyeux ». "
                "Choisis une chanson, puis compare-la à une autre.")

    options = df.index.tolist()
    c1, c2 = st.columns(2)
    with c1:
        song_a = st.selectbox("🎵 Chanson à analyser", options, format_func=song_label, key='song_a')
        spotify_player(df.at[song_a, 'track_id'])
    with c2:
        song_b = st.selectbox("🆚 Comparer avec (facultatif)", [None] + options, key='song_b',
                              format_func=lambda i: "— aucune —" if i is None else song_label(i))
        if song_b is not None:
            spotify_player(df.at[song_b, 'track_id'])

    feature_bars([song_a] + ([song_b] if song_b is not None else []), key="bars_tab1")

    with st.expander("📖 Que veut dire chaque note ?"):
        for f in FEATURE_COLS:
            st.markdown(f"**{LABEL[f]}** : {FEATURES[f][1]}")

    st.info("💡 **À retenir :** pour l'IA, deux chansons se ressemblent si leurs 8 notes se ressemblent. "
            "Elle ne comprend ni les paroles, ni la langue, ni la célébrité de l'artiste.")

# --- Page 2 : la carte t-SNE ------------------------------------------
elif page == PAGES[1]:
    st.markdown("#### Toutes les chansons du catalogue sur une seule carte")
    st.markdown("8 notes, c'est 8 dimensions : impossible à dessiner. L'algorithme **t-SNE** « écrase » ces "
                "8 dimensions en 2 en gardant les chansons qui se ressemblent **proches les unes des autres**. "
                "Choisis une couleur et observe : les zones de la carte correspondent à des « sons » différents.")

    color_choices = {"Genre": 'Genre', "Pays": 'Pays'} | {LABEL[f]: f for f in FEATURE_COLS}
    color_by = st.radio("Colorer la carte selon :", list(color_choices), horizontal=True, key='color_by')
    col = color_choices[color_by]
    fig_map = px.scatter(
        df, x='x', y='y', color=col, hover_name='Titre',
        hover_data={'Artistes': True, 'Genre': True, 'Pays': True, 'x': False, 'y': False},
        color_continuous_scale='Turbo', height=760,
        labels={f: LABEL[f] for f in FEATURE_COLS},
    )
    fig_map.update_traces(marker=dict(size=9, opacity=0.8))
    fig_map.update_layout(font=dict(size=PLOT_FONT), hoverlabel=dict(font_size=PLOT_FONT), xaxis=MAP_AXES, yaxis=MAP_AXES,
                          margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_map, width='stretch')

    with st.expander("🤓 Pourquoi les axes n'ont-ils pas de nom ?"):
        st.markdown("Les axes de la carte ne veulent rien dire en eux-mêmes (ce n'est ni « l'énergie » "
                    "ni « le tempo ») : seule compte la **distance** entre les points. "
                    "Deux points proches = deux chansons au son proche.")

# --- Page 3 : recommandations -----------------------------------------
elif page == PAGES[2]:
    # Réglages au-dessus de la carte : comment tu décris tes goûts + importance des critères
    with st.container(border=True):
        c_mode, c_main, c_opts = st.columns([1.3, 3, 1.3], gap='large')
        with c_mode:
            mode = st.radio("🎛️ Comment veux-tu trouver des chansons ?", MODES, key='mode')
        create_mode = mode == MODES[1]

        selected_artists, custom_sound, use_nationality = [], {}, False
        with c_main:
            if not create_mode:
                selected_artists = st.multiselect("🎤 Recherche 1 ou 2 artistes :", all_artists,
                                                  max_selections=2, key='artists')
            else:
                st.caption("Décris la chanson idéale, l'IA cherche celles qui s'en rapprochent le plus.")
                for c, (f, (lo, hi, step, left, right)) in zip(st.columns(3) * 2, CREATE_SLIDERS.items()):
                    with c:
                        custom_sound[f] = st.slider(f"{LABEL[f]} · {left} ↔ {right}", lo, hi, step=step,
                                                    key=f"create_{f}", help=FEATURES[f][1])

        with c_opts:
            if not create_mode:
                use_nationality = st.toggle(
                    "🌍 Tenir compte de la nationalité", key='nationality',
                    help="Ajoute la nationalité de l'artiste (🇫🇷/🇺🇸) au calcul de ressemblance. "
                         "La carte reste calculée sur le son seul."
                )
            weights = {}
            with st.popover("⚙️ Importance des critères", width='stretch'):
                st.caption("0 = l'IA ignore ce critère · 1 = normal · 3 = très important. "
                           "Change un poids et regarde les recommandations bouger !")
                for f in FEATURE_COLS:
                    if create_mode and f not in CREATE_SLIDERS:
                        weights[f] = 0.0  # pas de curseur pour ce critère dans le mode "Je crée mon son"
                        continue
                    weights[f] = st.slider(LABEL[f], 0.0, 3.0, step=0.5, key=f"w_{f}", help=FEATURES[f][1])
                if create_mode:
                    st.caption(f"{LABEL['instrumentalness']} et {LABEL['loudness']} sont ignorés dans ce mode.")
                st.button("↺ Remettre tous les poids à 1", on_click=reset_weights, width='stretch')
            changed = [LABEL[f] for f in weights if weights[f] != 1.0 and not (create_mode and f not in CREATE_SLIDERS)]
            if changed:
                st.caption("Poids modifiés : " + ", ".join(changed))

    rec_indices, similarity, df_display, n_compared, all_zero = recommend(
        create_mode, selected_artists, custom_sound, weights, use_nationality)

    col1, col2 = st.columns([1.9, 1.1])

    with col1:
        fig = px.scatter(
            df_display, x='x', y='y',
            color='Statut',
            hover_name='Titre',
            hover_data={'Artistes': True, 'Pays': True, 'Genre': True, 'x': False, 'y': False},
            color_discrete_map={
                'Catalogue': 'rgba(170, 170, 170, 0.25)',
                'Artistes choisis': '#FF0055',
                'Recommandations IA': '#00FFCC'
            },
            height=800
        )
        fig.update_traces(marker=dict(size=10, line=dict(width=0)))
        fig.update_traces(selector=dict(name='Artistes choisis'), marker=dict(size=15, line=dict(width=0.5, color='black')))
        fig.update_traces(selector=dict(name='Recommandations IA'), marker=dict(size=30, symbol='star', line=dict(width=1, color='black')))
        fig.update_layout(
            font=dict(size=PLOT_FONT), hoverlabel=dict(font_size=PLOT_FONT),
            legend=dict(font=dict(size=PLOT_FONT + 2), orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=''),
            xaxis=MAP_AXES, yaxis=MAP_AXES, margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig, width='stretch')

        with st.expander("🤓 Comment l'IA choisit-elle ? (algorithme k-NN)"):
            st.markdown(
                "1. **Ton profil** : l'IA fait la moyenne des 8 notes des chansons de tes artistes "
                "(ou prend directement le son que tu as décrit avec les curseurs).\n"
                "2. **Distance** : elle mesure l'écart entre ton profil et chacune des chansons du catalogue, "
                "note par note. Les poids que tu règles dans « ⚙️ Importance des critères » disent quelles notes comptent le plus.\n"
                "3. **Les k plus proches voisins** (*k-Nearest Neighbors*) : elle garde les chansons les plus "
                "proches, une seule par artiste.\n\n"
                "Les étoiles ne sont pas toujours collées sur la carte : la carte est calculée avec des poids égaux "
                "et sur le son seul, alors que l'IA utilise tes réglages."
            )

    with col2:
        st.markdown("### 🎯 RECOMMANDATIONS")
        if rec_indices:
            if create_mode:
                st.markdown("**Pour :** ton son sur mesure 🎚️")
            else:
                st.markdown(f"**Pour :** {' + '.join(selected_artists)}")

            # Pochettes récupérées en parallèle (mises en cache ensuite)
            with ThreadPoolExecutor(max_workers=N_RECS) as pool:
                covers = list(pool.map(album_cover_url, df.loc[rec_indices, 'track_id']))

            for (idx, row), cover in zip(df.loc[rec_indices].iterrows(), covers):
                cover_html = (f'<img class="rec-cover" src="{html.escape(cover)}" alt="">' if cover
                              else '<div class="rec-cover">🎵</div>')
                score = similarity[idx]
                st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-head">
                            {cover_html}
                            <div class="rec-info">
                                <div class="rec-artist">{COUNTRY_FLAGS[row['Pays']]} {html.escape(row['Artistes'])}</div>
                                <div class="rec-track">« {html.escape(row['Titre'])} »</div>
                                <div class="rec-genre">Genre : {html.escape(row['Genre'])}</div>
                            </div>
                        </div>
                        <div class="rec-score">🎯 <b>{score:.0f} %</b> de ressemblance
                            <div class="rec-bar"><div style="width: {score:.1f}%"></div></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                spotify_player(row['track_id'])

            active = [LABEL[f] for f in FEATURE_COLS if weights[f] > 0]
            st.info(f"💡 L'IA a comparé ton profil à {n_compared} chansons sur "
                    f"{len(active)} critères ({', '.join(active)})"
                    + (" **+ la nationalité de l'artiste**." if use_nationality else "."))
        elif all_zero:
            st.warning("Tous les critères sont à 0 : l'IA n'a plus rien pour comparer les chansons !")
        else:
            st.warning("Sélectionne au moins un artiste au-dessus de la carte !")

# --- Page 4 : les pièges de l'IA --------------------------------------
elif page == PAGES[3]:
    st.markdown("#### Pour l'IA, ces chansons sont presque jumelles. Et pour toi ?")
    st.markdown("Écoute les deux titres, puis vote dans ta tête : est-ce qu'ils se ressemblent vraiment ? "
                "Ensuite, révèle pourquoi l'IA s'est fait piéger.")

    traps = [(find_song(a1, t1), find_song(a2, t2), why) for a1, t1, a2, t2, why in TRAPS]
    traps = [t for t in traps if t[0] is not None and t[1] is not None]
    trap_num = st.segmented_control("Choisis un piège :", [f"Piège {k + 1}" for k in range(len(traps))],
                                    key="trap_choice") or "Piège 1"
    ia, ib, why = traps[int(trap_num.split()[-1]) - 1]

    ca, cmid, cb = st.columns([5, 2, 5])
    with ca:
        song_column(ia)
    with cmid:
        score = audio_similarity(ia, ib)
        st.markdown(f"""
            <div style="text-align:center; margin-top:30px;">
                <div style="font-size:0.95rem; color:#B3B3B3;">Selon l'IA</div>
                <div style="font-size:3rem; font-weight:800; color:#00FFCC; line-height:1.1;">{score:.0f} %</div>
                <div style="font-size:0.95rem; color:#B3B3B3;">de ressemblance</div>
                <div style="font-size:2rem; margin-top:10px;">🤔</div>
            </div>
        """, unsafe_allow_html=True)
    with cb:
        song_column(ib)

    with st.expander("🔍 Révéler : pourquoi l'IA se fait-elle piéger ?"):
        st.markdown(f"**Pour un humain :** {why}")
        st.markdown("**Pour l'IA :** regarde les barres, les 8 notes des deux chansons sont presque au même niveau. "
                    "C'est tout ce qu'elle voit.")
        feature_bars([ia, ib], key="bars_trap", height=560)

    st.divider()
    st.markdown("#### 🕵️ À toi de trouver un piège")
    st.markdown("Choisis n'importe quelle chanson : l'IA te montre les titres qu'elle trouve les plus proches "
                "**parmi des genres différents**. Est-ce que tu les aurais associés ?")
    st.session_state.setdefault('trap_probe', int(ia))
    probe = st.selectbox("🎵 Chanson de départ", df.index.tolist(), format_func=song_label, key="trap_probe")
    dists = np.linalg.norm(X - X[probe], axis=1)
    max_d = dists.max()
    others = df.index[(df['Genre'] != df.at[probe, 'Genre']) & (df['Artiste'] != df.at[probe, 'Artiste'])]
    closest = others[np.argsort(dists[others])][:3]
    for c, j in zip(st.columns(3), closest):
        with c:
            song_column(j)
            st.markdown(f"🎯 **{100 * (1 - dists[j] / max_d):.0f} %** de ressemblance · "
                        f"{df.at[probe, 'Genre']} → {df.at[j, 'Genre']}")

    st.info("💡 **À retenir :** une IA ne « comprend » que les données qu'on lui donne. Ici, elle ne connaît "
            "ni les paroles, ni la langue, ni l'époque, ni l'émotion d'une chanson : seulement 8 nombres. "
            "Choisir les bonnes données, c'est la moitié du travail quand on construit une IA.")

# --- Page 5 : et dans la vraie vie ? ----------------------------------
else:
    st.markdown("#### Notre démo est une version miniature. Que fait vraiment Spotify ?")
    st.markdown("Aujourd'hui, on a utilisé **une seule source d'information** : le son. Les vraies plateformes "
                "(Spotify, Deezer, YouTube, TikTok…) en combinent plusieurs, et c'est surtout ton comportement "
                "qui compte.")

    sources = [
        ("🎵", "Le son", "Ce qu'on a fait aujourd'hui : analyser l'audio de chaque titre (tempo, énergie…). "
         "Spotify a racheté en 2014 The Echo Nest, une entreprise spécialisée dans cette analyse.", True),
        ("👥", "Les autres utilisateurs", "« Les personnes qui écoutent ce que tu écoutes écoutent aussi… ». "
         "C'est le **filtrage collaboratif**, calculé sur des milliards de playlists. C'est la base de "
         "*Découvertes de la semaine*.", False),
        ("📝", "Les mots", "L'IA lit les titres de playlists, les articles et les paroles pour apprendre quels mots "
         "décrivent un artiste (« chill », « sport », « rap FR »…). C'est le **traitement du langage**.", False),
        ("📍", "Ton contexte", "L'heure, le jour, ton appareil, ce que tu passes au bout de quelques secondes "
         "ou écoutes en boucle. Le matin et le soir, on ne te propose pas la même chose.", False),
    ]
    for c, (icon, title, text, done) in zip(st.columns(4), sources):
        with c, st.container(border=True):
            st.markdown(f"<div style='font-size:2.2rem'>{icon}</div>", unsafe_allow_html=True)
            st.markdown(f"**{title}**" + ("  ✅ *(notre démo)*" if done else ""))
            st.markdown(text)

    st.markdown("#### 🔎 Ce que la plateforme sait de toi")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            "- tout ce que tu écoutes, **combien de temps**, et à quelle heure ;\n"
            "- les titres que tu **passes** et ceux que tu **mets en boucle** ;\n"
            "- tes recherches, tes playlists et tes likes ;\n"
            "- ton appareil et ta localisation approximative."
        )
    with c2:
        st.success("🇪🇺 Grâce au **RGPD**, tu as le droit de télécharger toutes les données qu'une plateforme a "
                   "sur toi. Sur Spotify : *Paramètres du compte → Confidentialité → Télécharger vos données*.")

    st.markdown("#### 💭 Les questions à se poser")
    q1, q2, q3 = st.columns(3)
    with q1, st.container(border=True):
        st.markdown("**🫧 La bulle de filtre**")
        st.markdown("Si l'IA te propose toujours ce qui ressemble à ce que tu aimes déjà, découvres-tu "
                    "encore des choses vraiment nouvelles ?")
    with q2, st.container(border=True):
        st.markdown("**💰 Qui décide ?**")
        st.markdown("Une plateforme veut surtout que tu restes le plus longtemps possible. Sur Spotify, le "
                    "*Discovery Mode* permet même à des artistes d'être plus recommandés en échange d'une "
                    "rémunération plus faible.")
    with q3, st.container(border=True):
        st.markdown("**⭐ Les riches deviennent plus riches**")
        st.markdown("Plus un titre est écouté, plus il est recommandé… et donc encore plus écouté. "
                    "Comment un artiste inconnu peut-il alors percer ?")

    st.markdown("#### 🚀 L'IA dans la musique aujourd'hui")
    st.markdown(
        "- **Recommander** : ce qu'on a vu aujourd'hui, et le *DJ* de Spotify (2023), qui commente ta playlist "
        "avec une voix générée par IA ;\n"
        "- **Séparer les sons** : en 2023, l'IA a permis d'isoler la voix de John Lennon sur une vieille cassette "
        "pour sortir le « dernier » titre des Beatles, *Now and Then* ;\n"
        "- **Créer** : des IA génératives savent composer une chanson entière (musique, voix, paroles) à partir "
        "d'une simple phrase, ce qui pose de nouvelles questions sur les droits d'auteur."
    )
    st.info("💡 **Le message à retenir :** une IA de recommandation n'est pas magique. Elle apprend à partir de "
            "données (le son, et surtout **tes** comportements) et elle optimise un objectif choisi par des "
            "humains. Savoir comment elle marche, c'est pouvoir garder la main sur ce qu'on écoute.")
