import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spotify Hit Studio",
    page_icon="🎧",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #0d1117 0%, #111827 55%, #0b0f17 100%);
            color: #f3f4f6;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(29, 185, 84, 0.18), rgba(56, 189, 248, 0.12));
            border: 1px solid rgba(29, 185, 84, 0.35);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            color: #cbd5e1;
            margin: 0;
            font-size: 0.98rem;
        }
        .result-hit {
            background: rgba(29, 185, 84, 0.15);
            border: 1px solid #1db954;
            border-radius: 14px;
            padding: 1rem 1.25rem;
        }
        .result-miss {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid #f59e0b;
            border-radius: 14px;
            padding: 1rem 1.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "spotify_pipeline.pkl"

GENRES = [
    "acoustic", "afrobeat", "alt-rock", "alternative", "ambient", "anime",
    "black-metal", "bluegrass", "blues", "brazil", "breakbeat", "british",
    "cantopop", "chicago-house", "children", "chill", "classical", "club",
    "comedy", "country", "dance", "dancehall", "death-metal", "deep-house",
    "detroit-techno", "disco", "disney", "drum-and-bass", "dub", "dubstep",
    "edm", "electro", "electronic", "emo", "folk", "forro", "french", "funk",
    "garage", "german", "gospel", "goth", "grindcore", "groove", "grunge",
    "guitar", "happy", "hard-rock", "hardcore", "hardstyle", "heavy-metal",
    "hip-hop", "holidays", "honky-tonk", "house", "idm", "indian", "indie",
    "indie-pop", "industrial", "iranian", "j-dance", "j-idol", "j-pop",
    "j-rock", "jazz", "k-pop", "kids", "latin", "latino", "malay", "mandopop",
    "metal", "metalcore", "minimal-techno", "mpb", "new-age", "opera",
    "pagode", "party", "piano", "pop", "pop-film", "power-pop", "progressive-house",
    "psych-rock", "punk", "punk-rock", "r-n-b", "reggae", "reggaeton",
    "rock", "rock-n-roll", "rockabilly", "romance", "sad", "salsa", "samba",
    "sertanejo", "show-tunes", "singer-songwriter", "ska", "sleep", "songwriter",
    "soul", "spanish", "study", "swedish", "synth-pop", "tango", "techno",
    "trance", "trip-hop", "turkish", "work-out", "world-music",
]

KEYS = {
    0: "C", 1: "C♯ / D♭", 2: "D", 3: "D♯ / E♭", 4: "E", 5: "F",
    6: "F♯ / G♭", 7: "G", 8: "G♯ / A♭", 9: "A", 10: "A♯ / B♭", 11: "B",
}

MODES = {1: "Major", 0: "Minor"}

PRESETS = {
    "Neon Pop Hit": {
        "danceability": 0.78, "energy": 0.82, "loudness": -5.2, "tempo": 124.0,
        "valence": 0.74, "duration_ms": 195000, "speechiness": 0.06,
        "acousticness": 0.08, "instrumentalness": 0.0, "liveness": 0.14,
        "explicit": False, "mode": 1, "track_genre": "pop", "key": 7,
        "time_signature": 4,
    },
    "Warm Acoustic Session": {
        "danceability": 0.52, "energy": 0.34, "loudness": -11.5, "tempo": 96.0,
        "valence": 0.41, "duration_ms": 225000, "speechiness": 0.04,
        "acousticness": 0.76, "instrumentalness": 0.12, "liveness": 0.11,
        "explicit": False, "mode": 1, "track_genre": "acoustic", "key": 0,
        "time_signature": 4,
    },
    "Late-Night EDM Drop": {
        "danceability": 0.75, "energy": 0.94, "loudness": -4.0, "tempo": 128.0,
        "valence": 0.55, "duration_ms": 240000, "speechiness": 0.07,
        "acousticness": 0.02, "instrumentalness": 0.35, "liveness": 0.22,
        "explicit": False, "mode": 0, "track_genre": "edm", "key": 1,
        "time_signature": 4,
    },
}


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


def apply_preset(preset_name: str):
    vals = PRESETS[preset_name]
    for k, v in vals.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["in_duration_sec"] = int(vals["duration_ms"] / 1000)


st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🎧 Spotify Track Popularity Studio</div>
        <div class="hero-sub">Explore how audio traits, acousticness, tempo, and genre shape the chance of hitting <strong>Popularity ≥ 50</strong>.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"Could not find `{MODEL_PATH}` in the current folder. "
        "Run your training script first so `spotify_pipeline.pkl` is saved next to `app.py`."
    )
    st.stop()

if "in_danceability" not in st.session_state:
    apply_preset("Neon Pop Hit")

with st.sidebar:
    st.markdown("### 🎛️ Vibe Presets")
    preset_choice = st.selectbox("Pick a starting sound", list(PRESETS.keys()))
    if st.button("Load Preset", use_container_width=True):
        apply_preset(preset_choice)
        st.rerun()

    st.divider()
    st.markdown("### 📊 Quick Model Card")
    m1, m2 = st.columns(2)
    m1.metric("Accuracy", "70.7%")
    m2.metric("Hit Recall", "77.0%")
    st.caption("Logistic Regression (`class_weight='balanced'`) predicting `popularity >= 50`.")

tab_single, tab_batch = st.tabs(["🎚️ Single Track Lab", "📂 Batch CSV Scorer"])

with tab_single:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### ✨ Feel & Sound")
        danceability = st.slider("Danceability", 0.0, 1.0, step=0.01, key="in_danceability")
        energy = st.slider("Energy", 0.0, 1.0, step=0.01, key="in_energy")
        valence = st.slider("Valence (Mood)", 0.0, 1.0, step=0.01, key="in_valence")
        acousticness = st.slider("Acousticness", 0.0, 1.0, step=0.01, key="in_acousticness")
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, step=0.01, key="in_instrumentalness")

    with c2:
        st.markdown("#### 🌊 Pace & Dynamics")
        loudness = st.slider("Loudness (dB)", -60.0, 5.0, step=0.1, key="in_loudness")
        tempo = st.slider("Tempo (BPM)", 40.0, 240.0, step=0.5, key="in_tempo")
        speechiness = st.slider("Speechiness", 0.0, 1.0, step=0.01, key="in_speechiness")
        liveness = st.slider("Liveness", 0.0, 1.0, step=0.01, key="in_liveness")
        duration_sec = st.slider("Duration (sec)", 15, 600, step=1, key="in_duration_sec")

    with c3:
        st.markdown("#### 🎼 Song Structure")
        track_genre = st.selectbox("Genre", GENRES, key="in_track_genre")
        key_val = st.selectbox(
            "Key",
            options=list(KEYS.keys()),
            format_func=lambda k: f"{k} · {KEYS[k]}",
            key="in_key",
        )
        mode_val = st.selectbox(
            "Scale Mode",
            options=list(MODES.keys()),
            format_func=lambda m: f"{MODES[m]} ({m})",
            key="in_mode",
        )
        time_signature = st.selectbox("Time Signature", [1, 3, 4, 5, 7], key="in_time_signature")
        explicit = st.toggle("Explicit Lyrics", key="in_explicit")

    st.markdown("#### Quick Audio Snapshot")
    snap_cols = st.columns(4)
    snap_cols[0].progress(danceability, text=f"Danceability: {danceability:.2f}")
    snap_cols[1].progress(energy, text=f"Energy: {energy:.2f}")
    snap_cols[2].progress(valence, text=f"Valence: {valence:.2f}")
    snap_cols[3].progress(acousticness, text=f"Acousticness: {acousticness:.2f}")

    input_df = pd.DataFrame([{
        "danceability": danceability,
        "energy": energy,
        "loudness": loudness,
        "tempo": tempo,
        "valence": valence,
        "duration_ms": int(duration_sec * 1000),
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "explicit": bool(explicit),
        "mode": int(mode_val),
        "track_genre": track_genre,
        "key": int(key_val),
        "time_signature": int(time_signature),
    }])

    if st.button("Predict Popularity", type="primary", use_container_width=True):
        pred = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        hit_prob = float(proba[1])

        left, right = st.columns([1.1, 1.9])
        with left:
            box_class = "result-hit" if pred == 1 else "result-miss"
            verdict = "Likely Popular (≥ 50)" if pred == 1 else "Below Popularity 50"
            st.markdown(
                f"""
                <div class="{box_class}">
                    <h4 style="margin:0 0 0.4rem 0;">{verdict}</h4>
                    <div style="font-size:1.6rem;font-weight:700;">{hit_prob * 100:.1f}% Hit Score</div>
                    <div style="color:#cbd5e1;font-size:0.9rem;">Non-hit score: {proba[0] * 100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.markdown("**Popularity Score Meter**")
            st.progress(min(max(hit_prob, 0.0), 1.0))
            st.caption(
                f"Genre: `{track_genre}` · Tempo: `{tempo:.0f} BPM` · Key: `{KEYS[key_val]} {MODES[mode_val]}`"
            )

with tab_batch:
    st.markdown("Upload a CSV with the 15 required feature columns to score multiple tracks at once.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        required_cols = [
            "danceability", "energy", "loudness", "tempo", "valence",
            "duration_ms", "speechiness", "acousticness", "instrumentalness",
            "liveness", "explicit", "mode", "track_genre", "key", "time_signature",
        ]
        missing = [c for c in required_cols if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            preds = model.predict(batch_df[required_cols])
            probs = model.predict_proba(batch_df[required_cols])[:, 1]
            out_df = batch_df.copy()
            out_df["hit_probability"] = probs.round(4)
            out_df["predicted_popular_ge_50"] = preds

            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="spotify_scored_tracks.csv",
                mime="text/csv",
            )