import streamlit as st
import pandas as pd
import joblib
from math import exp, factorial

st.set_page_config(
    page_title="Predicción Mundial ML",
    page_icon="⚽",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #020617 100%);
    color: #f8fafc;
}

.main-title {
    font-size: 46px;
    font-weight: 900;
    margin-bottom: 0;
}

.subtitle {
    color: #94a3b8;
    font-size: 17px;
    margin-bottom: 35px;
}

.prediction-box {
    background: linear-gradient(135deg, #16a34a, #22c55e);
    padding: 24px;
    border-radius: 22px;
    color: white;
    font-size: 22px;
    font-weight: 800;
    text-align: center;
    margin: 20px 0;
}

.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 16px;
    border: none;
    background: linear-gradient(135deg, #2563eb, #22c55e);
    color: white;
    font-size: 18px;
    font-weight: 800;
}

.stButton > button:hover {
    filter: brightness(1.1);
    color: white;
}

[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.85);
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(148, 163, 184, 0.18);
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

[data-testid="stMetricValue"] {
    color: #f8fafc;
    font-weight: 900;
}

hr {
    border: none;
    height: 1px;
    background: rgba(148, 163, 184, 0.25);
    margin: 40px 0;
}
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "points_last10", "wins_last10", "draws_last10", "losses_last10",
    "gf_avg_last10", "gc_avg_last10",
    "opp_points_last10", "opp_wins_last10", "opp_draws_last10",
    "opp_losses_last10", "opp_gf_avg_last10", "opp_gc_avg_last10",
    "points_diff_last10", "wins_diff_last10", "gf_avg_diff_last10", "gc_avg_diff_last10",
    "tournament_importance", "is_home", "neutral",
    "elo_team", "elo_opponent", "elo_diff",
    "fifa_rank_team", "fifa_rank_opponent", "fifa_rank_diff",
    "fifa_points_team", "fifa_points_opponent", "fifa_points_diff"
]

def poisson_prob(lam, goles):
    return (lam ** goles) * exp(-lam) / factorial(goles)

@st.cache_data
def cargar_dataset():
    return pd.read_csv("data/team_matches_features_v4.csv")

@st.cache_resource
def cargar_modelos():
    return (
        joblib.load("models/model_resultado.pkl"),
        joblib.load("models/model_gf.pkl"),
        joblib.load("models/model_gc.pkl")
    )

def construir_features(t, o):
    fila = {
        "points_last10": t["points_last10"],
        "wins_last10": t["wins_last10"],
        "draws_last10": t["draws_last10"],
        "losses_last10": t["losses_last10"],
        "gf_avg_last10": t["gf_avg_last10"],
        "gc_avg_last10": t["gc_avg_last10"],
        "opp_points_last10": o["points_last10"],
        "opp_wins_last10": o["wins_last10"],
        "opp_draws_last10": o["draws_last10"],
        "opp_losses_last10": o["losses_last10"],
        "opp_gf_avg_last10": o["gf_avg_last10"],
        "opp_gc_avg_last10": o["gc_avg_last10"],
        "tournament_importance": 5,
        "is_home": 0,
        "neutral": True,
        "elo_team": t["elo_team"],
        "elo_opponent": o["elo_team"],
        "fifa_rank_team": t["fifa_rank_team"],
        "fifa_rank_opponent": o["fifa_rank_team"],
        "fifa_points_team": t["fifa_points_team"],
        "fifa_points_opponent": o["fifa_points_team"],
    }

    fila["points_diff_last10"] = fila["points_last10"] - fila["opp_points_last10"]
    fila["wins_diff_last10"] = fila["wins_last10"] - fila["opp_wins_last10"]
    fila["gf_avg_diff_last10"] = fila["gf_avg_last10"] - fila["opp_gf_avg_last10"]
    fila["gc_avg_diff_last10"] = fila["gc_avg_last10"] - fila["opp_gc_avg_last10"]
    fila["elo_diff"] = fila["elo_team"] - fila["elo_opponent"]
    fila["fifa_rank_diff"] = fila["fifa_rank_team"] - fila["fifa_rank_opponent"]
    fila["fifa_points_diff"] = fila["fifa_points_team"] - fila["fifa_points_opponent"]

    return pd.DataFrame([fila])[FEATURES]

def calcular_poisson(lambda_team, lambda_opp):
    prob_gana = 0
    prob_empata = 0
    prob_pierde = 0
    marcadores = []

    for gf in range(8):
        for gc in range(8):
            prob = poisson_prob(lambda_team, gf) * poisson_prob(lambda_opp, gc)
            marcadores.append({"Marcador": f"{gf}-{gc}", "Probabilidad": prob * 100})

            if gf > gc:
                prob_gana += prob
            elif gf == gc:
                prob_empata += prob
            else:
                prob_pierde += prob

    marcadores = sorted(marcadores, key=lambda x: x["Probabilidad"], reverse=True)
    return prob_gana * 100, prob_empata * 100, prob_pierde * 100, marcadores

df = cargar_dataset()
model_resultado, model_gf, model_gc = cargar_modelos()
teams = sorted(df["team"].unique())

st.markdown('<h1 class="main-title">⚽ Predicción de Partidos con Machine Learning</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Simulador educativo basado en ranking FIFA, ELO, forma reciente, goles esperados y distribución de Poisson.</p>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    team = st.selectbox("Equipo", teams)

with col2:
    opponent = st.selectbox("Rival", teams)

if team == opponent:
    st.warning("Selecciona dos equipos distintos para generar la predicción.")
else:
    predecir = st.button("🚀 Predecir partido")

    if predecir:
        t = df[df["team"] == team].sort_values("date").iloc[-1]
        o = df[df["team"] == opponent].sort_values("date").iloc[-1]

        X = construir_features(t, o)

        lambda_team = max(0.05, model_gf.predict(X)[0])
        lambda_opp = max(0.05, model_gc.predict(X)[0])

        prob_gana, prob_empata, prob_pierde, marcadores = calcular_poisson(lambda_team, lambda_opp)

        clases = model_resultado.classes_
        probs_clf = dict(zip(clases, model_resultado.predict_proba(X)[0]))

        favorito = max(
            [
                (f"Gana {team}", prob_gana),
                ("Empate", prob_empata),
                (f"Gana {opponent}", prob_pierde)
            ],
            key=lambda x: x[1]
        )

        st.markdown(f"## {team} vs {opponent}")

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Goles esperados {team}", round(lambda_team, 2))
        c2.metric(f"Goles esperados {opponent}", round(lambda_opp, 2))
        c3.metric("Diferencia esperada", round(lambda_team - lambda_opp, 2))

        st.markdown(
            f'<div class="prediction-box">Predicción principal: {favorito[0]} — {favorito[1]:.2f}%</div>',
            unsafe_allow_html=True
        )

        st.markdown("### Modelo principal: Goles esperados + Poisson")

        p1, p2, p3 = st.columns(3)
        p1.metric(f"Gana {team}", f"{prob_gana:.2f}%")
        p2.metric("Empate", f"{prob_empata:.2f}%")
        p3.metric(f"Gana {opponent}", f"{prob_pierde:.2f}%")

        prob_df = pd.DataFrame({
            "Resultado": [f"Gana {team}", "Empate", f"Gana {opponent}"],
            "Probabilidad": [prob_gana, prob_empata, prob_pierde]
        })

        st.bar_chart(prob_df.set_index("Resultado"))

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## 🤖 Modelo secundario: Clasificador")

        q1, q2, q3 = st.columns(3)
        q1.metric(f"Gana {team}", f"{probs_clf.get('Gana', 0) * 100:.2f}%")
        q2.metric("Empate", f"{probs_clf.get('Empata', 0) * 100:.2f}%")
        q3.metric(f"Gana {opponent}", f"{probs_clf.get('Pierde', 0) * 100:.2f}%")

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## 🎯 Marcadores más probables")

        tabla = pd.DataFrame(marcadores[:10])
        tabla["Probabilidad"] = tabla["Probabilidad"].round(2).astype(str) + "%"

        st.dataframe(
            tabla,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## 📊 Datos utilizados")

        d1, d2 = st.columns(2)

        with d1:
            st.info(f"Último registro de **{team}**\n\n{t['date']}")

        with d2:
            st.info(f"Último registro de **{opponent}**\n\n{o['date']}")