import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Dati simulati
data = {
    'home_xG': [1.9, 2.3, 1.1, 1.7, 1.5],
    'away_xG': [1.2, 0.9, 1.4, 1.0, 1.3],
    'home_possession': [58, 62, 49, 55, 53],
    'away_possession': [42, 38, 51, 45, 47],
    'home_shots': [14, 16, 9, 12, 11],
    'away_shots': [8, 6, 10, 7, 9],
    'result': [1, 1, -1, 1, 0]
}
df = pd.DataFrame(data)

# Modello
features = ['home_xG', 'away_xG', 'home_possession', 'away_possession', 'home_shots', 'away_shots']
X = df[features]
y = df['result']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
model.fit(X_scaled, y)

# Interfaccia
st.set_page_config(page_title="BetMind Predictor", page_icon="⚽")
st.title("⚽ BetMind – Serie A Predictor")
st.markdown("Prevedi l'esito di una partita con dati pre-match.")

home_xG = st.slider("Expected Goals squadra di casa", 0.0, 3.0, 1.5, step=0.1)
away_xG = st.slider("Expected Goals squadra ospite", 0.0, 3.0, 1.2, step=0.1)
home_poss = st.slider("Possesso squadra di casa (%)", 30, 70, 55)
away_poss = 100 - home_poss
home_shots = st.slider("Tiri squadra di casa", 0, 20, 10)
away_shots = st.slider("Tiri squadra ospite", 0, 20, 8)

if st.button("Calcola probabilità"):
    input_data = pd.DataFrame([[home_xG, away_xG, home_poss, away_poss, home_shots, away_shots]], columns=features)
    input_scaled = scaler.transform(input_data)
    probs = model.predict_proba(input_scaled)[0]
    classes = model.classes_
    result = {
        '🏠 Vittoria Casa (1)': round(probs[list(classes).index(1)] * 100, 2),
        '⚖️ Pareggio (X)': round(probs[list(classes).index(0)] * 100, 2),
        '🚗 Vittoria Trasferta (2)': round(probs[list(classes).index(-1)] * 100, 2)
    }
    st.subheader("📊 Probabilità Esiti:")
    for esito, percentuale in result.items():
        st.write(f"{esito}: **{percentuale}%**")
