
"""Application Streamlit : conseiller de destinations (clustering × tool use).

Lancement : streamlit run app.py
Le modèle de clustering est chargé (jamais réentraîné) ; l'agent appelle les outils de src/outils.py.
"""

import json

import joblib
import pandas as pd
import streamlit as st

from src.agent import MODELE_LLM, SYSTEME, discuter
from src.outils import ARRONDIS, NOMS_MOIS

st.set_page_config(page_title="Conseiller de destinations", page_icon="🧭", layout="wide")
COULEURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324"]


@st.cache_resource  # chargé une seule fois au démarrage
def charger():
    modele = joblib.load("modeles/clustering.joblib")
    villes = pd.read_csv("modeles/villes_clusters.csv")
    mensuel = pd.read_csv("data/climat_mensuel.csv")
    experience = pd.read_csv("modeles/experience_clustering.csv")
    return modele, villes, mensuel, experience


modele, villes, mensuel, experience = charger()
villes["couleur"] = villes["groupe"].map(lambda g: COULEURS[g % len(COULEURS)])

with st.sidebar:
    st.header("Le modèle")
    st.write(f"**Clustering** : K-Means, k = {modele['kmeans'].n_clusters}, {len(villes)} villes")
    st.write(f"**Silhouette** : {modele['silhouette']}")
    st.write(f"**Variables** : {len(modele['variables'])} (4 mesures × 4 saisons), standardisées")
    st.write(f"**LLM** : `{MODELE_LLM}` (température demandée : 0)")
    st.caption("Climat = moyennes 2015-2024. Météo = prévisions Open-Meteo (7 jours max). "
               "Weather data by Open-Meteo.com (CC BY 4.0).")

st.title("🧭 Conseiller de destinations")
onglet_conseil, onglet_groupes, onglet_exp = st.tabs(["💬 Conseiller", "🗺️ Les groupes de climat", "🧪 Expérience clustering"])

# --- Onglet 1 : l'agent (tool use) ---
with onglet_conseil:
    st.caption("Exemples : « Je veux du soleil en avril sans avoir trop chaud, où aller ? » · "
               "« Quelles villes ont un climat proche de Nantes ? » · « Il fera beau ce week-end à Nice ? »")
    if "conversation" not in st.session_state:
        st.session_state.conversation = [{"role": "system", "content": SYSTEME}]
        st.session_state.affichage = []   # (rôle, texte, journal des outils)
    if st.button("Nouvelle conversation"):
        st.session_state.conversation = [{"role": "system", "content": SYSTEME}]
        st.session_state.affichage = []

    for role, texte, journal in st.session_state.affichage:
        with st.chat_message(role):
            st.markdown(texte)
            if journal:
                with st.expander(f"🔧 Outils appelés ({len(journal)})"):
                    for j in journal:
                        st.markdown(f"**{j['outil']}** `{j['arguments']}`")
                        st.code(j["resultat"][:1500], language="json")

    if question := st.chat_input("Où voulez-vous partir ?"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("L'agent réfléchit et appelle ses outils…"):
                    reponse, journal = discuter(st.session_state.conversation, question)
            except RuntimeError as erreur:
                reponse, journal = f"⚠️ {erreur}", []
            st.markdown(reponse)
            if journal:
                with st.expander(f"🔧 Outils appelés ({len(journal)})"):
                    for j in journal:
                        st.markdown(f"**{j['outil']}** `{j['arguments']}`")
                        st.code(j["resultat"][:1500], language="json")
        st.session_state.affichage += [("user", question, []), ("assistant", reponse, journal)]

# --- Onglet 2 : le clustering ---
with onglet_groupes:
    gauche, droite = st.columns([3, 2])
    with gauche:
        st.subheader("Carte des groupes")
        st.caption("Le K-Means n'a jamais vu la latitude ni la longitude : seulement le climat.")
        st.map(villes, latitude="latitude", longitude="longitude", color="couleur", size=12000)
    with droite:
        st.subheader("Les groupes")
        for (g, nom), sous in villes.groupby(["groupe", "nom_groupe"]):
            st.markdown(f"<span style='color:{COULEURS[g % len(COULEURS)]}'>●</span> **{g} — {nom}** "
                        f"({len(sous)} villes) : {', '.join(sous['ville'])}", unsafe_allow_html=True)

    mois = st.select_slider("Mois", options=list(range(1, 13)), value=7, format_func=lambda m: NOMS_MOIS[m - 1])
    du_mois = mensuel[mensuel["mois"] == mois].merge(villes[["ville", "groupe", "nom_groupe"]], on="ville")
    st.subheader(f"Climat moyen de chaque groupe en {NOMS_MOIS[mois - 1]} (2015-2024)")
    st.dataframe(du_mois.groupby(["groupe", "nom_groupe"])[["t_max", "t_min", "pluie_mm", "part_jours_pluie", "soleil_h"]]
                 .mean().round(ARRONDIS), width="stretch")

    st.subheader("Projection ACP")
    st.caption(f"Les 16 variables projetées sur 2 axes ({modele['variance_acp']:.0%} de la variance conservée) : "
               "uniquement pour visualiser.")
    st.scatter_chart(villes, x="pc1", y="pc2", color="nom_groupe")
    with st.expander("Villes et silhouette (proche de 0 = ville « frontière » entre deux groupes)"):
        st.dataframe(villes[["ville", "groupe", "nom_groupe", "silhouette"]].sort_values("silhouette"),
                     width="stretch", hide_index=True)

# --- Onglet 3 : l'expérience de clustering ---
with onglet_exp:
    st.subheader("Choisir k : coude et silhouette")
    col1, col2 = st.columns(2)
    col1.line_chart(experience, x="k", y="inertie")
    col2.line_chart(experience, x="k", y=["silhouette_saisons_16_var", "silhouette_annuel_4_var"])
    st.dataframe(experience, width="stretch", hide_index=True)
    st.caption("L'expérience sur l'agent (choix des outils) est dans notebooks/02_eval_agent.ipynb et le README.")
    try:
        with open("modeles/evaluation_agent.json", encoding="utf-8") as f:
            st.subheader("Expérience agent : taux de bon premier outil")
            st.json(json.load(f))
    except FileNotFoundError:
        pass
