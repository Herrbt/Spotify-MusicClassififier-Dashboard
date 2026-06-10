import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import base64

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


# =========================================================
# CORES DO PROJETO
# =========================================================
AZUL_PASTEL = "#B8D8F8"
ROSA_PASTEL = "#F4B6C2"
PRETO = "#1A1A1A"
CINZA_CLARO = "#D9D9D9"


# =========================================================
# CONFIGURAÇÃO DA PÁGINA
# =========================================================
st.set_page_config(
    page_title="Spotify Music Classifier",
    layout="wide",
    page_icon="🎵"
)


# =========================================================
# FUNÇÃO PARA CARREGAR IMAGEM EM BASE64
# =========================================================
def get_base64(file_path):
    try:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


# =========================================================
# FUNDO E ESTILO MINIMALISTA COM VIDRO FOSCO
# =========================================================
bin_str = get_base64("pink.jpg")

if not bin_str:
    st.warning("Imagem 'pink.jpg' não encontrada na pasta do projeto. O fundo ficará padrão.")

background_css = f"""
    background-image: url("data:image/jpg;base64,{bin_str}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
""" if bin_str else """
    background: #f5f5f5;
"""

st.markdown(f"""
<style>
/* Fundo principal */
.stApp {{
    {background_css}
}}

/* Texto geral */
html, body, .stApp {{
    color: {PRETO} !important;
    font-family: Arial, sans-serif;
}}

h1, h2, h3, h4, h5, h6, p, span, label, div {{
    color: {PRETO} !important;
}}

/* Blocos, containers e áreas principais */
[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"],
[data-testid="stMetric"],
[data-testid="stForm"],
[data-testid="stDataFrame"],
[data-testid="stTable"],
.stTabs {{
    background: rgba(255, 255, 255, 0.18) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 18px !important;
    padding: 14px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.10) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
}}

/* Abas */
.stTabs [data-baseweb="tab"] {{
    color: {PRETO} !important;
    font-weight: 600;
}}

/* Botões */
.stButton > button {{
    background: {ROSA_PASTEL} !important;
    color: {PRETO} !important;
    border-radius: 10px !important;
    border: none !important;
    padding: 0.5rem 1rem !important;
    font-weight: 600 !important;
}}

.stButton > button:hover {{
    background: {AZUL_PASTEL} !important;
    color: {PRETO} !important;
}}

/* Sliders */
div[data-baseweb="slider"] {{
    background: rgba(255, 255, 255, 0.18);
    border-radius: 12px;
    padding: 8px 12px;
    border: 1px solid rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}}

/* Tabelas */
table {{
    background: rgba(255, 255, 255, 0.18) !important;
    color: {PRETO} !important;
    border-radius: 14px !important;
}}

/* Gráficos */
.js-plotly-plot {{
    background: transparent !important;
}}

/* Container de gráfico e blocos internos */
[data-testid="stPlotlyChart"] {{
    background: rgba(255, 255, 255, 0.18) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 18px !important;
    padding: 12px !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.10) !important;
}}

/* Texto dos eixos e legendas dos gráficos */
text {{
    fill: {PRETO} !important;
}}
</style>
""", unsafe_allow_html=True)


# =========================================================
# CARREGAMENTO E TRATAMENTO DOS DADOS
# =========================================================
@st.cache_data
def carregar_e_tratar_dados():
    df = pd.read_csv("dataset.csv")

    # Remove colunas desnecessárias, se existirem
    if "track_id" in df.columns:
        df = df.drop(columns=["track_id"])
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Limpeza básica
    df = df.dropna().drop_duplicates()

    # Engenharia de atributos
    df["tipo_musica"] = np.where(df["energy"] >= 0.7, "Animada", "Calma")

    # Categorias para o cálculo de Bayes
    df["popularidade_cat"] = pd.cut(
        df["popularity"],
        bins=[0, 33, 66, 100],
        labels=["Baixa", "Media", "Alta"],
        include_lowest=True
    )

    df["valence_cat"] = pd.cut(
        df["valence"],
        bins=[0, 0.33, 0.66, 1],
        labels=["Baixo", "Medio", "Alto"],
        include_lowest=True
    )

    df["danceability_cat"] = pd.cut(
        df["danceability"],
        bins=[0, 0.33, 0.66, 1],
        labels=["Baixa", "Media", "Alta"],
        include_lowest=True
    )

    return df


df = carregar_e_tratar_dados()


# =========================================================
# TREINAMENTO DOS MODELOS
# =========================================================
@st.cache_resource
def treinar_modelos(df):
    X = df[["danceability", "valence", "popularity"]]
    y = df["tipo_musica"]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Árvore de decisão
    arvore = DecisionTreeClassifier(random_state=42)
    arvore.fit(X_treino, y_treino)
    acc_arvore = accuracy_score(y_teste, arvore.predict(X_teste))

    # KNN com padronização
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    knn.fit(X_treino, y_treino)
    acc_knn = accuracy_score(y_teste, knn.predict(X_teste))

    return arvore, knn, acc_arvore, acc_knn


arvore, knn, acc_arvore, acc_knn = treinar_modelos(df)


# =========================================================
# BAYES
# =========================================================
prioris = df["tipo_musica"].value_counts(normalize=True).to_dict()

v_pop = pd.crosstab(
    df["popularidade_cat"],
    df["tipo_musica"],
    normalize="columns"
).to_dict()

v_val = pd.crosstab(
    df["valence_cat"],
    df["tipo_musica"],
    normalize="columns"
).to_dict()

v_dance = pd.crosstab(
    df["danceability_cat"],
    df["tipo_musica"],
    normalize="columns"
).to_dict()


def pegar_prob(tabela, classe, categoria, eps=1e-9):
    """Busca probabilidade em tabelas do crosstab com segurança."""
    try:
        return tabela.get(classe, {}).get(categoria, eps)
    except Exception:
        return eps


# =========================================================
# TÍTULO
# =========================================================
st.markdown("""
<h1 style='text-align: center;'>
Classificação de músicas do Spotify
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<p style='text-align: center; font-size: 18px;'>
Análise exploratória e classificação de músicas com visual minimalista
</p>
""", unsafe_allow_html=True)


# =========================================================
# ABAS
# =========================================================
aba1, aba2 = st.tabs(["Análise dos Dados", "Classificação Probabilística"])


# =========================================================
# ABA 1 - EDA
# =========================================================
with aba1:
    st.subheader("Análise Exploratória de Dados")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Distribuição entre músicas calmas e animadas**")
        contagem_tipo = (
            df["tipo_musica"]
            .value_counts()
            .rename_axis("tipo_musica")
            .reset_index(name="quantidade")
        )

        fig1 = px.bar(
            contagem_tipo,
            x="tipo_musica",
            y="quantidade",
            color="tipo_musica",
            color_discrete_map={"Calma": AZUL_PASTEL, "Animada": ROSA_PASTEL},
        )
        fig1.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig1, use_container_width=True)
        st.caption("Distribuição da variável alvo criada a partir de `energy`.")

    with col2:
        st.markdown("**Distribuição da variável energy**")
        fig2 = px.histogram(
            df,
            x="energy",
            nbins=20,
            color_discrete_sequence=[AZUL_PASTEL]
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Mostra como os valores de energia se distribuem no dataset.")

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("**Relação entre danceability e valence**")
        amostra = df.sample(min(2000, len(df)), random_state=42)

        fig3 = px.scatter(
            amostra,
            x="danceability",
            y="valence",
            opacity=0.45,
            color_discrete_sequence=[ROSA_PASTEL]
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Visual simples para comparar positividade e capacidade de dança.")

with col4:
    st.markdown("**Ondas de Popularidade: Onde está o Sucesso?**")

    # Criando um gráfico de Violino (Densidade Suave)
    fig4 = px.violin(
        df,
        x="popularity",
        color="tipo_musica",
        box=True, # Adiciona o mini-boxplot dentro da onda
        points=False, # Esconde os pontos para o visual ficar limpo e focado na curva
        color_discrete_map={
            "Calma": "#B5E2FA", # AZUL_PASTEL
            "Animada": "#F3B0C3" # ROSA_PASTEL
        }
    )

    # Ajustando o layout para sobrepor as ondas e manter o fundo transparente
    fig4.update_layout(
        violinmode='overlay', # Faz as ondas azul e rosa se sobreporem
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Nível de Popularidade (0 a 100)", showgrid=False),
        yaxis=dict(title="Densidade", showgrid=False, zeroline=False, showticklabels=False), # Oculta os números do eixo Y para um visual mais limpo
        legend=dict(
            title="Estilo",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=20, r=20, t=40, b=20)
    )

    # Deixando a opacidade das ondas em 60%
    fig4.update_traces(opacity=0.6)

    st.plotly_chart(fig4, use_container_width=True)

    st.caption(
        "**Análise de Distribuição:** Este gráfico revela a concentração real de sucesso. As áreas mais largas indicam em qual faixa de popularidade cada tipo de música acumula mais faixas, complementado pelo boxplot interno."
    )


# =========================================================
# ABA 2 - BAYES E CLASSIFICAÇÃO
# =========================================================
with aba2:
    st.subheader("Classificação Probabilística")
    st.write("Ajuste os valores abaixo para prever o tipo de música.")

    col_in1, col_in2, col_in3 = st.columns(3)

    with col_in1:
        val_dance = st.slider("Danceability", 0.0, 1.0, 0.75, step=0.01)
        cat_dance = "Baixa" if val_dance <= 0.33 else "Media" if val_dance <= 0.66 else "Alta"
        st.caption(f"Categoria: **{cat_dance}**")

    with col_in2:
        val_valence = st.slider("Valence", 0.0, 1.0, 0.68, step=0.01)
        cat_val = "Baixo" if val_valence <= 0.33 else "Medio" if val_valence <= 0.66 else "Alto"
        st.caption(f"Categoria: **{cat_val}**")

    with col_in3:
        val_pop = st.slider("Popularity", 0, 100, 80, step=1)
        cat_pop = "Baixa" if val_pop <= 33 else "Media" if val_pop <= 66 else "Alta"
        st.caption(f"Categoria: **{cat_pop}**")

    st.markdown("---")

    # Bayes
    eps = 1e-9

    res_animada = (
        prioris.get("Animada", eps)
        * pegar_prob(v_pop, "Animada", cat_pop, eps)
        * pegar_prob(v_val, "Animada", cat_val, eps)
        * pegar_prob(v_dance, "Animada", cat_dance, eps)
    )

    res_calma = (
        prioris.get("Calma", eps)
        * pegar_prob(v_pop, "Calma", cat_pop, eps)
        * pegar_prob(v_val, "Calma", cat_val, eps)
        * pegar_prob(v_dance, "Calma", cat_dance, eps)
    )

    soma_prob = res_animada + res_calma

    if soma_prob > 0:
        bayes_animada = (res_animada / soma_prob) * 100
        bayes_calma = (res_calma / soma_prob) * 100
    else:
        bayes_animada, bayes_calma = 50.0, 50.0

    pred_bayes = "Animada" if bayes_animada > bayes_calma else "Calma"

    # Machine Learning
    dados_usuario = pd.DataFrame(
        [[val_dance, val_valence, val_pop]],
        columns=["danceability", "valence", "popularity"]
    )

    pred_arvore = arvore.predict(dados_usuario)[0]
    pred_knn = knn.predict(dados_usuario)[0]

    # Resultados
    st.markdown("### Resultados")

    r1, r2, r3 = st.columns(3)

    with r1:
        st.metric("Teorema de Bayes", pred_bayes)
        st.write(f"**Animada:** {bayes_animada:.2f}%")
        st.write(f"**Calma:** {bayes_calma:.2f}%")

    with r2:
        st.metric("Árvore de Decisão", pred_arvore)
        st.write(f"Acurácia: **{acc_arvore:.2%}**")

    with r3:
        st.metric("KNN", pred_knn)
        st.write(f"Acurácia: **{acc_knn:.2%}**")

    st.markdown("### Tabela comparativa")

    df_comp = pd.DataFrame({
        "Método": ["Teorema de Bayes", "Árvore de Decisão", "KNN"],
        "Predição": [pred_bayes, pred_arvore, pred_knn],
        "Tipo": [
            "Estatística probabilística",
            "Machine Learning",
            "Machine Learning"
        ]
    })

    st.dataframe(df_comp, use_container_width=True, hide_index=True)