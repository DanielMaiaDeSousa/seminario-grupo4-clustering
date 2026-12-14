import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

# ==============================================================================
# 1. CARREGAMENTO DA BASE DE DADOS VIA PACOTE OFICIAL DO UCI (id=292)
# Link oficial: https://archive.ics.uci.edu/dataset/292/wholesale+customers
# ==============================================================================
wholesale_customers = fetch_ucirepo(id=292)

X_raw = wholesale_customers.data.features
y_raw = wholesale_customers.data.targets

# Junta features e targets em um único DataFrame e renomeia colunas para português
df = pd.concat([X_raw, y_raw], axis=1)

df = df.rename(columns={
    "Fresh": "Frescos",
    "Milk": "Laticinios",
    "Grocery": "Mercearia",
    "Frozen": "Congelados",
    "Detergents_Paper": "Detergentes_Papel",
    "Delicassen": "Delicatessen",
    "Channel": "Canal",
    "Region": "Regiao",
})

print("Dimensões da base:", df.shape)
print("Colunas disponíveis:", list(df.columns))
print("Valores ausentes por coluna:\n", df.isnull().sum(), "\n")
print(df.head(), "\n")

# ==============================================================================
# 2. PRÉ-PROCESSAMENTO
# Regra do Grupo 4: colunas categóricas/rótulos (Canal e Regiao) NÃO entram
# no treinamento do clustering; ficam guardadas para análise crítica final.
# ==============================================================================
colunas_gastos = [
    "Frescos",
    "Laticinios",
    "Mercearia",
    "Congelados",
    "Detergentes_Papel",
    "Delicatessen",
]
X = df[colunas_gastos].copy()

# Padronização (média 0, desvio padrão 1): essencial porque ambos usam distância
# euclidiana e os gastos possuem escalas e dispersões muito diferentes.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================================
# 3. ESCOLHA DO NÚMERO DE CLUSTERS (COTOVELO + SILHOUETTE)
# ==============================================================================
RANDOM_STATE = 42
ks = range(2, 8)
inercias = []
silhouettes_km = []
silhouettes_hc = []

for k in ks:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels_km = km.fit_predict(X_scaled)
    inercias.append(km.inertia_)
    silhouettes_km.append(silhouette_score(X_scaled, labels_km))

    hc = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
    labels_hc = hc.fit_predict(X_scaled)
    silhouettes_hc.append(silhouette_score(X_scaled, labels_hc))

resumo_k = pd.DataFrame({
    "k": list(ks),
    "Inercia_KMeans": np.round(inercias, 2),
    "Silhouette_KMeans": np.round(silhouettes_km, 4),
    "Silhouette_Hierarquico": np.round(silhouettes_hc, 4),
})
print("=== Comparação de Métricas por Número de Clusters (k) ===")
print(resumo_k.to_string(index=False), "\n")

# ==============================================================================
# 4. TREINAMENTO DOS DOIS MODELOS COM k = 3 (PARA DEMONSTRAÇÃO DIDÁTICA)
# ==============================================================================
K_ESCOLHIDO = 3

kmeans = KMeans(
    n_clusters=K_ESCOLHIDO, init="k-means++", n_init=10, random_state=RANDOM_STATE
)
df["Cluster_KMeans"] = kmeans.fit_predict(X_scaled)

hierarquico = AgglomerativeClustering(
    n_clusters=K_ESCOLHIDO, metric="euclidean", linkage="ward"
)
df["Cluster_Hierarquico"] = hierarquico.fit_predict(X_scaled)

print(
    f"Silhouette final (k={K_ESCOLHIDO}) -> "
    f"K-Means: {silhouette_score(X_scaled, df['Cluster_KMeans']):.4f} | "
    f"Hierárquico (Ward): {silhouette_score(X_scaled, df['Cluster_Hierarquico']):.4f}\n"
)

# ==============================================================================
# 5. PERFIL DOS CLUSTERS E ANÁLISE CRÍTICA COM VARIÁVEIS EXTERNAS (CANAL)
# ==============================================================================
print("=== Média de Gastos por Cluster — K-Means ===")
print(df.groupby("Cluster_KMeans")[colunas_gastos].mean().round(1), "\n")

print("=== Média de Gastos por Cluster — Agrupamento Hierárquico (Ward) ===")
print(df.groupby("Cluster_Hierarquico")[colunas_gastos].mean().round(1), "\n")

if "Canal" in df.columns:
    print("=== Cruzamento Crítico com 'Canal' (1 = Horeca, 2 = Varejo) ===")
    print("K-Means:\n", pd.crosstab(df["Cluster_KMeans"], df["Canal"]), "\n")
    print("Hierárquico:\n", pd.crosstab(df["Cluster_Hierarquico"], df["Canal"]), "\n")

# ==============================================================================
# 6. VISUALIZAÇÕES PARA OS SLIDES
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.subplots_adjust(wspace=0.25, hspace=0.38)

# Gráfico 1: Método do Cotovelo (K-Means)
axes[0, 0].plot(ks, inercias, marker="o", color="#1f77b4", linewidth=2)
axes[0, 0].set_title("Método do Cotovelo (Inércia — K-Means)", fontsize=12, pad=12)
axes[0, 0].set_xlabel("Número de Clusters (k)", fontsize=10, labelpad=8)
axes[0, 0].set_ylabel("Inércia (WCSS)", fontsize=10)
axes[0, 0].tick_params(axis="both", labelsize=9)
axes[0, 0].grid(True, alpha=0.3)

# Gráfico 2: Índice Silhouette (K-Means vs Hierárquico)
axes[0, 1].plot(ks, silhouettes_km, marker="o", linewidth=2, label="K-Means")
axes[0, 1].plot(
    ks, silhouettes_hc, marker="s", linewidth=2, label="Hierárquico (Ward)"
)
axes[0, 1].set_title("Índice Silhouette por k", fontsize=12, pad=12)
axes[0, 1].set_xlabel("Número de Clusters (k)", fontsize=10, labelpad=8)
axes[0, 1].set_ylabel("Silhouette Score", fontsize=10)
axes[0, 1].tick_params(axis="both", labelsize=9)
axes[0, 1].legend(fontsize=9)
axes[0, 1].grid(True, alpha=0.3)

# Gráfico 3: Dendrograma (truncado nos últimos 20 níveis para legibilidade)
Z = linkage(X_scaled, method="ward")
dendrogram(
    Z,
    truncate_mode="lastp",
    p=20,
    ax=axes[1, 0],
    leaf_rotation=60,
    leaf_font_size=8.5,
)
axes[1, 0].set_title(
    "Dendrograma — Hierárquico (Ward, últimos 20 merges)", fontsize=12, pad=12
)
axes[1, 0].set_xlabel("Clusters / Tamanho do grupo", fontsize=10, labelpad=8)
axes[1, 0].set_ylabel("Distância Euclidiana (Ward)", fontsize=10)
axes[1, 0].tick_params(axis="y", labelsize=9)

# Gráfico 4: Projeção PCA 2D comparando K-Means
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
scatter = axes[1, 1].scatter(
    X_pca[:, 0], X_pca[:, 1], c=df["Cluster_KMeans"], cmap="viridis", alpha=0.75
)
axes[1, 1].set_title(
    f"Projeção PCA 2D (K-Means, k={K_ESCOLHIDO}) — "
    f"Var. Explicada: {pca.explained_variance_ratio_.sum():.1%}",
    fontsize=12,
    pad=12,
)
axes[1, 1].set_xlabel("PC1", fontsize=10, labelpad=8)
axes[1, 1].set_ylabel("PC2", fontsize=10)
axes[1, 1].tick_params(axis="both", labelsize=9)
plt.colorbar(scatter, ax=axes[1, 1], label="Cluster K-Means")

plt.savefig("comparacao_wholesale_clustering.png", dpi=180, bbox_inches="tight")
plt.show()