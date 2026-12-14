# Seminário e Implementação — Aprendizado de Máquina (Grupo 4)

## Tema: K-Means vs. Agrupamento Hierárquico (Agrupamento Não Supervisionado)

Este repositório contém o código-fonte documentado, as visualizações e a documentação do experimento comparativo desenvolvido pelo **Grupo 4** para a disciplina de Inteligência Artificial / Aprendizado de Máquina.

O objetivo do projeto é comparar teoricamente e empiricamente dois algoritmos clássicos de **clustering (agrupamento não supervisionado)**:

* **K-Means:** particionamento direto e iterativo por centróides (com número de grupos $k$ pré-definido).

* **Agrupamento Hierárquico Aglomerativo:** construção de hierarquia de fusões (*bottom-up*) com critério de ligação (*Ward*) e corte em dendrograma.

## Base de Dados Utilizada (UCI Machine Learning Repository)

* **Nome da base:** Wholesale Customers Data Set (`id=292`)

* **Link direto no UCI:** https://archive.ics.uci.edu/dataset/292/wholesale+customers

* **Instâncias:** 440 clientes de um distribuidor atacadista

* **Valores ausentes:** Nenhum

* **Atributos utilizados no treinamento (6 variáveis contínuas de gastos anuais, renomeadas para português no script):**

  * `Frescos` (original: `Fresh` — produtos frescos)

  * `Laticinios` (original: `Milk` — laticínios)

  * `Mercearia` (original: `Grocery` — itens de mercearia)

  * `Congelados` (original: `Frozen` — produtos congelados)

  * `Detergentes_Papel` (original: `Detergents_Paper` — detergentes e produtos de papel)

  * `Delicatessen` (original: `Delicassen` — frios e delicatessen)

* **Atributos externos reservados apenas para análise crítica posterior:**

  * `Canal` (original: `Channel` — `1` = Horeca / Hotel-Restaurante-Café; `2` = Varejo)

  * `Regiao` (original: `Region` — região do cliente)

> **Rigor metodológico (Regra do Grupo 4):** conforme as diretrizes da atividade, as colunas categóricas/externas (`Canal` e `Regiao`) **não** foram utilizadas durante o treinamento dos algoritmos de agrupamento. Elas foram empregadas exclusivamente ao final do pipeline para interpretar criticamente os grupos encontrados.

## Estrutura do Projeto

```
seminario-grupo4-clustering/
├── comparacao_clustering_wholesale.py   # Pipeline completo (coleta, renomeação, pré-processamento, treino, métricas e gráficos)
├── comparacao_wholesale_clustering.png  # Painel visual com Cotovelo, Silhouette, Dendrograma e PCA 2D
└── README.md                            # Documentação do repositório e resumo dos resultados

```

## Como Executar o Projeto

### 1. Pré-requisitos

Certifique-se de ter o **Python 3.9+** instalado em sua máquina.

### 2. Clonar o repositório e acessar a pasta

```
git clone <URL_DO_SEU_REPOSITORIO>
cd seminario-grupo4-clustering

```

### 3. (Opcional) Criar e ativar um ambiente virtual

```
python -m venv .venv
# No Windows:
.venv\Scripts\activate
# No Linux/macOS:
source .venv/bin/activate

```

### 4. Instalar as dependências

```
pip install pandas numpy matplotlib scikit-learn scipy ucimlrepo

```

### 5. Executar o script principal

```
python comparacao_clustering_wholesale.py

```

Ao final da execução:

1. O terminal exibirá as dimensões da base, a tabela comparativa de métricas para $k \in \{2, \dots, 7\}$, o perfil médio de gastos por cluster (`Frescos`, `Laticinios`, `Mercearia`, `Congelados`, `Detergentes_Papel` e `Delicatessen`) para $k = 3$ e o cruzamento crítico com `Canal`.

2. Será gerada e salva a imagem `comparacao_wholesale_clustering.png` com os quatro gráficos comparativos.

## Pipeline Experimental e Rigor

* **Reprodutibilidade:** todas as etapas estocásticas (K-Means com `init="k-means++"` e PCA) utilizam semente fixa `random_state = 42`.

* **Pré-processamento:** renomeação das colunas para português e aplicação de `StandardScaler` (média $0$ e desvio padrão $1$) nas 6 variáveis de gastos. Como ambos os modelos dependem da distância euclidiana, a padronização evita que categorias com maior magnitude financeira dominem o cálculo de proximidade.

* **Métricas avaliadas:**

  * **Inércia (WCSS)** e **Método do Cotovelo** (K-Means);

  * **Índice Silhouette** (K-Means vs. Agrupamento Hierárquico com `linkage="ward"`);

  * **Dendrograma** (análise visual das fusões hierárquicas);

  * **Análise de perfil médio dos clusters** e projeção **PCA 2D**.

## Resumo dos Resultados e Veredito Técnico

1. **Método do Cotovelo e Projeção PCA 2D:**

   * A inércia do K-Means apresenta queda gradual entre $k = 2$ e $k = 7$, com inflexão suave na faixa de $k = 3$ a $k = 5$.

   * A projeção via PCA em 2 componentes explica **72,5%** da variância total dos dados e evidencia uma grande concentração de clientes de menor/médio porte ao lado de pontos extremos (*outliers*) com volume de compra muito elevado.

2. **Comparação pelo Índice Silhouette:**

   * **Agrupamento Hierárquico (Ward):** atinge Silhouette elevado em $k = 2$ **(\~0,80)** ao isolar perfis extremos da massa principal, mas cai acentuadamente em $k = 3$ **(\~0,26)** e permanece nessa faixa para valores maiores de $k$.

   * **K-Means:** mantém maior estabilidade nos valores intermediários (**\~0,55** em $k = 2$ e $k = 3$, e **\~0,35–0,38** para $k \ge 4$).

3. **Veredito Técnico:**

   * **K-Means** apresentou partição mais equilibrada a partir de $k = 3$, menor custo computacional e facilidade para atribuir novos clientes pela proximidade aos centróides.

   * **Agrupamento Hierárquico** destacou-se pela transparência estrutural do **dendrograma**, permitindo visualizar as alturas de fusão antes de definir o corte e evidenciando o impacto de clientes *outliers* na formação dos ramos.

## Entregáveis da Atividade

* \[x\] Apresentação de slides do seminário (Bloco 1 a Bloco 4)

* \[x\] Código-fonte documentado no GitHub com pipeline completo e `random_state` fixo

* \[x\] Link direto para a base oficial no UCI Machine Learning Repository