# Análise da NBA — Laboratório de Ciência de Dados

**Grupo 1 | Projetos 1, 2 e 3 — Análise de Dados da NBA**

## 1. Apresentação

O **Projeto 1** foi desenvolvido para a disciplina de **Laboratório de Ciência de Dados**, com o objetivo de realizar uma análise exploratória e estatística das equipes **Los Angeles Lakers** e **Denver Nuggets**, utilizando o conjunto de dados `stats_times_regular_final.csv`.

A aplicação consiste em um dashboard web interativo, desenvolvido em Python com Flask. O Projeto 1 explora estatísticas de Lakers e Nuggets; o Projeto 2 compara agrupamentos; e o Projeto 3 ordena variáveis associadas a um alvo escolhido. O sistema também apresenta qualidade dos dados, valores atípicos (*outliers*), gráficos e interpretações.

As análises são realizadas por equipe e por variável, preservando as observações originais.

A navegação reúne três páginas: **Projeto 1** (`/`), com as nove seções da análise exploratória; **Projeto 2** (`/projeto-2`), com agrupamentos; e **Projeto 3** (`/projeto-3`), com seleção de variáveis.

Após instalar `requirements.txt`, o comando único de execução continua sendo `python app.py`. Acesse **http://127.0.0.1:5000**. A execução local é a alternativa de entrega prevista no enunciado; os gráficos usam Plotly via CDN e precisam de internet. Não é necessário um relatório separado.

### Mapa das páginas

| Página | Rota | Conteúdo |
|---|---|---|
| Projeto 1 | `/` | Análise exploratória, estatísticas e outliers de Lakers e Nuggets |
| Projeto 2 | `/projeto-2` | Agrupamentos, comparação dos algoritmos e perfis das equipes |
| Projeto 3 | `/projeto-3` | Seleção de variáveis por equipe e alvo |

## 2. Objetivos do Projeto 1

- Explorar a estrutura, os tipos e a qualidade dos dados.
- Calcular medidas de tendência central, dispersão e assimetria.
- Visualizar a distribuição das estatísticas por meio de gráficos interativos.
- Identificar valores atípicos utilizando diferentes métodos estatísticos e algoritmos de detecção de anomalias.
- Comparar a concordância entre os métodos de detecção.
- Interpretar criticamente os resultados encontrados.
- Elaborar uma síntese estatística comparativa entre Lakers e Nuggets.

## 3. Base de dados

**Arquivo:** `data/stats_times_regular_final.csv`

**Unidade de análise:** uma observação corresponde às estatísticas de uma equipe em um jogo.

O conjunto original é preservado. A exploração descritiva do Projeto 1 mantém o recorte de Lakers e Nuggets; os agrupamentos do Projeto 2 permitem analisar esse recorte, todas as partidas ou os perfis médios de todas as equipes; o Projeto 3 permite selecionar a equipe e a variável alvo.

### Variáveis analisadas

| Variável | Descrição |
|---|---|
| PTS | Pontos marcados |
| REB | Rebotes totais |
| AST | Assistências |
| STL | Roubos de bola |
| BLK | Bloqueios |
| PF | Faltas pessoais |
| FG3M | Cestas de três pontos convertidas |

### Preparação dos dados

O processamento é realizado em `analytics.py` e inclui:

- Filtragem dos registros das equipes selecionadas.
- Conversão de `GAME_DATE` para formato de data.
- Conversão explícita das variáveis estatísticas para valores numéricos.
- Renomeação de colunas para facilitar o processamento, incluindo `Game_ID` para `id_jogo`, `TEAM_NAME` para `time` e `GAME_DATE` para `data_jogo`.
- Identificação de valores ausentes, duplicatas e inconsistências.

Os valores atípicos não são removidos automaticamente, pois podem representar desempenhos esportivos legítimos.

## 4. Funcionalidades do dashboard

Esta seção descreve as funcionalidades do **Projeto 1**. Os Projetos 2 e 3 têm seções próprias abaixo.

### 4.1. Visão geral e qualidade dos dados

Apresenta informações sobre a estrutura do conjunto de dados, dicionário de variáveis, tipos, valores ausentes, duplicatas, registros das equipes e possíveis inconsistências.

### 4.2. Estatística descritiva

Para cada equipe e variável, são calculadas medidas como:

- Média, mediana e moda.
- Mínimo, máximo e amplitude.
- Variância e desvio padrão amostral.
- Primeiro e terceiro quartis.
- Amplitude interquartil (IQR).
- Coeficiente de variação (CV).
- Assimetria ajustada.
- Limites para identificação de outliers pela regra de Tukey.

### 4.3. Visualizações

O dashboard apresenta gráficos interativos com Plotly, incluindo distribuições, histogramas com estimativa de densidade por kernel (KDE), boxplots e visualizações comparativas.

Uma tabela complementar ao boxplot apresenta as principais medidas estatísticas, incluindo quartis, limites, média, mediana, moda e extremos.

### 4.4. Detecção de outliers

São utilizados sete métodos:

| Método | Critério utilizado |
|---|---|
| Z-score | Valores com \|z\| superior a 3 |
| IQR | Valores fora dos limites de 1,5 × IQR |
| Grubbs | Teste de um extremo, com α = 0,05 |
| ECOD empírico | Pontuação univariada baseada nas caudas da distribuição |
| K-NN | Observações com maiores distâncias aos vizinhos |
| DBSCAN | Observações classificadas como ruído |
| LOF | Observações com densidade local discrepante |

Os métodos possuem pressupostos e parâmetros distintos. Portanto, diferenças entre seus resultados são esperadas.

### 4.5. Concordância entre detectores

A seção de concordância identifica os jogos sinalizados por diferentes métodos e informa quantos detectores classificaram cada observação como atípica.

O objetivo é investigar a consistência das sinalizações, sem assumir que a concordância representa necessariamente uma classificação correta.

### 4.6. Interpretação crítica dos detectores

A interpretação é atualizada conforme a equipe e a variável selecionadas.

A seção apresenta as quantidades de outliers identificadas por método, os três pares de detectores com maior índice de Jaccard e uma interpretação contextualizada dos resultados.

O índice de Jaccard mede a sobreposição entre conjuntos de observações sinalizadas. Ele não representa acurácia, pois não há rótulos de referência para avaliação supervisionada.

### 4.7. Síntese estatística integrada

A seção de síntese final compara Lakers e Nuggets nas sete variáveis analisadas.

São apresentados indicadores de tendência central, dispersão, variabilidade relativa, assimetria e outliers, acompanhados de interpretações comparativas.

As diferenças observadas são **descritivas** e não devem ser interpretadas automaticamente como estatisticamente significativas.

## Projeto 2 — Agrupamentos e perfis

A página `/projeto-2` é dedicada à avaliação dos agrupamentos. Ela apresenta perfis, gráficos, interpretações, comparação e fundamentos de K-Means, Hierarchical Clustering (Ward), DBSCAN, GMM e Spectral Clustering nas sete variáveis originais. Os escopos incluem partidas de Lakers e Nuggets, partidas de todas as equipes e perfis médios por equipe, sempre usando o mesmo CSV. Há seleção de K = 2, 3 e 4 (ou eps/min_samples no DBSCAN), silhueta e justificativa das configurações.

Para avaliar apenas o Projeto 2, abra **http://127.0.0.1:5000/projeto-2** ou clique em **Projeto 2** no topo do sistema. A página reúne as três partes do enunciado e permite voltar ao Projeto 1 pelo mesmo menu.

## Projeto 3 — seleção de variáveis

A terceira entrega está integrada como página e módulo próprios, acessível em **/projeto-3** pelo menu superior. Ela preserva as páginas dos Projetos 1 e 2 e oferece seleção interativa de time e alvo (PTS, REB, AST, STL, BLK, PF ou FG3M).

Para cada combinação, a página apresenta rankings individuais Top 3, Top 5 e Top 10 de Pearson, Spearman, teste de significância em regressão OLS múltipla, VIF, informação mútua, importância de Random Forest e LASSO, além do ranking híbrido. O usuário escolhe o método e a quantidade de posições; também escolhe quais métodos entram no híbrido. A tabela mostra o critério e os resultados, e os gráficos comparam posição individual, concordância no Top 5, todos os métodos e estabilidade temporal.

Os diagnósticos incluem pares redundantes (correlação absoluta ≥ 0,90), VIF, baixa variabilidade, ausências, outliers de Tukey, assimetria, escalas originais e estabilidade indicativa do ranking de Pearson entre metades cronológicas. IDs, datas, nomes, resultados e acumulados de temporada não entram como candidatos. Quando PTS é o alvo, FGM, FG3M e FTM são removidas por identidade aritmética; quando REB é o alvo, OREB e DREB são removidas pela mesma razão. Estatísticas restantes são resultados finais do mesmo jogo: a análise é associativa e exploratória, e não comprova previsão pré-jogo. Ausências nos candidatos são imputadas pela mediana do time e contabilizadas; alvos ausentes são excluídos da amostra.

### Módulos e endpoints

- `feature_selection.py`: técnicas, critérios de ranking, diagnósticos e ressalvas; não depende do Flask.
- `feature_selection_web.py`: blueprint e endpoints específicos do Projeto 3.
- `templates/project_three.html`: interface, rankings, tabelas, gráficos e interpretação.
- `app.py`: registra o blueprint mantendo as rotas existentes.

| Método | Endpoint | Finalidade |
|---|---|---|
| GET | `/projeto-3` | Página de seleção de variáveis |
| GET | `/api/feature-selection/options` | Times e alvos disponíveis |
| GET | `/api/feature-selection?team=Denver%20Nuggets&target=PTS` | Rankings, critérios e diagnósticos |

O endpoint de análise entrega `rankings` completos e `top` com as posições 3, 5 e 10 para cada método. O parâmetro opcional `hybrid_methods` recebe uma lista separada por vírgulas, por exemplo `pearson,lasso,random_forest`; sem ele, todos os sete métodos compõem o híbrido. O híbrido usa a média das posições (Borda), com peso igual para cada método selecionado; o VIF funciona como penalidade de redundância. Correlações e p-values são bivariados, enquanto o método Significância testa os coeficientes de uma regressão OLS múltipla. O p-value de 5% é exploratório e não tem correção por testes múltiplos. Random Forest usa importância por redução de impureza; LASSO usa atributos padronizados e validação cruzada para escolher alpha.

A análise seleciona variáveis originais. PCA não é aplicada porque transforma essas variáveis em componentes e constitui redução de dimensionalidade, não seleção direta das variáveis.

### Limitações da interpretação

O CSV contém estatísticas pós-jogo e uma temporada parcial: cobre 21/10/2025 a 29/03/2026, com 2.238 registros de equipe-jogo; para 30 equipes e 82 jogos, seriam 2.460 registros. Correlações, informação mútua, importâncias e coeficientes não indicam causalidade nem desempenho fora da amostra. Outliers, assimetria e variáveis de baixa variabilidade são sinalizados, mas não removidos automaticamente. Uma avaliação de previsão exige atributos disponíveis antes do jogo, separação temporal entre treino e teste e nova validação.

## 5. Tecnologias utilizadas

- **Python:** linguagem de programação.
- **Flask:** servidor web e API.
- **Pandas:** leitura, filtragem e manipulação dos dados.
- **NumPy:** operações numéricas.
- **SciPy:** cálculos estatísticos e KDE.
- **Scikit-learn:** K-NN, DBSCAN, LOF e padronização.
- **Plotly:** gráficos interativos.
- **HTML, CSS e JavaScript:** interface web.
- **unittest:** testes automatizados.

As dependências Python estão especificadas em `requirements.txt`.

## 6. Instalação e execução

### 6.1. Requisitos

- Python 3.10 ou superior, com dependências compatíveis.
- Gerenciador de pacotes `pip`.
- Navegador web.
- Acesso à internet para carregar os gráficos Plotly via CDN.

### 6.2. Linux / Ubuntu

Clone o repositório ou acesse a pasta do projeto.

Crie um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

Execute a aplicação:

```bash
python app.py
```

Acesse no navegador:

**http://127.0.0.1:5000**

Para interromper o servidor, pressione `Ctrl+C` no terminal.

### 6.3. Windows

Crie o ambiente virtual:

```powershell
python -m venv .venv
```

Ative-o no PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instale as dependências e execute:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Acesse **http://127.0.0.1:5000**.

## 7. Estrutura do projeto

```text
projetoCD1/
├── app.py
├── analytics.py
├── clustering.py
├── data_quality.py
├── feature_selection.py
├── feature_selection_web.py
├── outlier_interpretation.py
├── statistical_synthesis.py
├── requirements.txt
├── README.md
├── data/
│   └── stats_times_regular_final.csv
├── templates/
│   ├── index.html
│   ├── clustering.html
│   ├── navigation.html
│   └── project_three.html
└── tests/
    └── testes automatizados dos projetos
```

**Arquivos principais:**

- `app.py`: inicializa o Flask, carrega os dados e registra as rotas e blueprints.
- `analytics.py`: preparação dos dados, estatística descritiva e detecção de outliers do Projeto 1.
- `clustering.py`: preparação, execução e comparação dos algoritmos do Projeto 2.
- `feature_selection.py`: métodos de seleção, rankings e diagnósticos do Projeto 3, sem dependência do Flask.
- `feature_selection_web.py`: blueprint e endpoints específicos do Projeto 3.
- `templates/index.html`: páginas dos Projetos 1 e 2.
- `templates/project_three.html`: interface do Projeto 3.
- `templates/navigation.html`: navegação compartilhada entre os três projetos.
- `data/`: conjunto de dados original.
- `tests/`: testes automatizados dos endpoints e funcionalidades estatísticas.

## 8. API

A aplicação disponibiliza os seguintes endpoints:

| Método | Endpoint | Finalidade |
|---|---|---|
| GET | `/` | Página principal |
| GET | `/projeto-2` | Página de agrupamentos |
| GET | `/projeto-3` | Página de seleção de variáveis |
| GET | `/api/overview` | Visão geral dos dados |
| GET | `/api/data-quality` | Qualidade dos dados |
| GET | `/api/analysis` | Análise por equipe e variável |
| GET | `/api/summary` | Resumo de indicadores |
| GET | `/api/outlier-comparison` | Concordância entre detectores |
| GET | `/api/outlier-interpretation` | Interpretação crítica de outliers |
| GET | `/api/statistical-synthesis` | Síntese estatística comparativa |
| GET | `/api/clustering/options` | Opções de algoritmos, escopos e métricas |
| GET | `/api/clustering` | Resultado de um agrupamento escolhido |
| GET | `/api/clustering/comparison` | Comparação dos algoritmos e configurações |
| GET | `/api/feature-selection/options` | Times, alvos e métodos disponíveis para o ranking híbrido |
| GET | `/api/feature-selection` | Rankings individuais, híbrido e diagnósticos do Projeto 3 |

### Exemplos

Análise de pontos dos Lakers:

```text
http://127.0.0.1:5000/api/analysis?team=Los%20Angeles%20Lakers&metric=PTS
```

Concordância de outliers dos Nuggets:

```text
http://127.0.0.1:5000/api/outlier-comparison?team=Denver%20Nuggets&metric=REB
```

Interpretação crítica:

```text
http://127.0.0.1:5000/api/outlier-interpretation?team=Los%20Angeles%20Lakers&metric=AST
```

Síntese estatística:

```text
http://127.0.0.1:5000/api/statistical-synthesis
```

Seleção de variáveis dos Nuggets, com Pearson e LASSO no ranking híbrido:

```text
http://127.0.0.1:5000/api/feature-selection?team=Denver%20Nuggets&target=PTS&hybrid_methods=pearson,lasso
```

## 9. Testes automatizados

Os testes utilizam `unittest` e verificam funcionalidades da aplicação, incluindo endpoints de análise, filtros por equipe e variável, comparação de outliers, interpretação, síntese estatística e agrupamentos. O módulo `tests/test_feature_selection.py` cobre a página e as opções da Entrega 3, os rankings e Top 3/5/10, a composição selecionável do híbrido, diagnósticos, exclusão de variáveis com vazamento direto, filtros inválidos e preservação do conjunto de dados compartilhado.

Na pasta principal do projeto, execute:

```bash
python -m unittest discover -s tests -v
```

A execução é considerada bem-sucedida quando os testes terminam com `OK`, sem falhas ou erros.

Os testes devem ser executados novamente após alterações no processamento ou nos endpoints.

## 10. Decisões metodológicas e limitações

### Estatística descritiva

Os quartis utilizam interpolação linear. O desvio padrão é amostral, e a assimetria utiliza o coeficiente ajustado de Fisher–Pearson.

A regra de Tukey identifica valores abaixo de Q1 − 1,5 × IQR ou acima de Q3 + 1,5 × IQR.

### Métodos de detecção

O teste de Grubbs é aplicado a um único extremo, sob hipótese de normalidade. A implementação de ECOD utiliza pontuações empíricas univariadas de cauda, não correspondendo à implementação multivariada de uma biblioteca especializada.

K-NN, DBSCAN e LOF são sensíveis às configurações adotadas e à distribuição dos dados. Seus resultados devem ser interpretados de maneira exploratória.

### Dados ausentes

Os mecanismos MCAR, MAR e MNAR são discutidos conceitualmente, mas não são classificados por testes formais na implementação.

A ausência de valores faltantes nas métricas analisadas torna esses procedimentos pouco informativos para o recorte utilizado.

### Interpretação dos resultados

A identificação de um outlier não significa necessariamente erro de registro. No contexto esportivo, valores extremos podem refletir jogos excepcionalmente bons ou ruins.

A concordância entre detectores não equivale à confirmação de anomalias reais.

As comparações entre equipes são descritivas, sem inferência causal ou testes de significância estatística.

## 11. Considerações finais

O projeto integra preparação de dados, análise exploratória, visualização interativa, detecção de outliers e interpretação estatística em uma única aplicação web.

A comparação entre Los Angeles Lakers e Denver Nuggets permite investigar padrões de desempenho, diferenças de variabilidade e observações atípicas, considerando os pressupostos e as limitações de cada método.

A aplicação foi concebida como ferramenta acadêmica de análise e interpretação de dados, sem objetivo de previsão de resultados esportivos.

O Projeto 2 amplia a exploração com agrupamentos de partidas e perfis médios das equipes. O Projeto 3 compara métodos de seleção de variáveis e apresenta alertas de qualidade, redundância e estabilidade. Ambos preservam os limites de interpretação descritos em suas respectivas seções.

---

### Identificação

| Item | Informação |
|---|---|
| Disciplina | Laboratório de Ciência de Dados |
| Projetos | Projetos 1, 2 e 3 |
| Grupo | 1 |
| Escopos de equipe | Lakers e Nuggets na análise descritiva; todas as equipes disponíveis nos Projetos 2 e 3 |
| Linguagem principal | Python |
| Interface | Flask + Plotly |
