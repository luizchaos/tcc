# Algoritmos de predição em dados de Ouvidoria

Código do Trabalho de Conclusão de Curso que aplica **algoritmos de classificação** aos dados da **Ouvidoria Geral do Estado de Pernambuco**.

A pergunta do trabalho: *sabendo apenas o mês em que a manifestação chega, dá para prever qual o seu tipo, para qual órgão ela vai e qual o seu assunto?* Os modelos foram treinados com as manifestações de **2017 e 2018** e testados com as de **2019**.

![Acurácia dos modelos](docs/images/acuracia_modelos.png)

## Sumário

- [Como funciona](#como-funciona)
- [Resultados](#resultados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Tecnologias](#tecnologias)

## Como funciona

```mermaid
flowchart LR
    A[(dados_ouvidoria.csv)] --> B[Limpeza<br/>datas inválidas descartadas]
    B --> C[Feature<br/>mês da manifestação]
    C --> D{Divisão temporal}
    D -->|2017–2018| E[Treino]
    D -->|2019| F[Teste]
    E --> G[Bagging · Decision Tree<br/>Random Forest · KNN]
    G --> H[Probabilidade de cada<br/>classe por mês]
    F --> I[Acurácia]
    G --> I
    H --> J[Gráficos interativos<br/>Plotly]
```

1. **Leitura e limpeza:** o CSV é carregado com pandas e `DATA_PERGUNTA` é convertida para data.
2. **Feature:** o mês (`1` a `12`) é a única variável de entrada.
3. **Alvos:** cada experimento prevê uma das colunas: `TIPO`, `ORGAO` ou `ASSUNTO`.
4. **Modelos:** quatro classificadores do scikit-learn:
   - `BaggingClassifier` com `ExtraTreeClassifier`
   - `DecisionTreeClassifier`
   - `RandomForestClassifier` (`max_depth=2`)
   - `KNeighborsClassifier` (`k=3`)
5. **Saída:** a acurácia no conjunto de 2019 e, para cada mês, a probabilidade que cada modelo dá a cada classe (`predict_proba`). Essas probabilidades viram os gráficos em `results/`.

## Resultados

### Acurácia

| Modelo        | Tipo  | Órgão |
|---------------|:-----:|:-----:|
| Bagging       | 55,7% | 32,0% |
| Decision Tree | 55,7% | 32,0% |
| Random Forest | 55,7% | 32,0% |
| KNN (k=3)     | 38,4% | 20,7% |

Bagging, Decision Tree e Random Forest empatam. Com o mês como única entrada, os três acabam prevendo a classe mais frequente de cada mês. O KNN fica abaixo porque, com `k=3` e só doze valores possíveis de entrada, suas probabilidades oscilam entre 0, ⅓, ⅔ e 1.

### Probabilidade de cada tipo ao longo do ano

**Solicitação** é sempre o tipo mais provável (cerca de 53%), seguida de **Reclamação** (~27%) e **Denúncia** (~17%). Elogios, sugestões e pedidos de informação ficam perto de zero. As curvas quase não mudam de um mês para o outro, o que mostra que o mês sozinho diz pouco sobre o tipo da manifestação.

![Probabilidade por tipo ao longo dos meses (Bagging)](results/img/tipo/TIPO_Proba_Bagging.png)

O mesmo dado visto por tipo, com uma curva para cada mês. As doze curvas praticamente se sobrepõem:

![Probabilidade por tipo, uma curva por mês (Bagging)](results/img/tipo/TIPO_Proba_Bagging_month_vision.png)

### Comparação entre os modelos

Cada ponto é a probabilidade de um tipo em um mês. Pares de modelos que formam uma diagonal concordam entre si: é o caso de Bagging, Decision Tree e Random Forest. O KNN aparece em faixas discretas e diverge dos outros três.

![Matriz de comparação entre modelos — tipo](results/img/tipo/TIPO_Compare_all_models.png)

Para **órgão** o padrão se repete: um único órgão concentra cerca de 30% das manifestações e os outros ficam abaixo de 12%.

![Matriz de comparação entre modelos — órgão](results/img/orgao/ORGAO_Compare_all_models.png)

Todos os gráficos estão em `results/img/` (PNG) e `results/html/` (versões interativas do Plotly, que podem ser abertas no navegador).

## Estrutura do repositório

```
.
├── data/                       # dados_ouvidoria.csv (não versionado, ver data/README.md)
├── notebooks/
│   ├── all_models_tipo.ipynb       # 4 modelos prevendo o TIPO + gráficos
│   ├── all_models_orgao.ipynb      # 4 modelos prevendo o ÓRGÃO + gráficos
│   ├── all_models_assunto.ipynb    # 4 modelos prevendo o ASSUNTO + gráficos
│   └── exploratorios/              # primeiros testes e análise exploratória
├── scripts/                    # um script por algoritmo e alvo
│   ├── bagging/                    # inclui uma variação por trimestre (órgão)
│   ├── decision_tree/
│   ├── knn/
│   ├── random_forest/
│   ├── logistic_regression/
│   └── comparacao/                 # treina os 4 modelos de uma vez (tipo)
├── results/
│   ├── img/{tipo,orgao}/           # gráficos exportados em PNG
│   └── html/{tipo,orgao,assunto}/  # gráficos interativos (Plotly)
├── docs/images/                # imagens usadas neste README
├── docker-compose.yml          # container Python para rodar os scripts
├── docker-compose.jupyter.yml  # Jupyter (datascience-notebook) para os notebooks
└── requirements.txt
```

## Como executar

Antes de tudo, coloque o arquivo `dados_ouvidoria.csv` em `data/` (formato em [data/README.md](data/README.md)).

### Com Docker

Notebooks (Jupyter em http://localhost:8888, use o token exibido no log):

```bash
docker compose -f docker-compose.jupyter.yml up
```

Scripts:

```bash
docker compose run --rm python-tcc bash -c "pip install -r requirements.txt && python scripts/knn/knn_mes_tipo.py"
```

### Localmente

O projeto usa **Python 3.8** e as versões fixadas em `requirements.txt` (pandas 1.2, scikit-learn 0.24).

```bash
python3.8 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python scripts/random_forest/random_forest_mes_orgao.py
```

```bash
jupyter lab notebooks/
```

> **macOS Big Sur:** se a instalação do pip falhar, atualize o pip ou rode `export SYSTEM_VERSION_COMPAT=1` antes do `pip install`.

## Tecnologias

- [pandas](https://pandas.pydata.org/): leitura e tratamento dos dados
- [scikit-learn](https://scikit-learn.org/): modelos de classificação
- [Plotly](https://plotly.com/python/) e [Matplotlib](https://matplotlib.org/): gráficos
- [Jupyter](https://jupyter.org/) e Docker: ambiente de execução
