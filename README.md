# Identificação de risco de óbito em pacientes com SRAG usando criptografia homomórfica

## Introdução

Pacientes hospitalizados com síndrome respiratória aguda grave (SRAG) podem apresentar evoluções diferentes. Identificar aqueles com maior risco de óbito pode ajudar as equipes de saúde a priorizar o acompanhamento e planejar os cuidados.

Modelos de aprendizado de máquina podem ser estudados para apoiar essa identificação a partir de informações registradas sobre os pacientes. O uso de dados de saúde, porém, exige atenção à privacidade. A criptografia homomórfica permite realizar determinadas operações sobre dados cifrados, oferecendo uma alternativa para investigar modelos que processem informações protegidas.

Este trabalho propõe estudar modelos treinados com dados em claro e, depois, executar inferências com dados cifrados por meio do CKKS-ML.

## Pergunta de pesquisa

Como a inferência com CKKS-ML afeta as previsões e o custo computacional de modelos destinados a estudar a identificação de pacientes hospitalizados com SRAG e maior risco de óbito?

## Objetivo

Avaliar três modelos de aprendizado de máquina para classificação da evolução registrada em pacientes hospitalizados com SRAG e comparar suas previsões em dados em claro e cifrados. O trabalho busca contribuir para pesquisas sobre ferramentas que possam, futuramente, apoiar equipes de saúde na identificação de pacientes de maior risco, preservando a privacidade das entradas durante o cálculo.

## Metodologia

Serão usados registros públicos do [SIVEP-Gripe](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026), do Ministério da Saúde, em arquivos a partir de 2023. A análise considerará notificações de adultos com hospitalização e evolução conhecida. A evolução registrada como cura será comparada aos códigos de óbito.

Serão treinados três modelos com scikit-learn: regressão logística, árvore de decisão e floresta aleatória. Depois, os mesmos modelos serão adaptados ao CKKS-ML para avaliar entradas cifradas. A comparação considerará a capacidade de identificar os óbitos registrados, as diferenças entre as saídas e o tempo de execução.

A divisão proposta usa internações de 2023 para treino, 2024 para validação e 2025 para teste. A contagem final da coorte ainda precisa ser recalculada considerando apenas arquivos de 2023 em diante.

## Limitações e situação atual

O SIVEP público contém registros que podem ter sido atualizados após os acontecimentos clínicos. Por isso, a análise será retrospectiva e precisará de validação adicional antes de qualquer uso para apoiar decisões hospitalares.

Os três modelos já passaram por um teste funcional de inferência cifrada com quatro exemplos sintéticos. Ainda faltam o treinamento com o SIVEP e a avaliação sobre os dados do estudo.

## Organização local

O repositório no GitHub contém inicialmente apenas este README. Os arquivos abaixo estão na cópia local e serão revisados antes de qualquer publicação.

```text
sivep-gripe-fhe/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── 01_analise_sivep.ipynb
    ├── 02_coorte_e_series.ipynb
    └── 03_ckks_sintetico.ipynb
```

Os notebooks 01 e 02 registram a análise exploratória anterior, que também examinou anos anteriores a 2023. O notebook 03 contém o teste com dados sintéticos. Na cópia local, os arquivos do SIVEP e o ambiente virtual são ignorados pelo Git. No teste, as chaves são geradas em memória.

## Como executar a análise

Os comandos abaixo se aplicam à cópia local, onde o arquivo de dependências e os notebooks estão disponíveis para revisão. Use Python 3.12 para criar o ambiente e abri-los:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
jupyter lab
```

Os arquivos do SIVEP podem ser baixados no [portal do Ministério da Saúde](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026) e colocados na pasta `data/`. Os notebooks também procuram os arquivos em `Downloads` ou no diretório indicado pela variável `SIVEP_DATA_DIR`. Para reproduzir integralmente a exploração histórica, são necessárias as versões de 2019 a 2026 descritas nos próprios notebooks.

O teste com CKKS-ML usa um ambiente separado. As versões e as instruções para reproduzi-lo estão no notebook local `03_ckks_sintetico.ipynb`.
