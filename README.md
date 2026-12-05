# Risco de óbito em pacientes com SRAG e criptografia homomórfica

Este projeto estuda modelos de aprendizado de máquina para classificar a evolução registrada de adultos hospitalizados com síndrome respiratória aguda grave (SRAG). A pesquisa busca contribuir para futuras ferramentas de apoio às equipes de saúde na identificação de pacientes com maior risco de óbito. O uso de CKKS-ML será avaliado para proteger as entradas durante a inferência.

## Pergunta de pesquisa

Como a inferência com CKKS-ML afeta as previsões e o custo computacional de modelos que estudam o risco de óbito registrado em adultos hospitalizados com SRAG?

## Dados

Os dados são do [SIVEP-Gripe](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026), do Ministério da Saúde. Foram selecionadas internações de 2023 a 2025 em notificações de adultos com hospitalização indicada e evolução conhecida. O desfecho compara a evolução registrada como cura com os códigos de óbito.

A unidade de análise é a notificação, que não corresponde necessariamente a uma pessoa única. Números de notificação repetidos entre as fontes foram excluídos. A coorte resultante tem 330.964 notificações.

## Modelos em claro

Regressão logística, árvore de decisão e floresta aleatória foram treinadas com 108.661 notificações de internações em 2023 e avaliadas em 100.036 de 2024. As variáveis incluem idade, sexo, sintomas e o indicador de saturação inferior a 95%.

| Modelo | AUC em 2024 |
| --- | ---: |
| Regressão logística | 0,6912 |
| Árvore de decisão | 0,6638 |
| Floresta aleatória | 0,6818 |

Os resultados são exploratórios e as configurações não passaram por busca de parâmetros. O notebook também apresenta precisão média e erro de Brier. A avaliação dos modelos em internações de 2025 ainda não foi realizada; estatísticas agregadas desse ano já foram examinadas.

## Inferência com CKKS-ML

O teste com CKKS-ML usa três modelos treinados em dados sintéticos. Para cada modelo, as classes previstas em claro e na execução cifrada concordaram nos quatro exemplos avaliados. O teste com modelos treinados no SIVEP ainda não foi realizado.

## Limitações

As fichas do SIVEP podem ser atualizadas após a internação. Os arquivos públicos usados aqui não permitem confirmar quando cada variável estava disponível. O desfecho não estabelece um prazo fixo nem confirma o local do óbito. Os resultados não validam o uso dos modelos em decisões clínicas.

## Notebooks

- [01_analise_sivep.ipynb](notebooks/01_analise_sivep.ipynb): seleção e descrição dos dados.
- [02_modelos_sivep.ipynb](notebooks/02_modelos_sivep.ipynb): treinamento e avaliação dos modelos em claro.
- [03_ckks_sintetico.ipynb](notebooks/03_ckks_sintetico.ipynb): teste de inferência cifrada em dados sintéticos.

## Como executar

As análises de dados e modelos usam Python 3.12. Para criar o ambiente:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
jupyter lab
```

Os arquivos não estão no repositório. Para reproduzir os resultados, coloque estas versões em `data/`, em `Downloads` ou no diretório definido pela variável `SIVEP_DATA_DIR`:

- [2023: INFLUD23-23-03-2026.csv](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2023/INFLUD23-23-03-2026.csv)
- [2024: INFLUD24-23-03-2026.csv](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2024/INFLUD24-23-03-2026.csv)
- [2025: INFLUD25-30-11-2026.csv](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2025/INFLUD25-30-11-2026.csv)
- [2026: INFLUD26-30-11-2026.parquet](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2026/INFLUD26-30-11-2026.parquet)

O arquivo de 2026 contribui com notificações de internações de anos anteriores e com a verificação de números repetidos. O notebook de CKKS-ML requer um ambiente compatível e instalação separada da biblioteca, conforme sua [documentação](https://ckksml.org/install.html).
