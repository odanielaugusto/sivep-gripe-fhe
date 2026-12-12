# Inferência cifrada com SIVEP-Gripe e CKKS-ML

Um hospital quer consultar o modelo de outra instituição sem revelar a idade, os sintomas ou as comorbidades de quem está internado. **Quanto muda o escore de óbito quando adaptamos o modelo para esse cálculo e o executamos sobre dados cifrados?** Estudamos essa pergunta em fichas brasileiras de adultos hospitalizados com síndrome respiratória aguda grave (SRAG).

Treinamos os modelos em claro com o scikit-learn. O CKKS-ML adapta o modelo e usa a biblioteca OpenFHE para calcular sobre entradas cifradas pelo método CKKS. No cenário estudado, o hospital guarda a chave para ler o resultado. [Artigo em PDF](FHE_artigo_v4.pdf) · [Texto e referências](artigo.md)

## O que encontramos

Para cada ficha, calculamos três vezes o escore, um número de 0 a 1 que cresce com o risco estimado. Primeiro usamos o modelo original. Depois executamos a versão adaptada em claro, com os dados legíveis. Por fim, ciframos as entradas, repetimos o cálculo com essa mesma versão e deciframos a saída.

- **A adaptação mudou algumas classificações.** Na árvore de quinze campos, 287 das 122.267 fichas de 2025 ficaram abaixo de 0,2 no modelo original e atingiram ou ultrapassaram esse corte na versão adaptada. Na árvore de sete campos, 2.613 das 100.036 fichas de 2024 chegaram a outro grupo final da árvore. Representar só a idade em até oito níveis (três bits) reproduziu essas mesmas mudanças.
- **A execução cifrada preservou as classificações do modelo adaptado.** Nas 222.303 fichas de 2024 e 2025, a maior diferença entre o escore adaptado em claro e o decifrado foi de 0,00000152. Para cada modelo, os dois modos sinalizaram as mesmas fichas em cada um dos cortes de 0,1 a 0,5, em passos de 0,1.
- **O tempo dependeu do modelo.** Com quinze campos, processar em lotes todas as 122.267 fichas de 2025 levou 2,19 s na regressão e 245,92 s na floresta. O maior custo foi cifrar as entradas na regressão e avaliar o modelo na floresta. Os tempos são de uma passagem local em um Apple M1 que representou hospital e fornecedor, sem transmissão pela rede.

**O que isso permite dizer sobre o hospital?** Em 2025, os 10% de fichas com os maiores escores da regressão em claro concentraram 19,59% dos óbitos com sete campos e 19,98% com quinze. Assim, mesmo na versão com comorbidades, cerca de quatro em cada cinco óbitos ficaram fora dessa seleção. Essa fila fixa de 10% foi avaliada em claro. A ficha pode ser atualizada e não registra quando cada campo ficou disponível. Verificar se o escore melhora as decisões na admissão exige observar as informações e o atendimento naquele momento.

## Dados e avaliação

O SIVEP-Gripe é o sistema de vigilância usado no Brasil para registrar casos e óbitos por SRAG. A unidade do estudo é a notificação. Uma pessoa pode ter mais de uma ficha. O desfecho reúne os óbitos registrados, inclusive por outras causas, e os compara às curas. Fichas com evolução desconhecida entraram na análise de preenchimento. [Base do Ministério da Saúde](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026)

| Ano da internação | Fichas com evolução conhecida | Como foram usadas |
| --- | ---: | --- |
| 2023 | 108.661 | Treino da regressão logística, da árvore de decisão e da floresta aleatória. Cada modelo recebeu sete campos (idade, sexo e cinco sinais ou sintomas) ou quinze (os sete mais oito comorbidades). |
| 2024 | 100.036 | Exploração do desempenho e avaliação cifrada nas mesmas fichas. |
| 2025 | 122.267 | Avaliação temporal, aplicando os modelos de 2023 sem novo treino. As estatísticas de 2025 e os resultados com sete campos já eram conhecidos. |
| Janeiro a junho de 2026 | 50.438 | Comparação suplementar em claro com o primeiro semestre de 2025. |

## Caminho de leitura

As saídas agregadas já estão salvas nos notebooks. Para acompanhar o resultado principal, leia **06 → 07 → 05**. A ordem de execução para reproduzir a figura da árvore está indicada abaixo.

| Notebook | Pergunta que responde |
| --- | --- |
| [06 · Treinamento e avaliação temporal](notebooks/06_avaliacao_temporal.ipynb) | O que os modelos treinados em 2023 conseguem prever nos anos seguintes? Quanto acrescentam as oito comorbidades? |
| [07 · Inferência cifrada](notebooks/07_ckks_comorbidades.ipynb) | Quanto o escore muda com a adaptação e a execução cifrada? Quanto tempo cada etapa consome? |
| [05 · Quantização da idade](notebooks/05_limiares_ckks.ipynb) | Por que algumas fichas mudam de grupo na árvore quando reduzimos a precisão da idade? |
| [01 · Fontes e seleção das fichas](notebooks/01_analise_sivep.ipynb) | De onde vêm os registros e como foram tratados os números repetidos, os campos sem resposta e as datas? |
| [02 · Modelos iniciais](notebooks/02_modelos_sivep.ipynb) | Como funcionou a primeira comparação de modelos com sete campos em 2024? |
| [03 · Teste com dados sintéticos](notebooks/03_ckks_sintetico.ipynb) | Como verificar a instalação do CKKS-ML em um exemplo pequeno? |
| [04 · Execução cifrada de 2024](notebooks/04_ckks_sivep.ipynb) | Quais previsões cifradas com sete campos serviram de base à análise do notebook 05? |

## Como reproduzir

Para obter uma cópia do repositório e abrir a pasta do projeto, execute os comandos abaixo.

```bash
git clone https://github.com/odanielaugusto/sivep-gripe-fhe.git
cd sivep-gripe-fhe
mkdir -p data
```

**Dados.** Baixe os quatro arquivos oficiais abaixo, mantendo os nomes originais. Coloque-os em `data/` na raiz do projeto ou indique outra pasta de origem em `SIVEP_DATA_DIR`. Os notebooks verificam o conteúdo dos arquivos por SHA-256 para identificar a versão usada.

- [2023 · CSV de 23/03/2026](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2023/INFLUD23-23-03-2026.csv)
- [2024 · CSV de 23/03/2026](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2024/INFLUD24-23-03-2026.csv)
- [2025 · CSV de 30/11/2026](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2025/INFLUD25-30-11-2026.csv)
- [2026 · Parquet de 30/11/2026](https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SRAG/2026/INFLUD26-30-11-2026.parquet)

**Ambiente.** Use Python 3.12 em um terminal na raiz do repositório. Os comandos abaixo são para macOS ou Linux. Se o executável não estiver no PATH, use o caminho completo do Python 3.12 na primeira linha. As versões de análise estão em [requirements.txt](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --prefix "$VIRTUAL_ENV" --name sivep-fhe --display-name "Python 3.12 (SIVEP)"
CKKS_LOTE=1024 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 jupyter lab
```

**Avaliação em claro.** No Jupyter, selecione o kernel **Python 3.12 (SIVEP)** e execute as células do notebook 06 em ordem. Ele reconstrói o treino e as métricas a partir dos quatro arquivos.

**Inferência cifrada.** Antes de iniciar os notebooks cifrados, abra um terminal com o mesmo ambiente ativado. No macOS ARM, siga a receita do notebook 04 em ordem: compile o OpenFHE e sua interface Python, instale o arquivo autorizado do CKKS-ML 0.1.0 e confirme as importações. Reinicie o kernel se ele já estiver aberto. A distribuição do CKKS-ML exige login. [Instalação do CKKS-ML](https://ckksml.org/install.html)

Para reproduzir a comparação principal, execute o 07. Ele usa o código de preparo e treino do 06 e processa lotes de até 4.096 fichas. Para reproduzir a figura sobre a idade, execute o 04 em toda a coorte de 2024, com lotes de 1.024, e depois o 05, que lê as previsões gravadas pelo 04. Os dados baixados e as previsões individuais ficam no computador de quem roda a análise.

Os tempos publicados correspondem à execução descrita no artigo. Em uma nova execução, a carga da máquina afeta os tempos e as novas chaves podem alterar as últimas casas dos escores decifrados. Compare os desfechos, as classes nos cinco cortes e a magnitude do erro.
