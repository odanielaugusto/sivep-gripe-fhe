# Fidelidade e custo da inferência cifrada com CKKS-ML em modelos de mortalidade no SIVEP-Gripe

**Daniel Gonçalves**

Instituto de Tecnologia e Liderança (Inteli), São Paulo, Brasil

## Abstract

Can a hospital obtain the same risk classification when a service processes encrypted inputs? We trained logistic regression, decision tree and random forest models on 108,661 Brazilian records of adults hospitalized with severe acute respiratory infection in 2023. We assessed 222,303 records with known outcomes from 2024 and 2025. In 2025, adapting the tree with fifteen demographic and clinical fields to CKKS-ML moved 287 records from below the 0.2 threshold to at or above it. Once adapted, each model gave every record the same class with plaintext and encrypted inputs at five thresholds. Encrypted batch processing of all 122,267 records in 2025 took 2.19 s for fifteen-field regression and 245.92 s for the forest. Predictor availability at admission remains unknown.

## Resumo

Um hospital obteria a mesma classificação de risco se um serviço processasse os dados cifrados? Treinamos regressão logística, árvore de decisão e floresta aleatória em 108.661 fichas brasileiras de adultos hospitalizados com síndrome respiratória aguda grave (SRAG) em 2023. Avaliamos 222.303 fichas de 2024 e 2025 com registro de cura ou óbito. Em 2025, adaptamos ao CKKS-ML a árvore com quinze campos demográficos e clínicos. Com isso, 287 fichas antes abaixo do corte de 0,2 passaram a atingir ou ultrapassar esse valor. Após a adaptação, cada modelo deu a cada ficha a mesma classe em claro e sob cifragem nos cinco cortes avaliados. Processar as 122.267 fichas de 2025 em lotes cifrados levou 2,19 s na regressão de quinze campos e 245,92 s na floresta correspondente. A disponibilidade dos campos na admissão permanece desconhecida.

**Palavras-chave** — criptografia homomórfica, inferência cifrada, SIVEP-Gripe, avaliação temporal.

## 1. Introdução

Um hospital pode querer consultar o modelo de outra instituição sem revelar a idade, os sintomas ou as doenças de quem está internado. Com criptografia homomórfica, o fornecedor aplica o modelo aos dados enquanto eles permanecem cifrados. Aplicar um modelo já treinado a uma ficha para obter um escore é o que chamamos de inferência. Só o hospital dispõe da chave para ler a resposta. Investigamos quanto esse procedimento altera o escore de óbito e quanto tempo exige.

O escore varia de zero a um. Quanto maior, maior o risco de óbito atribuído pelo modelo. Um corte transforma esse número em uma classe. Por exemplo, no corte de 0,2, uma ficha com escore 0,19 fica abaixo do limiar e outra com 0,21 é sinalizada. Para avaliar o acerto dessa previsão, consultamos o campo de evolução da ficha, quando preenchido com cura ou óbito.

A questão principal é a fidelidade do cálculo, ou seja, quanto se preservam os escores e as classes. Também avaliamos se incluir doenças prévias, ou comorbidades, ajuda a identificar os óbitos de 2025.

## 2. Fundamentação e trabalhos relacionados

CKKS é o método matemático de Cheon, Kim, Kim e Song (2017) para fazer contas com números cifrados. O resultado decifrado admite pequenas diferenças numéricas. O CKKS-ML (Ferreira e Terada, 2026) adapta modelos já treinados para esse cálculo. Na execução cifrada, ele usa o OpenFHE, a biblioteca que implementa as operações criptográficas (OpenFHE, 2026). Reunir várias fichas em um lote permite processá-las juntas.

Na regressão logística, o serviço soma os valores da ficha ponderados pelos respectivos pesos e acrescenta uma constante. O hospital decifra a soma e aplica a função sigmoide para obter um escore entre zero e um. A árvore percorre uma sequência de decisões até um grupo final, chamado folha, e usa a proporção de óbitos do treino nesse grupo. A floresta calcula a média dos escores das árvores.

Naresh e Reddi (2025) aplicaram regressão logística com CKKS à previsão de doença cardíaca. Sarkar et al. (2023) classificaram cânceres a partir de dados genômicos cifrados com BFV, outro esquema de criptografia homomórfica. Malik et al. (2021) reorganizaram a avaliação de florestas para avaliar várias entradas em conjunto. Neste estudo, isolamos, nas mesmas fichas, a mudança de escore introduzida pela adaptação e a diferença adicional observada após decifrar.

No Brasil, Baqui et al. (2021) estudaram fatores associados à mortalidade por COVID-19 no SIVEP-Gripe. Lages dos Santos et al. (2025) compararam doze modelos de mortalidade por COVID-19 em crianças. Nosso estudo abrange adultos hospitalizados com SRAG e avalia as previsões em anos posteriores ao treino (Collins et al., 2024 e Riley et al., 2024).

## 3. Material e método

### 3.1. Fontes, coorte e desfecho

Usamos quatro arquivos do Sistema de Informação da Vigilância Epidemiológica da Gripe (SIVEP-Gripe). As versões de 2023 e 2024 são de 23 de março de 2026, e as de 2025 e 2026, de 30 de novembro de 2026. Conferimos cada arquivo pelo seu código de verificação (SHA-256), excluímos todas as ocorrências dos 28 números de notificação repetidos e agrupamos as fichas pelo ano da internação. Uma pessoa pode ter várias fichas (Ministério da Saúde, 2023, 2026).

Incluímos hospitalizados com idade registrada em anos e pelo menos 18 anos. Atribuímos 0 à cura e 1 ao óbito, inclusive por outras causas, e mantivemos os óbitos precoces. Avaliamos as previsões nas fichas com evolução conhecida. As demais entraram na análise de preenchimento (Tabela 1). A base não fixa prazo comum de acompanhamento nem confirma o local da morte.

**Tabela 1. Seleção por ano de internação. Os totais de 2026 abrangem janeiro a junho.**

| Período | Elegíveis | Evolução conhecida | Óbitos registrados | Evolução desconhecida |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 117.242 | 108.661 | 27.796 | 8.581 |
| 2024 | 108.083 | 100.036 | 23.779 | 8.047 |
| 2025 | 130.017 | 122.267 | 26.834 | 7.750 |
| Jan–jun 2026 | 55.431 | 50.438 | 10.330 | 4.993 |

### 3.2. Entradas, ajuste e avaliação temporal

Os sete campos iniciais foram idade, sexo registrado, febre, tosse, dispneia, desconforto respiratório e saturação inferior a 95%. Na versão de quinze campos, incluímos diabetes, doença cardiovascular crônica, asma, doença renal crônica, imunodeficiência ou imunodepressão, obesidade, outra pneumopatia crônica e doença neurológica crônica. Para sinais e comorbidades, distinguimos as respostas sim, não e sem informação. Uma ficha sem registro de diabetes, por exemplo, ficou em categoria própria. Cada categoria virou uma coluna com valor 0 ou 1. Com a idade padronizada, os sete campos geraram 19 colunas, e os quinze, 43. Substituímos idades acima de 120 anos pela mediana do treino. Excluímos desfecho, internação em terapia intensiva, suporte ventilatório e resultados posteriores da investigação, pois poderiam antecipar a resposta que queríamos prever.

Treinamos os modelos em claro no scikit-learn (Pedregosa et al., 2011). Todo o preparo e o ajuste usaram as internações de 2023 com os desfechos das versões consultadas. A regressão teve até 300 iterações. A árvore e as dez árvores da floresta fizeram até três divisões sucessivas, com pelo menos 100 fichas de treino por folha. Na floresta, o número de variáveis candidatas por divisão foi a parte inteira da raiz quadrada do total de colunas. Fixamos a semente aleatória em 42 para reprodução.

Na avaliação temporal, aplicamos os modelos a anos posteriores sem novo treino. Exploramos 2024 e comparamos sete e quinze campos em 2025. Já conhecíamos as estatísticas de 2025 e o desempenho com sete campos. Registramos a comparação localmente antes de calcular os escores com quinze campos. A análise de 2026 usou apenas o primeiro semestre e o comparou ao de 2025, em claro.

Esperávamos que as comorbidades elevassem a área sob a curva ROC (AUC) da regressão em 2025. Em um par aleatório de fichas, uma de óbito e outra de cura, a AUC mede com que frequência o óbito recebe maior escore, com meio crédito por empate. A precisão média (AP) resume a concentração de óbitos ao percorrer a lista do maior para o menor escore. O Brier mede o erro quadrático médio entre o escore e o desfecho (0 ou 1). Para o intervalo de confiança (IC) de 95%, sorteamos 500 amostras de fichas com reposição, comparamos os modelos na mesma amostra sem novo treino e usamos os percentis 2,5 e 97,5 das diferenças.

Medimos a fração de todos os óbitos entre os 10% de fichas com maior escore em claro, com crédito proporcional aos empates na última vaga. Avaliamos a calibração comparando os riscos estimados com as frequências observadas de óbito.

### 3.3. Modelo de ameaça e execução cifrada

O hospital prepara e cifra as entradas, guarda a chave secreta e decifra a resposta. O fornecedor recebe as entradas cifradas e o material necessário para avaliar seu modelo. Supomos que siga o protocolo, mas tente descobrir os dados recebidos. O cenário exclui adulteração da resposta, computadores comprometidos, metadados e divulgação do escore pelo hospital. O experimento usou notificações públicas.

Para cada ficha, calculamos o escore do modelo original no scikit-learn. Em seguida, o CKKS-ML simulou o modelo adaptado em claro, com dados legíveis. Por fim, executamos o mesmo cálculo sobre entradas cifradas e deciframos a resposta. Comparar os dois primeiros escores isola a adaptação. Comparar os dois últimos mede o efeito adicional da execução cifrada.

Nas árvores, o hospital quantiza as entradas e cifra os bits usados nas comparações. Com três bits há oito níveis possíveis. Idades diferentes podem receber o mesmo valor, o que muda o ramo seguido em alguns casos. Para definir os níveis, usamos 512 fichas sorteadas do treino e os extremos de cada coluna, sem repetir índices. O ensaio com seis bits foi feito em simulação.

Medimos a diferença absoluta média entre os escores (MAE), o maior erro individual e as mudanças de classe nos cortes de 0,1 a 0,5, em passos de 0,1. Escores iguais ou superiores ao corte recebem a classe positiva.

Após explorar 2024, adotamos 10⁻⁵ (0,00001 na escala do escore) como referência de precisão numérica. Esperávamos MAE de adaptação acima de 10⁻⁵ para as árvores a três bits, diferença máxima de até 10⁻⁵ entre simulação e decifragem com concordância no corte de 0,5 e maior tempo de processamento sob cifragem.

Representamos hospital e fornecedor num Apple M1 (8 GB, macOS nativo), com CKKS-ML 0.1.0, OpenFHE 1.6.1, interface Python 1.6.1.0 e scikit-learn 1.9.1. Limitamos as bibliotecas numéricas a uma thread. Na execução integral usamos lotes de até 4.096 fichas, contra 1.024 no piloto de sete campos. Somamos os tempos por lote em uma passagem cifrada por configuração, com compilação e geração de chaves medidas à parte. Em claro, usamos a mediana de três passagens com lotes preparados.

O circuito da floresta admite mais multiplicações sucessivas que o da regressão. Configuramos 1, 5 e 7 níveis para regressão, árvore e floresta. A dimensão do anel, que determina o tamanho dos polinômios usados no cálculo cifrado, foi de 8.192, 16.384 e 32.768, respectivamente. Esses parâmetros permitem reproduzir o cálculo com o [código do projeto](https://github.com/odanielaugusto/sivep-gripe-fhe) e a [distribuição do CKKS-ML](https://ckksml.org/install.html).

## 4. Resultados

### 4.1. Efeito da adaptação e da execução cifrada

Na árvore de quinze campos, 287 das 122.267 fichas de 2025 estavam abaixo do corte de 0,2 no modelo original e passaram a ser sinalizadas após a adaptação. Em seguida, executamos a árvore adaptada com as entradas cifradas. Nessa etapa, nenhuma das 122.267 fichas mudou de classe.

Cada uma das 222.303 fichas (100.036 de 2024 e 122.267 de 2025) recebeu seis previsões cifradas, uma por combinação de modelo e conjunto de campos. Foram 1.333.818 previsões em 330 lotes. A maior diferença entre o escore adaptado em claro e o decifrado foi de 1,52 × 10⁻⁶ na escala de zero a um. Nos cinco cortes, cada modelo adaptado deu a cada ficha a mesma classificação em claro e sob cifragem. A Tabela 2 detalha as versões com quinze campos.

**Tabela 2. Modelos de quinze campos em execução integral. Adaptação compara o modelo original ao adaptado em claro. Execução compara o adaptado em claro ao decifrado. MAE indica a diferença média em valor absoluto. Os tempos abrangem todas as fichas de cada ano.**

| Ano e modelo | MAE da adaptação | MAE da execução | Máximo da execução | Em claro (s) | Cifrado (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 · Regressão | 2,78 × 10⁻¹⁷ | 1,55 × 10⁻⁷ | 1,52 × 10⁻⁶ | 0,003 | 2,30 |
| 2024 · Árvore | 2,71 × 10⁻³ | 1,84 × 10⁻¹¹ | 1,28 × 10⁻¹⁰ | 0,004 | 27,81 |
| 2024 · Floresta | 4,65 × 10⁻⁴ | 1,54 × 10⁻¹¹ | 1,03 × 10⁻¹⁰ | 0,029 | 219,76 |
| 2025 · Regressão | 2,78 × 10⁻¹⁷ | 1,55 × 10⁻⁷ | 1,38 × 10⁻⁶ | 0,004 | 2,19 |
| 2025 · Árvore | 2,82 × 10⁻³ | 1,82 × 10⁻¹¹ | 1,22 × 10⁻¹⁰ | 0,005 | 31,76 |
| 2025 · Floresta | 4,62 × 10⁻⁴ | 1,55 × 10⁻¹¹ | 8,63 × 10⁻¹¹ | 0,036 | 245,92 |

Na árvore de sete campos, a quantização só alterou a coluna da idade. Substituir apenas essa coluna na árvore original reproduziu todos os escores simulados e as 2.613 mudanças de folha de 2024. Por exemplo, 2.333 fichas sinalizadas pelo modelo original no corte de 0,1 deixaram de sê-lo após a adaptação. Seu escore caiu de cerca de 0,170 para 0,076. Entre elas, 295 tinham óbito registrado. Nas outras 280, subiu de 0,108 para 0,287 (Figura 1).

![Mudanças de folha e erro após decifrar na árvore de sete campos](figuras/fidelidade-arvore.png)

**Figura 1. Árvore de sete campos, piloto de 2024. À esquerda, transições entre folhas após quantização a três bits. À direita, erro absoluto entre simulação e resultado decifrado nas 100.036 notificações. A linha tracejada indica a média.**

No piloto da árvore de sete campos, 30.514 fichas empataram no mesmo escore. Após decifrar, diferenças mínimas desfizeram empates e a AP passou de 0,34798 para 0,36003. Arredondar os escores a oito casas decimais restabeleceu os empates e a AP de 0,34798.

Com três bits, os oito níveis de idade iam de 18 a 117 anos, em passos de aproximadamente 14,14 anos. Os indicadores binários mantiveram seus valores. Em 2025, com quinze campos, a quantização mudou a folha de 3.385 fichas na árvore e de 5.348 em pelo menos uma árvore da floresta. Mudar de folha só altera a classe se o novo escore atravessar o corte escolhido.

Ao passar de três para seis bits, o número de níveis possíveis por entrada subiu de oito para 64. Na simulação de quinze campos de 2024, essa mudança zerou o MAE da adaptação da árvore. Na floresta, o MAE caiu de 0,0004655 para 0,0000409 e as mudanças de classe no corte de 0,2, de 146 para 15.

### 4.2. Onde foi gasto o tempo

Na regressão e na árvore, cifrar as entradas foi a etapa mais demorada. Na floresta, o maior custo foi o cálculo do fornecedor, com 186,447 dos 245,923 s. A Tabela 3 mostra os tempos para todas as fichas de 2025.

**Tabela 3. Tempo local em segundos para as 122.267 fichas de 2025, com quinze campos e 30 lotes por modelo. O total inclui também o trabalho da biblioteca fora das três etapas cronometradas.**

| Modelo | Cifrar entradas | Avaliar no serviço | Decifrar saída | Total |
| --- | ---: | ---: | ---: | ---: |
| Regressão | 1,995 | 0,057 | 0,112 | 2,190 |
| Árvore | 21,747 | 9,255 | 0,628 | 31,763 |
| Floresta | 58,061 | 186,447 | 1,224 | 245,923 |

### 4.3. Desempenho em claro e efeito das comorbidades

Uma execução fiel ainda pode reproduzir previsões imprecisas. Em 2025, acrescentar as comorbidades à regressão em claro elevou a AUC em 0,0102 (IC 95% de 0,0089 a 0,0116) e a AP em 0,0114 (0,0092 a 0,0140). O Brier caiu 0,00152 (redução de 0,00131 a 0,00176). Na seleção dos 10% de maior escore, a parcela dos óbitos capturada passou de 19,59% para 19,98% (Tabela 4). Isso significa que, a cada cinco óbitos registrados, cerca de um estava nesse grupo e quatro ficaram fora. A regressão de quinze campos estimou risco médio de 24,46%, diante de 21,95% de óbitos observados.

**Tabela 4. Desempenho em claro nas mesmas 122.267 notificações de 2025. Para AP e AUC, valores maiores indicam melhor desempenho. Para Brier, valores menores.**

| Modelo | Campos | AUC | AP | Brier | Óbitos nos 10% de maior escore |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regressão | 7 | 0,6804 | 0,3538 | 0,1607 | 19,59% |
| Regressão | 15 | 0,6905 | 0,3652 | 0,1591 | 19,98% |
| Árvore | 7 | 0,6526 | 0,3156 | 0,1627 | 18,66% |
| Árvore | 15 | 0,6526 | 0,3156 | 0,1627 | 18,66% |
| Floresta | 7 | 0,6704 | 0,3432 | 0,1623 | 19,71% |
| Floresta | 15 | 0,6701 | 0,3447 | 0,1632 | 19,55% |

A árvore usou as mesmas divisões nas duas versões e não selecionou nenhuma comorbidade. Na floresta, as novas colunas mudaram as variáveis candidatas a cada divisão. Os dados foram compatíveis tanto com pequeno ganho como com pequena perda de AUC. O Brier aumentou 0,00091 (IC 95% de 0,00080 a 0,00104).

No primeiro semestre de 2025, a AUC da regressão de quinze campos foi de 0,6940, ante 0,6893 no mesmo período de 2026. A superestimação média passou de 1,38 para 3,96 pontos percentuais (Figura 2). Em 2026, o modelo estimou 24,44% de óbitos, frente a 20,48% observados entre as fichas de evolução conhecida. A fração com evolução desconhecida subiu de 5,09% para 9,01%.

![AUC e diferença entre média prevista e frequência de óbito por trimestre](figuras/avaliacao-temporal.png)

**Figura 2. Regressão em claro com sete e quinze campos. Cada ponto resume as notificações com evolução conhecida no respectivo trimestre. Diferenças positivas no segundo painel indicam superestimação média.**

## 5. Discussão e limitações

Os resultados atenderam aos três critérios técnicos. Nas árvores, o MAE da adaptação a três bits superou 10⁻⁵. A diferença máxima após decifrar ficou abaixo de 10⁻⁵ e a concordância abrangeu até os cortes mais baixos, que sinalizam mais fichas. Todos os modelos levaram mais tempo sob cifragem.

As fichas não registram quais informações estavam disponíveis na admissão. O SIVEP-Gripe permite atualizar uma ficha sem guardar o histórico de cada campo. Em 2024, 3.563 óbitos com datas interpretáveis ocorreram no dia da internação ou no seguinte. Em 10.271 fichas de óbito, a primeira digitação ocorreu após a data da morte. Mesmo entre as 30.270 fichas de 2025 digitadas até o dia seguinte à internação, a regressão de quinze campos estimou 24,63% de óbitos em média, diante de 19,23% registrados (AUC de 0,6829). No recorte de 105.011 fichas de SRAG explicitamente não adquirida no hospital, a AUC foi de 0,6923.

O preenchimento das comorbidades variou em 2025. A cada 100 campos, cerca de 57 traziam sim ou não nas fichas de evolução conhecida e 46 nas demais. Os intervalos por ficha não incorporam a correlação entre notificações da mesma pessoa ou do mesmo hospital. A comparação entre semestres é descritiva.

Parte da medição coincidiu com verificações de dados na máquina. Rede e tempo de espera exigiriam medidas próprias. O perfil `128_classic` indica a meta de segurança configurada na biblioteca, de 128 bits contra ataques clássicos. Como a cifragem é aleatória, os erros máximos observados valem para as chaves e os lotes usados.

Um corte de 0,1 seleciona todas as fichas com escore de pelo menos 0,1. Já a fila de 10% tem um número fixo de vagas e depende da ordem entre os escores. Essa fila foi avaliada apenas em claro. Para medir benefício na admissão, seria necessário registrar prospectivamente os dados disponíveis, definir um prazo para o desfecho e comparar decisões com e sem o escore.

## 6. Conclusão

Nos cinco cortes avaliados, cifrar as entradas preservou as classificações do modelo adaptado em todas as fichas de 2024 e 2025. A adaptação das árvores mudou classificações e, na árvore de sete campos, quantizar só a idade explicou as mudanças de folha de 2024. A regressão de quinze campos reuniu o menor tempo cifrado e a maior AUC entre os modelos de quinze campos. Ela serve de referência para um estudo que registre os dados na admissão e acompanhe os desfechos a partir desse momento. O efeito de usá-la na priorização de pacientes permanece em aberto.

## Referências

- Baqui, P., Marra, V., Alaa, A. M., Bica, I., Ercole, A. e van der Schaar, M. (2021). Comparing COVID-19 risk factors in Brazil using machine learning: the importance of socioeconomic, demographic and structural factors. *Scientific Reports*, 11, 15591. [DOI](https://doi.org/10.1038/s41598-021-95004-8).
- Cheon, J. H., Kim, A., Kim, M. e Song, Y. (2017). Homomorphic Encryption for Arithmetic of Approximate Numbers. *ASIACRYPT 2017*, p. 409–437. [DOI](https://doi.org/10.1007/978-3-319-70694-8_15).
- Collins, G. S. et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. [DOI](https://doi.org/10.1136/bmj-2023-078378).
- Ferreira, B. K. e Terada, R. (2026). *ckksml: encrypted inference for machine learning models with CKKS*. Versão 0.1.0. [Código-fonte](https://github.com/ckksml/ckksml).
- Lages dos Santos, A. et al. (2025). Comparative performance of twelve machine learning models in predicting COVID-19 mortality risk in children: a population-based retrospective cohort study in Brazil. *PeerJ Computer Science*, 11, e2916. [DOI](https://doi.org/10.7717/peerj-cs.2916).
- Malik, R., Singhal, V., Gottfried, B. e Kulkarni, M. (2021). Vectorized Secure Evaluation of Decision Forests. *Proceedings of PLDI*. [DOI](https://doi.org/10.1145/3453483.3454094).
- Ministério da Saúde (2023). SIVEP-Gripe. Dicionário de dados da ficha de registro individual de casos de síndrome respiratória aguda grave hospitalizados, 25 de maio de 2023. [Dicionário de dados](https://www.cevs.rs.gov.br/upload/arquivos/202506/10100002-dicionario-de-dados-casos-de-sindrome-respiratoria-aguda-grave-hospitalizados.pdf).
- Ministério da Saúde (2026). Banco de dados da Síndrome Respiratória Aguda Grave (SRAG), 2019 a 2026. [Portal de Dados Abertos do SUS](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026).
- Naresh, V. S. e Reddi, S. (2025). Exploring the future of privacy-preserving heart disease prediction: a fully homomorphic encryption-driven logistic regression approach. *Journal of Big Data*, 12, 52. [DOI](https://doi.org/10.1186/s40537-025-01098-6).
- OpenFHE (2026). OpenFHE 1.6.1. [Versão 1.6.1](https://github.com/openfheorg/openfhe-development/releases/tag/v1.6.1).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, p. 2825–2830. [Artigo](https://jmlr.org/papers/v12/pedregosa11a.html).
- Riley, R. D. et al. (2024). Evaluation of clinical prediction models (part 2): how to undertake an external validation study. *BMJ*, 384, e074820. [DOI](https://doi.org/10.1136/bmj-2023-074820).
- Sarkar, E. et al. (2023). Privacy-preserving cancer type prediction with homomorphic encryption. *Scientific Reports*, 13, 1661. [DOI](https://doi.org/10.1038/s41598-023-28481-8).
