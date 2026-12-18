# Fidelidade e custo da inferência cifrada com CKKS-ML em modelos de mortalidade no SIVEP-Gripe

**Daniel Gonçalves**

Instituto de Tecnologia e Liderança (Inteli), São Paulo, Brasil

## Abstract

Would a hospital flag the same records if a service estimated mortality risk from encrypted inputs? We trained logistic regression, a decision tree and a random forest on 108,661 records of adults hospitalized with severe acute respiratory infection in Brazil in 2023. We compared the original models, their CKKS-ML adaptations in plaintext and encrypted inference on 222,303 records from 2024 and 2025. On the 2025 records, adapting the fifteen-field forest yielded 63 fewer alerts at a threshold of 0.2 but changed 173 classifications. Encryption preserved every adapted model’s classifications at all five thresholds. Local encrypted processing of 122,267 records in batches took 2.19 s for fifteen-field regression and 245.92 s for the corresponding forest. The study cannot establish benefit at admission.

## Resumo

Um hospital sinalizaria as mesmas fichas se um serviço calculasse o risco de óbito sobre dados cifrados? Treinamos regressão logística, árvore de decisão e floresta aleatória com 108.661 fichas de adultos hospitalizados com síndrome respiratória aguda grave (SRAG) no Brasil em 2023. Em 222.303 fichas de 2024 e 2025, comparamos os modelos originais, as versões adaptadas ao CKKS-ML em claro e a execução cifrada. Nas fichas de 2025, a adaptação da floresta de quinze campos reduziu o total de alertas em 63 no corte de 0,2, mas mudou 173 classificações. Nos cinco cortes, a execução cifrada manteve as classificações dos modelos adaptados. Processar localmente as 122.267 fichas de 2025 em lotes cifrados levou 2,19 s na regressão de quinze campos e 245,92 s na floresta correspondente. O benefício na admissão permanece desconhecido.

**Palavras-chave** — criptografia homomórfica, inferência cifrada, SIVEP-Gripe, avaliação temporal.

## 1. Introdução

Um hospital quer consultar um modelo de risco de óbito que outra instituição oferece apenas como serviço. Como manter os dados dos pacientes em sigilo? A criptografia homomórfica permite ao fornecedor aplicar o modelo a dados cifrados. Nessa etapa, chamada inferência, só o hospital pode decifrar a resposta.

O escore vai de zero a um e cresce com o risco estimado. No corte de 0,2, uma ficha com escore 0,19 fica abaixo do limiar e outra com 0,21 gera um alerta. Usamos cortes ilustrativos, sem indicação clínica.

Quanto a adaptação do modelo e a execução cifrada alteram os escores e as classificações? Quanto tempo o cálculo exige? Contamos as trocas em cada etapa e distinguimos as duas direções no corte de 0,2. Avaliamos ainda se incluir doenças prévias, ou comorbidades, ajuda a distinguir óbitos de curas.

## 2. Fundamentação e trabalhos relacionados

O esquema CKKS permite calcular com números cifrados e admite pequenas diferenças após a decifragem (Cheon et al., 2017). O CKKS-ML (Ferreira e Terada, 2026) adapta modelos treinados e usa a biblioteca OpenFHE (2026) para processar várias fichas por vez.

Naresh e Reddi (2025) usaram regressão logística com CKKS para prever doença cardíaca. Na classificação de câncer com BFV, Sarkar et al. (2023) mediram o tempo de uma consulta e o de centenas de casos. Aqui medimos o custo em lotes, que não informa a espera por uma resposta individual.

No sistema COPSE, com o esquema BGV, o cliente reúne os votos das árvores (Malik et al., 2021). Com TFHE, Frery et al. (2024) usaram seis bits nas entradas e nas folhas. Na base de câncer de mama de Wisconsin (WDBC), a acurácia média foi de 95,6% na floresta quantizada sob cifragem e 95,3% na convencional. Acurácias próximas podem esconder mudanças individuais. Por isso comparamos as fichas uma a uma.

Sarpatwar et al. (2021) substituíram conjuntos de árvores por redes neurais para uso com CKKS. A conversão afetou o desempenho, mas as classes da rede coincidiram em claro e sob cifragem. Testamos se essa concordância também ocorre ao preservar as árvores e reduzir a precisão das entradas.

No SIVEP-Gripe, Baqui et al. (2021) estudaram fatores associados à mortalidade por COVID-19 e Lages dos Santos et al. (2025) compararam doze modelos em crianças. Avaliamos adultos com SRAG nos anos seguintes ao treino. Para o relato e a avaliação dos modelos, consultamos Collins et al. (2024) e Riley et al. (2024), respectivamente.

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

Aplicamos os modelos aos anos seguintes sem novo treino. Exploramos 2024 e já conhecíamos as estatísticas de 2025 e o desempenho com sete campos. Antes de calcular os novos escores de 2025, registramos localmente a comparação entre as versões da regressão com quinze e sete campos quanto à capacidade de distinguir óbitos de curas. Publicamos o protocolo junto com os resultados no [notebook 06 de 11/12/2026](https://github.com/odanielaugusto/sivep-gripe-fhe/blob/b4cfdc812984b4e5be2fa0cdace030a5a9c2acf9/notebooks/06_avaliacao_temporal.ipynb). O histórico público não comprova a data do registro local. Comparamos ainda os primeiros semestres de 2025 e 2026 em claro.

Esperávamos que as comorbidades elevassem a área sob a curva ROC (AUC) da regressão em 2025. Em um par aleatório de fichas, uma de óbito e outra de cura, a AUC mede com que frequência o óbito recebe maior escore, com meio crédito por empate. A precisão média (AP) resume a concentração de óbitos ao percorrer a lista do maior para o menor escore. O Brier mede o erro quadrático médio entre o escore e o desfecho (0 ou 1). Para o intervalo de confiança (IC) de 95%, sorteamos 500 amostras de fichas com reposição, comparamos os modelos na mesma amostra sem novo treino e usamos os percentis 2,5 e 97,5 das diferenças.

Medimos a fração de todos os óbitos entre os 10% de fichas com maior escore em claro, com crédito proporcional aos empates na última vaga. Avaliamos a calibração comparando os riscos estimados com as frequências observadas de óbito.

### 3.3. Modelo de ameaça e execução cifrada

O hospital prepara e cifra as entradas, guarda a chave secreta e mantém a resposta decifrada em seu ambiente. O fornecedor detém o modelo em claro e recebe as entradas cifradas e as chaves de avaliação. Supomos que siga o protocolo, embora queira conhecer os dados. Excluímos adulteração de respostas, metadados e computadores comprometidos. Usamos notificações públicas.

Na regressão, o hospital decifra uma soma ponderada dos campos com uma constante e aplica a função sigmoide para obter o escore. A árvore devolve as proporções de cura e óbito no grupo final do treino, a folha. Na floresta, o serviço calcula a média dessas proporções sob cifragem. Ao contrário do que ocorre no COPSE, o hospital recebe só a média das dez árvores. Em ambos os casos, normaliza as proporções após decifrá-las e usa a de óbito.

Nas árvores, o hospital precisa conhecer a escala de cada entrada. Com três bits, aproxima cada valor por um de oito níveis e cifra os bits. Essa quantização pode mudar o ramo seguido na árvore. A escala revela os extremos usados na calibração, que reuniu 512 fichas sorteadas do treino e as fichas com os extremos de cada coluna, sem repetir índices. Testamos seis bits apenas em simulação.

A cifragem protege as entradas, mas não garante o sigilo do modelo. Com muitas consultas, o hospital pode estimar efeitos dos campos na regressão ou inferir limites entre folhas (Tramèr et al., 2016). Em outras bases, Sebestyen et al. (2026) imitaram parte das classificações de florestas consultando exemplos do treino. Imitar respostas não implica recuperar os parâmetros originais. Cifrar também o modelo com outra chave, como em Petrean e Potolea (2024), protege-o de um servidor externo. Permanece a questão do que o cliente aprende pelas respostas.

### 3.4. Comparações e tempos

Para cada ficha, comparamos o escore original ao da simulação do CKKS-ML em claro para medir o efeito da adaptação. Depois comparamos a simulação ao escore decifrado para isolar a execução cifrada. Medimos a diferença absoluta média (MAE), a maior diferença absoluta e as trocas de classe em cinco cortes de 0,1 a 0,5, em passos de 0,1. Um escore igual ou superior ao corte gera um alerta.

Agrupamos as fichas com o mesmo escore simulado nas árvores e verificamos se os intervalos dos escores decifrados de grupos consecutivos se sobrepunham. Em análise descritiva posterior, consultamos o desfecho das fichas que cruzaram o corte de 0,2 na adaptação das árvores de quinze campos em 2025.

Após explorar 2024, adotamos 10⁻⁵ (0,00001 na escala do escore) como referência de precisão numérica. Esperávamos MAE de adaptação acima de 10⁻⁵ para as árvores a três bits, diferença máxima de até 10⁻⁵ entre simulação e decifragem com concordância no corte de 0,5 e maior tempo de processamento sob cifragem.

Representamos hospital e fornecedor num Apple M1 (8 GB, macOS nativo), com CKKS-ML 0.1.0, OpenFHE 1.6.1, interface Python 1.6.1.0 e scikit-learn 1.9.1. Limitamos as bibliotecas numéricas a uma thread. Na execução integral usamos lotes de até 4.096 fichas, contra 1.024 no piloto de sete campos. Somamos os tempos por lote em uma passagem cifrada por configuração, com compilação e geração de chaves medidas à parte. Em claro, usamos a mediana de três passagens com lotes preparados.

Para regressão, árvore e floresta, o CKKS-ML usou 1, 5 e 7 níveis de multiplicação e dimensões de anel de 8.192, 16.384 e 32.768, respectivamente. A reprodução requer a distribuição de pesquisa 0.1.0 do CKKS-ML. O [repositório do estudo](https://github.com/odanielaugusto/sivep-gripe-fhe#como-reproduzir) identifica o arquivo pelo SHA-256.

## 4. Resultados

### 4.1. Efeito da adaptação e da execução cifrada

Na árvore de quinze campos, 287 das 122.267 fichas de 2025 passaram a gerar alerta no corte de 0,2 após a adaptação. Dessas, 43 tinham óbito registrado. Nenhuma ficha deixou de gerar alerta. Na floresta de quinze campos, o total caiu de 88.321 para 88.258. Houve óbito registrado em 9 das 55 fichas que entraram no grupo sinalizado e em 7 das 118 que saíram.

Cada uma das 222.303 fichas de 2024 e 2025 recebeu seis previsões cifradas, uma por modelo e conjunto de campos. Nas 1.333.818 previsões em 330 lotes, a maior diferença entre a simulação e o escore decifrado foi de 1,52 × 10⁻⁶ (Tabela 2). Nenhuma ficha mudou de classe nessa etapa nos cinco cortes ([notebook 07](https://github.com/odanielaugusto/sivep-gripe-fhe/blob/main/notebooks/07_ckks_comorbidades.ipynb)).

**Tabela 2. Modelos de quinze campos em execução integral. Adaptação compara o modelo original ao adaptado em claro. Execução compara o adaptado em claro ao decifrado. MAE indica a diferença média em valor absoluto. Os tempos abrangem todas as fichas de cada ano.**

| Ano e modelo | MAE da adaptação | MAE da execução | Máximo da execução | Em claro (s) | Cifrado (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024 · Regressão | 2,78 × 10⁻¹⁷ | 1,55 × 10⁻⁷ | 1,52 × 10⁻⁶ | 0,003 | 2,30 |
| 2024 · Árvore | 2,71 × 10⁻³ | 1,84 × 10⁻¹¹ | 1,28 × 10⁻¹⁰ | 0,004 | 27,81 |
| 2024 · Floresta | 4,65 × 10⁻⁴ | 1,54 × 10⁻¹¹ | 1,03 × 10⁻¹⁰ | 0,029 | 219,76 |
| 2025 · Regressão | 2,78 × 10⁻¹⁷ | 1,55 × 10⁻⁷ | 1,38 × 10⁻⁶ | 0,004 | 2,19 |
| 2025 · Árvore | 2,82 × 10⁻³ | 1,82 × 10⁻¹¹ | 1,22 × 10⁻¹⁰ | 0,005 | 31,76 |
| 2025 · Floresta | 4,62 × 10⁻⁴ | 1,55 × 10⁻¹¹ | 8,63 × 10⁻¹¹ | 0,036 | 245,92 |

Na árvore de sete campos, quantizar só a idade reproduziu todos os escores simulados e as 2.613 mudanças de folha de 2024. Em 2.333 fichas, 295 delas com óbito registrado, o escore caiu de cerca de 0,170 para 0,076 e deixou de gerar alerta no corte de 0,1. Nas outras 280, subiu de 0,108 para 0,287 (Figura 1).

![Mudanças de folha e erro após decifrar na árvore de sete campos](figuras/fidelidade-arvore.png)

**Figura 1. Árvore de sete campos, piloto de 2024. À esquerda, transições entre folhas após quantização a três bits. À direita, erro absoluto entre simulação e resultado decifrado nas 100.036 notificações. A linha tracejada indica a média.**

No piloto da árvore de sete campos, 30.514 fichas empataram no mesmo escore. Após decifrar, diferenças mínimas desfizeram empates e a AP passou de 0,34798 para 0,36003. Arredondar os escores a oito casas decimais restabeleceu os empates e a AP de 0,34798.

Os oito níveis de idade iam de 18 a 117 anos, em passos de cerca de 14,14 anos. Os indicadores binários não mudaram. Com quinze campos em 2025, 3.385 fichas mudaram de folha na árvore e 5.348 em pelo menos uma árvore da floresta. Mudar de folha só altera a classe se o escore cruzar o corte.

Na árvore de quinze campos em 2025, os oito grupos de escore simulado continuaram separados após decifrar. Não testamos a reconstrução do modelo pelo hospital.

Ao passar de três para seis bits, o número de níveis possíveis por entrada subiu de oito para 64. Na simulação de quinze campos de 2024, essa mudança zerou o MAE da adaptação da árvore. Na floresta, o MAE caiu de 0,0004655 para 0,0000409 e as mudanças de classe no corte de 0,2, de 146 para 15.

### 4.2. Onde foi gasto o tempo

Na regressão e na árvore, cifrar as entradas foi a etapa mais demorada. Na floresta, o maior custo foi o cálculo do fornecedor, com 186,447 dos 245,923 s. A Tabela 3 mostra os tempos para todas as fichas de 2025.

**Tabela 3. Tempo local em segundos para as 122.267 fichas de 2025, com quinze campos e 30 lotes por modelo. O total inclui também o trabalho da biblioteca fora das três etapas cronometradas.**

| Modelo | Cifrar entradas | Avaliar no serviço | Decifrar saída | Total |
| --- | ---: | ---: | ---: | ---: |
| Regressão | 1,995 | 0,057 | 0,112 | 2,190 |
| Árvore | 21,747 | 9,255 | 0,628 | 31,763 |
| Floresta | 58,061 | 186,447 | 1,224 | 245,923 |

A cifragem aumentou o tempo nos três modelos. Na WDBC, Frery et al. (2024, Tabela 1) relataram latências de 1,18 s na árvore e 30,74 s na floresta de 50 árvores. A floresta também custou mais aqui (Tabela 3). Nossos 31,76 s e 245,92 s correspondem a 30 lotes por modelo. Máquinas, cargas e modelos distintos impedem comparar a velocidade dos esquemas.

Parte da medição coincidiu com verificações de dados na máquina. O perfil `128_classic` indica a meta de 128 bits de segurança contra ataques clássicos. A cifragem é aleatória e os erros observados valem para as chaves e lotes usados.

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

A árvore manteve as mesmas divisões e não usou comorbidades. Na floresta, as novas colunas mudaram as variáveis candidatas a cada divisão. A diferença de AUC antes do arredondamento da tabela foi de −0,000359 (quinze menos sete campos, IC 95% de −0,001971 a 0,001215). O intervalo inclui zero e admite pequena perda ou pequeno ganho. O Brier aumentou 0,00091 (IC 95% de 0,00080 a 0,00104).

No primeiro semestre de 2025, a AUC da regressão de quinze campos foi de 0,6940, ante 0,6893 no mesmo período de 2026. A superestimação média passou de 1,38 para 3,96 pontos percentuais (Figura 2). Em 2026, o modelo estimou 24,44% de óbitos, frente a 20,48% observados entre as fichas de evolução conhecida. A fração com evolução desconhecida subiu de 5,09% para 9,01%.

![AUC e diferença entre média prevista e frequência de óbito por trimestre](figuras/avaliacao-temporal.png)

**Figura 2. Regressão em claro com sete e quinze campos. Cada ponto resume as notificações com evolução conhecida no respectivo trimestre. Diferenças positivas no segundo painel indicam superestimação média.**

## 5. Discussão e limitações

Com três bits, o MAE da adaptação das árvores superou 10⁻⁵. Após decifrar, o erro adicional máximo ficou abaixo de 10⁻⁵. Como em Sarpatwar et al. (2021), as classes do modelo adaptado se mantiveram. No corte de 0,5, nem a árvore nem a floresta geraram alertas em 2024 ou 2025. A concordância se manteve nos cortes menores, inclusive com alertas. Isso não garante a mesma fila de 10%, que depende dos empates e foi avaliada só em claro.

As fichas não registram quais informações estavam disponíveis na admissão. O SIVEP-Gripe permite atualizar uma ficha sem guardar o histórico de cada campo. Em 2024, 3.563 óbitos com datas interpretáveis ocorreram no dia da internação ou no seguinte. Em 10.271 fichas de óbito, a primeira digitação ocorreu após a data da morte. Mesmo entre as 30.270 fichas de 2025 digitadas até o dia seguinte à internação, a regressão de quinze campos estimou 24,63% de óbitos em média, diante de 19,23% registrados (AUC de 0,6829). No recorte de 105.011 fichas de SRAG explicitamente não adquirida no hospital, a AUC foi de 0,6923.

O preenchimento das comorbidades variou em 2025. A cada 100 campos, cerca de 57 traziam sim ou não nas fichas de evolução conhecida e 46 nas demais. Os intervalos por ficha não incorporam a correlação entre notificações da mesma pessoa ou do mesmo hospital. A comparação entre semestres é descritiva.

### 5.1. O que um hospital poderia verificar

No corte de 0,2, a floresta adaptada de quinze campos sinalizou 72,2% das fichas de 2025. Se cada alerta exigisse revisão, seriam mais de sete revisões a cada dez fichas. O saldo de 63 alertas a menos encobriu 173 trocas. Só a comparação ficha a ficha mostra quais casos perderam o alerta.

Propomos uma avaliação silenciosa de novos casos, sem exibir alertas à equipe (Tikhomirov et al., 2026). Comparar os três cálculos exigiria um ambiente de auditoria com acesso autorizado ao modelo e às fichas. Na consulta habitual, o serviço só devolveria a resposta cifrada.

O hospital definiria antes o momento da previsão, o corte, o prazo para observar óbitos e os limites de demora e falhas. Usaria só os dados disponíveis naquele momento e mediria o volume de alertas, a parcela de óbitos sinalizada e o tempo de resposta com fila e rede. Avaliar benefício exigiria comparar o atendimento com e sem o escore.

## 6. Conclusão

A execução cifrada preservou as classes dos modelos adaptados nos cinco cortes. A quantização das árvores mudou quais fichas geravam alerta. Por isso, o hospital precisa conferir as trocas ficha a ficha. Entre os modelos de quinze campos, a regressão teve a maior AUC em 2025 e o menor tempo cifrado. Seu benefício na admissão permanece em aberto.

## Referências

- Baqui, P., Marra, V., Alaa, A. M., Bica, I., Ercole, A. e van der Schaar, M. (2021). Comparing COVID-19 risk factors in Brazil using machine learning: the importance of socioeconomic, demographic and structural factors. *Scientific Reports*, 11, 15591. [DOI](https://doi.org/10.1038/s41598-021-95004-8).
- Cheon, J. H., Kim, A., Kim, M. e Song, Y. (2017). Homomorphic Encryption for Arithmetic of Approximate Numbers. *ASIACRYPT 2017*, p. 409–437. [DOI](https://doi.org/10.1007/978-3-319-70694-8_15).
- Collins, G. S. et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. [DOI](https://doi.org/10.1136/bmj-2023-078378).
- Ferreira, B. K. e Terada, R. (2026). *ckksml: encrypted inference for machine learning models with CKKS*. Versão 0.1.0. [Código-fonte](https://github.com/ckksml/ckksml).
- Frery, J. et al. (2024). Privacy-Preserving Tree-Based Inference with TFHE. *Mobile, Secure, and Programmable Networking*, p. 139–156. [DOI](https://doi.org/10.1007/978-3-031-52426-4_10). [Tabela 1](https://arxiv.org/pdf/2303.01254#page=14).
- Lages dos Santos, A. et al. (2025). Comparative performance of twelve machine learning models in predicting COVID-19 mortality risk in children: a population-based retrospective cohort study in Brazil. *PeerJ Computer Science*, 11, e2916. [DOI](https://doi.org/10.7717/peerj-cs.2916).
- Malik, R., Singhal, V., Gottfried, B. e Kulkarni, M. (2021). Vectorized Secure Evaluation of Decision Forests. *Proceedings of PLDI*. [DOI](https://doi.org/10.1145/3453483.3454094).
- Ministério da Saúde (2023). SIVEP-Gripe. Dicionário de dados da ficha de registro individual de casos de síndrome respiratória aguda grave hospitalizados, 25 de maio de 2023. [Dicionário de dados](https://www.cevs.rs.gov.br/upload/arquivos/202506/10100002-dicionario-de-dados-casos-de-sindrome-respiratoria-aguda-grave-hospitalizados.pdf).
- Ministério da Saúde (2026). Banco de dados da Síndrome Respiratória Aguda Grave (SRAG), 2019 a 2026. [Portal de Dados Abertos do SUS](https://dadosabertos.saude.gov.br/dataset/srag-2019-a-2026).
- Naresh, V. S. e Reddi, S. (2025). Exploring the future of privacy-preserving heart disease prediction: a fully homomorphic encryption-driven logistic regression approach. *Journal of Big Data*, 12, 52. [DOI](https://doi.org/10.1186/s40537-025-01098-6).
- OpenFHE (2026). OpenFHE 1.6.1. [Versão 1.6.1](https://github.com/openfheorg/openfhe-development/releases/tag/v1.6.1).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, p. 2825–2830. [Artigo](https://jmlr.org/papers/v12/pedregosa11a.html).
- Petrean, D.-E. e Potolea, R. (2024). Random forest evaluation using multi-key homomorphic encryption and lookup tables. *International Journal of Information Security*. [DOI](https://doi.org/10.1007/s10207-024-00823-1).
- Riley, R. D. et al. (2024). Evaluation of clinical prediction models (part 2): how to undertake an external validation study. *BMJ*, 384, e074820. [DOI](https://doi.org/10.1136/bmj-2023-074820).
- Sarkar, E. et al. (2023). Privacy-preserving cancer type prediction with homomorphic encryption. *Scientific Reports*, 13, 1661. [DOI](https://doi.org/10.1038/s41598-023-28481-8).
- Sarpatwar, K. et al. (2021). Efficient Encrypted Inference on Ensembles of Decision Trees. *Preprint*. [arXiv:2103.03411](https://arxiv.org/abs/2103.03411).
- Sebestyen, H. et al. (2026). Security Evaluation of Classical Machine Learning Models Under Poisoning, Evasion, and Model Extraction Attacks. *Applied Sciences*, 16, 8918. [DOI](https://doi.org/10.3390/app16188918).
- Tikhomirov, L. et al. (2026). A scoping review of silent trials for medical artificial intelligence. *Nature Health*, 1, p. 532–554. [DOI](https://doi.org/10.1038/s44360-025-00048-z).
- Tramèr, F. et al. (2016). Stealing Machine Learning Models via Prediction APIs. *USENIX Security 16*. [Artigo](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/tramer).
