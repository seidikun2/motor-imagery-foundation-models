# Perguntas de pesquisa

O objeto inicial é a decodificação de imagética motora da mão esquerda ou direita a partir de EEG. As hipóteses abaixo são propostas para planejamento. Antes de abrir os conjuntos de teste, registrar por escrito o contraste principal, a população elegível, as exclusões, a janela temporal, as sementes e o plano de análise. O [roteiro](ROADMAP.md) indica quando cada pergunta poderá ser investigada.

## Protocolos compartilhados

| ID | Desenho | Unidade reservada para teste |
|---|---|---|
| E01 | Intrassessão | Runs ou blocos completos. Se inviável, validação cruzada estratificada agrupada por tentativa. |
| E02 | Entre sessões | Treinar na primeira sessão disponível de cada participante e testar separadamente nas posteriores. Avaliar também treino cumulativo e na sessão anterior. Distinguir a matriz exploratória sessão × sessão da previsão prospectiva. |
| E03 | Entre participantes | Reservar um participante por vez, incluindo todas as suas sessões (LOSO), dentro de cada dataset. |
| E04 | Calibração | Fixar o teste antes de subamostrar o treino. Usar 1, 2, 5, 10, 20 e 40 tentativas por classe e todo o treino, repetindo com sementes pareadas. Registrar ajustes inviáveis e tamanhos indisponíveis. |
| E05 | Entre datasets | Stieger → WAP e WAP → Stieger. Separar teste e eventual calibração no destino. Avaliar transferência direta, calibração e alinhamentos euclidiano e riemanniano em condições distintas. |
| E06 | Longitudinal | Ordenar sessões de cada participante. Para previsão de evolução, reservar sessões futuras e usar apenas informação anterior ao desfecho. |

Separar tentativas antes de gerar janelas. Todas as janelas de uma tentativa permanecem juntas e produzem uma predição agregada por tentativa. Usar as mesmas divisões e tentativas elegíveis nos contrastes pareados. Ajustar normalização aprendida, CSP, referência do espaço tangente, PCA e classificadores somente no treino. Para selecionar hiperparâmetros, usar validação interna aninhada que preserve os grupos e a ordem temporal aplicáveis.

O contraste inicial proposto compara UBM Tiny congelado com média global dos tokens e regressão logística a covariâncias OAS no espaço tangente com a mesma família de classificador. Comparar também com CSP e potência espectral. Separar o efeito da representação do efeito do pré-processamento por meio de uma análise com entrada harmonizada, quando compatível com o encoder. Incluir encoder aleatório equivalente quando a implementação oficial permitir.

## Hipóteses e evidências previstas

### RQ1 · Desempenho

**Hipótese.** O Tiny congelado supera a referência OAS na classificação intrassessão.

**Teste.** Em E01, calcular por participante a diferença de acurácia balanceada entre os métodos, agregando primeiro as sessões. Mostrar a distribuição das diferenças e o intervalo de confiança do efeito médio em *Within-session performance*.

### RQ2 · Generalização temporal

**Hipótese.** O Tiny sofre menor queda de desempenho com a distância entre treino e teste do que OAS.

**Teste.** Em E02, comparar as inclinações da acurácia balanceada em função dos dias desde o treino. Se datas forem indisponíveis, usar a ordem das sessões e explicitá-la no eixo. Medir também a deriva dos centroides por classe em relação à dispersão no treino, mantendo fixa a transformação. Produzir *Session generalization matrix* e *Performance decay*.

### RQ3 · Generalização entre indivíduos

**Hipótese.** Sem calibração no indivíduo reservado, o Tiny apresenta maior acurácia balanceada que OAS.

**Teste.** Em E03, comparar diferenças pareadas por participante reservado. Quantificar a perda em relação à calibração individual em tentativas de teste idênticas quando isso for viável. Exibir os pontos individuais em *Held-out participant performance*.

### RQ4 · Eficiência amostral

**Hipótese.** O Tiny requer menos tentativas por classe que OAS para atingir um limiar de acurácia balanceada definido previamente.

**Teste.** Em E04, estimar o menor tamanho avaliado que atinge o limiar na média das sementes. Informar a fração que não o atinge e a cobertura de ajustes válidos. Na comparação das curvas, limitar a área sob a curva ao intervalo de tamanhos comum aos métodos. Mostrar *Calibration curves* com o treino completo identificado separadamente.

### RQ5 · Interpretabilidade neurofisiológica

**Hipótese.** Nas tentativas com dessincronização contralateral mais intensa em mu e beta, o modelo é mais sensível à perturbação dos canais sensório-motores contralaterais.

**Teste.** Em E01 e E02, estimar ERD/ERS com referência pré-evento válida e comparar a redução no escore da classe-alvo ao perturbar canais contralaterais e ipsilaterais, invertendo os lados conforme a mão. Verificar a disponibilidade de C3, Cz e C4. Medir concordância intraindividual por correlação de postos e avaliar estabilidade entre sessões. Exibir *Sensorimotor lateralization* e *Time–frequency sensitivity*. Testar perturbações alternativas, pesos aleatórios, rótulos permutados e sinais sintéticos conhecidos. Oclusões podem gerar entradas fora da distribuição e atenção isolada não demonstra causalidade.

### RQ6 · Estrutura das representações

**Hipótese.** Camadas distintas variam na quantidade de informação linearmente decodificável sobre tarefa, participante, sessão, dataset e condição.

**Teste.** Aplicar sondas lineares por camada com acurácia balanceada relativa a uma referência por permutação. Para identidade, reter sessões dos mesmos participantes. Para sessão, reter runs das mesmas sessões. Para dataset, reter participantes de ambos os datasets. Testar classe e condição em grupos independentes que mantenham os rótulos no treino. Declarar contrastes não identificáveis quando fatores coincidirem. Complementar com separação entre centroides, dispersão, dimensionalidade efetiva e CKA sobre as mesmas tentativas. Exibir *Layer-wise decoding* e *Representation similarity*. PCA e UMAP são exploratórios.

### RQ7 · Escalabilidade

**Hipótese.** O ganho marginal de acurácia balanceada por aumento de latência diminui com o porte do UBM.

**Teste.** Em E01 e E02, comparar apenas checkpoints verificáveis entre XTiny, Tiny, Small e Base. Fixar hardware, precisão, tamanho de lote e entrada. Medir parâmetros, latência por tentativa, vazão, picos de RAM e VRAM e armazenamento. Separar carregamento, extração, ajuste e inferência com e sem cache. Exibir a fronteira de Pareto em *Performance versus inference cost*. Se houver menos de três portes comparáveis, limitar a análise a diferenças de custo e desempenho.

### RQ8 · Transferência entre datasets

**Hipótese.** A perda de acurácia balanceada em relação ao treino no próprio destino é menor para o Tiny do que para OAS.

**Teste.** Em E05, usar a mesma montagem comum, referência temporal comparável e teste fixo no destino. Estimar a diferença das perdas por participante em cada direção e o ganho após calibração. Separar análises indutivas das transdutivas que utilizam sinais do teste sem rótulos. Exibir *Cross-dataset transfer*. Documentar diferenças de protocolo, equipamentos e possível exposição no pré-treinamento antes de interpretar transferência.

### RQ9 · Aprendizagem longitudinal

**Hipótese.** O aumento intraindividual da separabilidade das classes se associa a melhora posterior do controle da BCI.

**Teste.** Em E06, usar representações fixas e medir a distância entre centroides relativa à dispersão intraclasse. Relacionar a mudança nessa medida à mudança na taxa de acerto na sessão seguinte, ajustando pelo desempenho prévio e pela ordem da sessão. Registrar erros e timeouts separadamente e fixar o denominador antes da análise. Considerar efeitos mistos por participante quando houver medidas suficientes. Exibir *Longitudinal trajectories*. Limitar a análise a protocolos com comportamento observado e comparável.

## Inferência e apresentação

A métrica principal de decodificação é a acurácia balanceada. Reportar também acurácia, ROC AUC, kappa de Cohen, F1 e matriz de confusão, explicitando classe positiva, suporte e métricas indefinidas. A unidade independente é o participante. Janelas, folds e sementes não aumentam o número de indivíduos. Usar diferenças pareadas e intervalos de confiança de 95% por reamostragem de participantes, preservando medidas repetidas. Definir famílias de comparações e correções antes dos testes. Em mapas, considerar permutações por clusters com vizinhança justificada. Não selecionar camadas, janelas ou modelos pelo desempenho no teste final.
