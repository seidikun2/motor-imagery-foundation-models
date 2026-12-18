# Roteiro de desenvolvimento

A [etapa 2](docs/datasets.md) tem implementação e testes sintéticos. A validação em gravações reais continua pendente. As etapas 3 a 14 são planejadas. Cada linha especifica o que inspecionar para aceitar uma etapa. Registrar separadamente falhas, verificações indisponíveis e testes executados. Dados sintéticos servem para verificar software. Evidência científica requer dados reais e os controles definidos em [Perguntas de pesquisa](RESEARCH_QUESTIONS.md).

| Etapa | Entrega | Verificação e evidência de aceite |
|---|---|---|
| 0 · Inspeção e planejamento | Inventário do repositório, protótipo se disponível, fontes oficiais do UBM e Stieger, hipóteses e riscos | Identificar fontes consultadas, lacunas de acesso, disponibilidade de checkpoints e incerteza sobre exposição no pré-treinamento. Distinguir hardware remoto do laptop. |
| 1 · Infraestrutura Python | Pacote, dependências, proteção de arquivos, diagnóstico e teste mínimo do Tiny | Verificar dependências e executar testes. Inspecionar diagnóstico local. Confirmar carregamento de pesos oficiais e saída finita para EEG sintético com coordenadas válidas. Identificar explicitamente qualquer bloqueio desse teste. |
| 2 · Datasets | Leitores WAP e Stieger, download seletivo retomável de Stieger, esquema comum e pré-processamento configurável | Conferir com arquivos de origem eventos, unidades, posições, lateralidade, runs, duração, feedback, artefatos e comportamento. Testar retomada, integridade e janelas válidas. Emitir contagens de inclusão e exclusão. Validar separadamente cada dataset disponível. |
| 3 · Baselines | CSP com seis componentes e LDA ou SVM linear, OAS no espaço tangente com LDA, SVM linear, SVM RBF ou regressão logística, MDM e potência espectral com regressão logística | Testar os oito modelos com sinal conhecido e controle nulo. Verificar isolamento dos ajustes por fold e tratamento de amostras insuficientes. |
| 4 · Tiny congelado | Extração em lotes, sondas lineares, controle aleatório e representações por camada | Confirmar encoder congelado e em avaliação, equivalência entre lotes e ordem real dos tokens antes de comparar média, achatamento e agregações espaciais ou temporais. |
| 5 · Benchmark | Medições de recursos, cache incremental e retomada (RQ7) | Comparar execuções fria e aquecida. Interromper e retomar sem duplicação. Invalidar cache por mudanças de entrada, pesos, versão, transformação ou ajuste dependente do treino. |
| 6 · Intra e intersessão | E01, E02 e calibração E04 (RQ1, RQ2, RQ4) | Reproduzir divisões salvas, testar ausência de tentativas compartilhadas, confirmar ordem prospectiva e teste fixo entre sementes e tamanhos. Inspecionar métricas por sessão e curvas de calibração. |
| 7 · Interpretabilidade | Perturbações espaciais, temporais e espectrais (RQ5) | Localizar sinal sintético conhecido e verificar sensibilidade ao método e à randomização. Adicionar gradientes e atenção apenas quando compatíveis, testando equivalência de classificadores diferenciáveis. |
| 8 · Validação neurofisiológica | Welch, potência absoluta e relativa, ERD/ERS, tempo-frequência, lateralização, padrões CSP e transformação de Haufe quando aplicável (RQ5) | Recuperar frequências e lateralidade conhecidas em testes. Conferir baseline, escalas, bandas preservadas pelo filtro e concordância com mapas do modelo por participante. |
| 9 · Escala do UBM | Avaliar XTiny, Small e Base disponíveis frente ao Tiny (RQ7) | Registrar revisão, licença, tamanho, custo e eventuais limites de memória. Comparar em hardware e divisões comuns. |
| 10 · Entre participantes | E03 e extensão da calibração a novos participantes (RQ3, RQ4) | Demonstrar exclusão integral do participante no treino LOSO e separar calibração de teste. Inspecionar distribuição de desempenho individual. |
| 11 · Geometria e evolução | Sondas por camada, similaridade, dispersão e E06 (RQ6, RQ9) | Conferir grupos e classes identificáveis em cada sonda, correspondência das tentativas e cronologia dos desfechos. Inspecionar curvas longitudinais e controles permutados. |
| 12 · Entre datasets | E05 nas duas direções, com e sem calibração e alinhamento (RQ8) | Auditar canais e eventos comuns, separar cenários indutivos e transdutivos e rastrear dados usados em cada ajuste. Publicar comparações agregadas. |
| 13 · Ajuste fino | Descongelamento parcial e, se viável, completo | Verificar gradientes por camada, reinicialização dos pesos por fold e escolha de épocas em validação interna. Comparar com encoder congelado nas mesmas divisões. |
| 14 · Síntese | Estatística por participante, figuras e relatório (RQ1–RQ9) | Reproduzir tabelas e figuras a partir dos registros. Conferir efeitos, intervalos, multiplicidade, limitações, anonimização, rótulos em inglês e exportação PNG a 300 dpi ou mais, PDF e SVG. |

## Condições para avançar

- Antes de iniciar uma análise real, verificar a procedência, o uso autorizado, a qualidade do sinal e a compatibilidade das janelas com cada protocolo. Registrar ausências sem preencher informações desconhecidas.
- Preservar dados originais e resultados prévios. Manter localmente configuração, versões, commit, revisão dos pesos, sementes, inclusões, exclusões, divisões, tempos e recursos de cada execução.
- Reaproveitar resultados somente quando a transformação for idêntica e o ajuste não tiver acesso ao teste. Se houver seleção de modelos ou parâmetros, validar dentro do treino.
- Manter dados, metadados individuais, pesos e artefatos derivados fora do Git. Usar apenas exemplos sintéticos nos testes versionados.
