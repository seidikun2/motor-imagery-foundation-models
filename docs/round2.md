# Segundo benchmark integrado do WAP

Execute na raiz do repositório, com o índice original em
`results/wap-index/candidates.csv` e o disco dos GDF montado.

```bash
uv run --locked python -m motor_imagery.round2
```

O comando inclui todos os participantes elegíveis. Aceita `--master` para outro
índice e `--output` para outra pasta. A opção `--plan-only` apenas conta os
participantes e dias planejados. O padrão executa a análise completa.

## Desenho exploratório

O objetivo é localizar diferenças de decodificação entre representações de EEG.
O contraste primário é Tiny pré-treinado menos Tiny aleatório na última camada,
média global, Trn1 intrassessão por tentativa, janela early_cue, 5–35 Hz,
referência original. OAS-TS-LR é o comparador convencional pareado. As demais
combinações são exploratórias. Não escolha o maior valor da grade como estimativa
confirmatória. Os intervalos são pontuais, sem correção para múltiplas comparações.

Ordenamos os dias comuns a Trn1 e BarTrn1 (inclui BarTr1) por pessoa e data.
Retiramos da seleção os três primeiros dias do piloto e reservamos os últimos
20%, arredondados para cima, para avaliação prospectiva posterior. Entre os
restantes, usamos o primeiro, o central inferior e o último, denominados
early, middle e late. É preciso haver três datas distintas nessa faixa. A fase
late é o fim do desenvolvimento. A seleção antecede o controle de qualidade.
Não há substituição de sessões com falhas.

1. Trn1 e BarTrn1 intrassessão usam runs inteiros quando viável ou até cinco
   folds por tentativa, apresentados separadamente.
2. Trn_to_Bar treina em Trn1 e testa em BarTrn1 do mesmo dia. É transferência
   retrospectiva. O índice não identifica o classificador online.
3. Trn_first_to_later treina no primeiro dia selecionado desta rodada e testa
   separadamente nos dois posteriores. Não usa sessões futuras para ajustar o treino.

Para cada comparação, todos os modelos usam as mesmas tentativas e divisões.
Ajustes de CSP, referência tangente, escalonamento e classificação usam apenas
o treino. As janelas são experiências separadas, com exclusões próprias. Uma
mesma tentativa pode ocorrer em várias experiências. Não some as contagens
das configurações nem trate esses resultados como observações independentes.

## Grade e controles

| Janela | Segundos relativos à pista | Interpretação |
|---|---|---|
| pre | [−1, 0) | Controle anterior à pista |
| onset | [0, 1) | Pode incluir resposta à pista visual |
| early_cue | [0,25, 1,25) | Referência do piloto |
| mixed | [0,5, 2) | Pode atravessar o início do controle |
| late | [1, 3) | Possível feedback |
| extended | [2, 4) | Possível feedback |

Cada janela é isolada antes de filtrar. O próximo marcador 781 sinaliza
possível exposição ao feedback, sem estabelecer sua duração ou comprovar
controle ativo. Confira o protocolo, sobretudo em Trn1. As janelas não são
misturadas na agregação. Compare coberturas antes de interpretar diferenças.

Mantemos os 14 canais e a regra de interpolação do [piloto](pilot.md).
O processamento cruza referência original ou média com Butterworth de quarta
ordem de fase zero em 5–35, 8–30 ou 0,1–75 Hz. A última opção inclui rejeita-faixa
em 50 e 60 Hz. Aproxima a banda do pré-treino. Uma janela de 1–2 s limita
a interpretação das frequências mais baixas e pode ter efeitos de borda.
A reamostragem polifásica para 200 Hz produz 200, 300 ou 400 amostras.

São 36 combinações por participante. Cada uma compara os [oito classificadores
convencionais](benchmark.md), o controle baseado na máscara de interpolação,
PSD com treino embaralhado e 18 sondas lineares do Tiny. O Tiny congelado usa
mediana e intervalo interquartil por canal e tentativa, com corte em ±20.
Os blocos 3 e 6 usam a saída residual e o 12 inclui a normalização final.
Excluímos tokens de registro. Para cada camada comparamos média global,
média temporal mantendo os canais e achatamento completo. Cada representação
alimenta padronização e regressão logística. O controle aleatório segue as
mesmas operações. O uso de um mesmo probe não iguala as dimensões das entradas.

Na configuração de referência (early_cue, 5–35, original), repetimos 99 vezes
o ajuste com permutação de rótulos para PSD-LR e as duas sondas L12-global
em cada experimento. Preservamos margens por run e fold. Na validação cruzada
cada repetição usa uma rotulagem consistente entre folds. Na transferência,
embaralhamos o treino e preservamos os alvos de teste. O resumo apresenta
média e percentil 95 da distribuição nula. São diagnósticos descritivos.
`--permutations` muda o número de repetições. A semente base é 42.

## Pesos e retomada

O comando prioriza o cache local do Hugging Face e solicita os dois arquivos
da revisão do [Tiny oficial](ubm.md) usada no piloto se necessário.
A revisão é `ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769`. Se o download falhar,
use `--tiny /pasta/local` com config.json e model.safetensors. O modo explícito
`--tiny random` serve apenas para testar a infraestrutura sem pesos publicados.
As representações de participantes são processadas localmente.

Repita o comando para retomar. Cada bloco completo cobre uma pessoa, janela,
banda e referência. O cache valida os hashes do índice, gravações selecionadas,
código, pesos e configuração. Erros de leitura, extração ou modelo ficam em
arquivos privados separados e o bloco será tentado novamente. A retomada
recria os relatórios em pasta datada. Não execute duas cópias na mesma saída.

## Como ler o resultado

Em `results/wap-round2/<execução>/report.zip` ficam somente tabelas agregadas.

- `summary.json` contém configurações, qualidade e erros por combinação,
  controles de permutação e resultados globais na configuração de referência.
- `group.csv` contém a grade completa por fase e global. A acurácia balanceada
  usa escala de 0 a 1. Primeiro calculamos a média dos dias de cada pessoa.
- `paired_differences.csv` traz Tiny pré-treinado menos controle aleatório ou
  OAS-TS-LR nas mesmas avaliações bem-sucedidas. Valores positivos favorecem
  o pré-treinado. Os IC de 95% usam 2.000 reamostragens de pessoas, com pelo
  menos três participantes. Confira n e n_days em cada linha.

Guarde localmente os demais arquivos, inclusive participants.csv,
paired_participants.csv, plan.json, manifest.jsonl e o cache com chaves,
exclusões, horários relativos, pesos identificados por hash no relatório,
partições, previsões e erros. Os índices das partições seguem a ordem
das tentativas sem exclusões da sessão correspondente.
