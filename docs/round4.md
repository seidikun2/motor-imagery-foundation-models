# MI-12 · Rodada 4

Na raiz do projeto, com o índice e as gravações da rodada 3 disponíveis, execute

```bash
uv run --locked python -m motor_imagery.round4
```

O modo `--plan-only` confere o índice sem treinar. Use `--master arquivo.csv`
para outro índice e `--output pasta` para outra saída. Mantenha o disco montado
e use um processo por diretório. A execução em CPU pode demorar muitas horas.
Para o índice atual, planeje cerca de 3,3 GB de EEG processado em cache e até
3,2 GB temporários para os embeddings de um bloco Base, além de pesos,
relatórios, cache de outras versões e margem de segurança.

## Referência temporal

Na rodada 3 estudamos a janela exploratória de 0 a 1 s após 769/770, escolhida
após a rodada 2. Essa atividade pode refletir a pista visual. O evento 768
marca o começo do ensaio no protocolo observado e pode anteceder a pista.
Adotamos o 781 subsequente como referência operacional da fase de possível
controle. A latência fisiológica de início da imagética é desconhecida.
No controle com barras a janela pode incluir resposta visual ao feedback.
O significado do evento em cada condição requer confirmação no protocolo.

| Janela | Referência | Intervalo em segundos |
|---|---|---|
| start250 (principal) | 781 | [0,25, 1,25) |
| start0 | 781 | [0, 1) |
| start500 | 781 | [0,50, 1,50) |
| cue | pista 769/770 | [0, 1) |

O leitor busca um único 781 posterior à pista por tentativa. Respeita a
próxima pista, 768, 800 e descontinuidades. O atraso de 250 ms é uma
hipótese exploratória. Cada janela é processada isoladamente com os mesmos
14 canais, interpolação de até dois canais, referência média, rejeição de
50/60 Hz, filtro 0,1–75 Hz e 200 Hz da [rodada 3](round3.md). Excluímos
canais com intervalo interquartil nulo rejeitando a tentativa inteira.
Antes de treinar, mantemos apenas tentativas válidas em todas as janelas
solicitadas, pela identidade original e com rótulos concordantes. Isso pode
alterar a cobertura da janela cue em relação à rodada anterior.

## Desenho

Mantemos os dias pareados Trn1 e BarTrn1 de desenvolvimento, reservando o
quinto final arredondado para cima por pessoa. Não há seleção pela acurácia.

- LOSO treina em Trn1 dos demais participantes e testa em cada dia Trn1
  elegível do participante reservado. Todas as sessões dele ficam fora do
  ajuste. Para limitar custo e desequilíbrio, sorteamos sem reposição até
  64 tentativas por classe por doador, reunindo seus dias de desenvolvimento,
  com classes balanceadas, mínimo de duas por classe e semente 42. Esse limite
  é configurável por `--cap`. A possível exposição no pré-treino é incerta.
- Previous_to_Trn usa o dia pareado imediatamente anterior da mesma pessoa
  para treinar em Trn1 e testar em Trn1. Trn_to_Bar transfere de Trn1 para
  BarTrn1 do mesmo dia. Usam todo o treino comum disponível quando há pelo
  menos duas tentativas por classe. Todo teste exige ambas as classes.
- O contraste principal exploratório é Tiny pré-treinado menos a média das
  três inicializações aleatórias de Tiny em LOSO, start250. Sementes 42, 43
  e 44 inicializam separadamente cada porte (XTiny, Tiny, Small, Base).
  Encoders congelados usam escala robusta por tentativa e canal, corte em ±20
  e concatenação dos 28 tokens de EEG do bloco 3. É uma profundidade absoluta
  comum, com dimensões diferentes. Comparar portes inclui o efeito da dimensão
  da entrada. Padronização e regressão logística são ajustadas só no treino,
  com OAS-TS-LR e PSD-LR como referências convencionais.
- Há 18 modelos por janela. Para um teste menor use `--sizes tiny --windows
  start250 --seeds 42 43`. O modo `--random-only` omite os pesos publicados.
  O Tiny mantém a revisão da rodada 2. Os outros portes fixam o SHA do Hub na
  primeira obtenção em `$HF_HOME/motor_imagery/round4/`. Para pesos oficiais
  locais use `--weights pasta` com subpastas xtiny, tiny, small e base,
  cada uma contendo config.json e model.safetensors. Consulte a [licença](ubm.md).

## Resultados

O processo atualiza `results/MI-12-round4/<execução>/report.zip` após cada
modelo e janela com resultados. Repita o comando para retomar. O cache valida
código, índice, entradas de desenvolvimento, configurações, versões, partições
e hashes dos pesos. Falhas de carregamento ficam explícitas e não são
substituídas por pesos aleatórios. Verifique a saída parcial e o código de saída.

- summary.json registra blocos, falhas, cobertura, atrasos observados do 781,
  versões e custos. A extração inclui passagem completa do encoder em CPU com
  lotes de até 16. A memória máxima em KiB no Linux é cumulativa do processo.
  Custos recuperados do cache refletem o cálculo original.
- group.csv traz acurácia balanceada de 0 a 1, média por dia dentro da pessoa
  e depois entre pessoas. A média aleatória exige todas as sementes nos
  mesmos dias. seed_sd é o desvio padrão entre médias de grupo por semente.
- paired.csv compara cada pré-treinado com o aleatório médio do mesmo porte,
  com Tiny pré-treinado e com OAS-TS-LR. timing.csv compara janelas do mesmo
  modelo. A diferença é sempre a primeira estimativa menos a referência,
  nos mesmos dias e participantes. IC de 95% pontuais com 2.000 reamostragens
  de participantes para n ≥ 3, sem correção por multiplicidade. Em LOSO os
  treinos se sobrepõem. Os intervalos são descritivos.

Mantenha privados os demais arquivos, inclusive cache, chaves, manifestos,
erros, previsões e partições. Os índices em folds.json apontam para as
tentativas comuns de cada sessão. selection mapeia sua ordem para as
tentativas válidas no cache de cada janela.
