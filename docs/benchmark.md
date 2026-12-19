# Etapa 3 · Classificação intrassessão

O objetivo é medir a decodificação de esquerda e direita em tentativas reservadas
dentro de cada sessão. Os oito modelos usam as mesmas divisões. A execução é
local em CPU. Nenhum sinal ou resultado é enviado ao GitHub. Trabalhe na raiz
do repositório, com `uv sync --locked` concluído.

## WAP primeiro

Para os GDF originais, gere o [inventário WAP](datasets.md) e confira as
condições, os eventos e a interpretação de cada arquivo como run antes do lote.

```bash
uv run --locked python -m motor_imagery.benchmark wap --all --master results/wap-index/candidates.csv
```

Se já tiver um CSV compatível configurado, use a descoberta automática.

```bash
uv run --locked python -m motor_imagery.benchmark wap --all
```

O comando procura `wap_master` em `configs/local.yaml`. Na ausência dessa chave,
reconhece `data/wap/final_master.csv` ou o caminho do protótipo sob a pasta
Área de trabalho ou Desktop. Se houver ambiguidade, indique o CSV explicitamente
com `--master "/caminho/para/final_master.csv"`. Os caminhos relativos dentro
da tabela partem da pasta do CSV. Não é necessário mover os FIF.

O inventário percorre todas as pessoas, condições e datas disponíveis. Preserva
zeros iniciais do identificador. Cada par pessoa e condição tem sua própria
numeração cronológica de sessões, iniciada em 1. Cada `recording_id` é tratado
como run. Trn1 (malha aberta) e BarTrn1 (controle das barras com classificador
treinado em Trn) são avaliados separadamente. BarTr1 é alias de BarTrn1.
O benchmark intrassessão não reproduz o classificador online nem mede
transferência de Trn para BarTrn. Confirme se todos os tipos do master
representam imagética manual. Para restringir o lote a condições específicas:

```bash
uv run --locked python -m motor_imagery.benchmark wap --all --conditions Trn1 BarTrn1
```

Use `--subjects 01 02` no lugar de `--all` para uma seleção literal. Com
`--sessions 1 2`, cada sessão pedida é procurada em cada par selecionado.
Erros estruturais, como arquivos físicos reutilizados ou datas inválidas,
interrompem o inventário. Um arquivo ausente falha apenas na respectiva sessão.
Veja os [campos e validações dos leitores](datasets.md).

O [perfil WAP](../configs/wap_baseline.yaml) usa a anotação 769 ou 770 como
zero, janela [0,5, 2) s, Butterworth 5–35 Hz de fase zero e 200 Hz.
Usa todos os EEG válidos e remove os marcados ruins sem estimar uma montagem
pela interseção dos runs. Os runs precisam ter canais idênticos na mesma ordem.
Se necessário, defina previamente uma lista fixa em `channels` em um perfil
local e use `--profile configs/wap.local.yaml`. Confira a montagem, o significado
dos eventos e a origem do reparo antes de interpretar os resultados. Se já houve
a filtragem desejada, use `bandpass_hz: null` nesse perfil local para evitar
repeti-la. Um reparo calculado com a sessão inteira limita inferências sobre uso
prospectivo. Não há reparo novo de gravações originais nesta etapa.

## Stieger

Para todos os 62 identificadores do estudo, mantenha a sessão 1 do piloto.
Confira o espaço disponível antes da transferência de dezenas de GB.

```bash
uv run --locked python -m motor_imagery.benchmark stieger --all --sessions 1 --time-origin target --download
```

Sem `--download`, a execução exige arquivos locais. `--directory` substitui
`stieger_root` de `configs/local.yaml` ou o padrão `data/stieger`. Os MAT com
manifesto são verificados também em cache. Não se substitui uma sessão ausente
por outra. O [perfil Stieger](../configs/stieger_interpolate.yaml) usa a
mesma banda e janela do WAP com interpolação dos EEG marcados. O argumento
`target` adota a hipótese temporal do piloto. Confira `control_offset_s` e
erros de coerência para novas sessões. Um efeito da pista visual pode participar
da classificação. A diferença entre protocolos impede atribuir diferenças de
desempenho apenas aos participantes.

## Modelos e validação

Os modelos recebem EEG em volts e o convertem para µV internamente. A semente
padrão é 42. A classe positiva é mão direita. Não há busca de hiperparâmetros.
Os ajustes de CSP, referência tangente, escala e classificação ocorrem somente
no treino de cada fold. Nenhuma sessão é escolhida pelo desempenho.

| Modelos | Representação e classificação |
|---|---|
| CSP-LDA, CSP-SVM | CSP do MNE com seis componentes solicitados, regularização OAS e log da potência. LDA ou SVM linear. |
| OAS-TS-LDA, OAS-TS-SVM, OAS-TS-RBF, OAS-TS-LR | Covariância OAS por tentativa e espaço tangente com referência riemanniana do treino. LDA, SVM linear, SVM RBF ou regressão logística. |
| MDM | Covariâncias OAS e distância à média riemanniana de cada classe. |
| PSD-LR | Welch com janela Hann de até 1 s e sobreposição de 50%. Log da potência absoluta por canal em mu [8, 13) Hz e beta [13, 30] Hz. Regressão logística. |

Os vetores recebem padronização. LDA usa SVD, SVM e regressão logística usam
C=1, RBF usa gamma=scale. O protocolo `run` reserva cada run completo quando
todos contêm ambas as classes. Com um run ou algum run monoclasse, `trial`
estratifica tentativas em até cinco folds, com no mínimo duas tentativas por classe.
Esse segundo desenho pode sofrer influência de deriva temporal. Ambos são
relatados separadamente. Cada tentativa incluída tem uma predição fora do treino.
Acurácia balanceada, acurácia, kappa, F1 e matriz de confusão usam essas predições.
ROC AUC é a média simples das AUCs dos folds para evitar comparar margens
produzidas por classificadores diferentes.

## Acompanhamento e retomada

O comando cria uma pasta datada em `results/baselines/wap/` ou
`results/baselines/stieger/`. Uma sessão por vez fica na memória. O terminal
mostra progresso e acurácia balanceada em escala de 0 a 1. Os arquivos são
privados, inclusive os de auditoria.

- `config.json` registra seleção, perfil, código, versões e semente.
- `audit.jsonl` contém uma linha por sessão tentada, com contagens, exclusões,
  tempo e falhas. `session_file` aponta para o arquivo detalhado a partir da
  pasta do dataset. Ele contém chaves, metadados, partições, rótulos, escores,
  predições e tempos de ajuste e inferência. Os índices são relativos a `keys`.
- `sessions.csv` contém resultados válidos por sessão e modelo.
- `participants.csv` calcula a média das sessões de cada pessoa. `group.csv`
  dá o mesmo peso a cada pessoa, separando condições, protocolos e modelos.
  A figura `balanced_accuracy.png` mostra pontos individuais e médias. Com
  pelo menos três pessoas, o IC descritivo de 95% usa 2.000 reamostragens
  de participantes. Grupos pequenos exigem cautela.

Após interrupção, repita o mesmo comando. O processamento relê os dados e
confere a assinatura dos sinais preparados, metadados, código, versões e
parâmetros antes de reutilizar as sessões completas. Resultados parciais
permanecem disponíveis e a sessão afetada é recalculada. Uma falha gera
saída com status diferente de zero após o restante do lote. Verifique a
cobertura em `audit.jsonl` e o número de participantes por modelo antes de
comparar médias. Comparações pareadas exigem exatamente as mesmas unidades
válidas nos dois modelos. O teste com arquivos sintéticos verifica o software
e não mede desempenho em pessoas.
