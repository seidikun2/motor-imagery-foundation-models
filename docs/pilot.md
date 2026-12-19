# Piloto de classificação WAP

Com o inventário em `results/wap-index/candidates.csv`, rode na raiz do projeto.

```bash
uv run --locked python -m motor_imagery.pilot
```

O comando seleciona os três primeiros dias de cada participante que contêm
Trn1 e BarTrn1, incluindo a grafia BarTr1. A seleção precede a análise de
qualidade e desempenho. Uma falha não substitui o dia escolhido. O parâmetro
`--days` altera o máximo de pares por pessoa. Reserve dias posteriores para
validação. Use `--master` para indicar outro índice. A semente padrão é 42.

## Desenho exploratório

O contraste principal do piloto é a diferença de acurácia balanceada entre
Tiny pré-treinado e Tiny aleatório em Trn1 intrassessão, separando protocolos
por run e por tentativa. Avaliamos também BarTrn1 intrassessão, Trn1 para
BarTrn1 do mesmo dia e Trn1 do primeiro dia pareado para Trn1 dos demais dias
selecionados. Não há ajuste nos dados do destino. A transferência no mesmo dia
é retrospectiva. O pareamento não estabelece qual classificador operou as barras.

- Janela [0,25, 1,25) s após 769/770. Em um exemplo BarTrn1, 781 apareceu
  a 1,25 s. A auditoria registra o próximo 781 e conta desvios. Isso não
  garante ausência de feedback ou de resposta evocada pela pista visual.
- Usamos os 14 canais do template com coordenadas disponíveis, omitindo FCP1h
  e FCP2h em todos os modelos. Mantemos a ordem de aquisição. Interpolamos
  por tentativa até dois canais constantes ou marcados, antes de filtrar.
  Excluímos tentativas com mais de dois, montagem inesperada e as demais
  violações do leitor. Sem correção arbitrária de ganho.
- Butterworth de quarta ordem em 5–35 Hz com fase zero dentro da janela,
  reamostragem polifásica para 200 Hz. As escolhas diferem da receita do
  pré-treino e da janela convencional de 0,5 a 2 s.
- Os [oito modelos convencionais](benchmark.md) e as sondas usam as mesmas
  divisões. Reservamos runs quando possível, senão até cinco folds por
  tentativa. O treino precisa de duas tentativas por classe e o teste de ambas.
- [UBM Tiny](ubm.md) congelado, em modo de avaliação. Escala por canal
  e tentativa com mediana e intervalo interquartil, limite ±20. Coordenadas
  MNI305 em metros convertidas pelo NeuralSet. Média dos 28 tokens de dimensão
  192, seguida de padronização e regressão logística ajustadas no treino.
  O controle aleatório usa a arquitetura oficial Tiny com a mesma sonda.
- QC-only tenta prever o alvo apenas pela máscara de interpolação. PSD-permuted
  embaralha uma vez os rótulos do treino por divisão. São controles descritivos.
  Uma permutação não permite estimar significância.

## Pesos e resultados

Por padrão o programa tenta baixar somente os pesos e a configuração do
Tiny oficial do Hugging Face, sob CC BY-NC 4.0 para uso não comercial.
A revisão resolvida e os hashes ficam no resumo. Use `UBM_REVISION` para fixar
a revisão, `--tiny /pasta/local` para pesos existentes ou `--tiny random`
para evitar o download. Uma falha no acesso não interrompe os demais modelos.
Verifique `config.encoders`, `quality`, `skipped` e `model_failures`.

A pasta datada em `results/wap-pilot` contém um `summary.json` agregado.
Em `group` cada participante tem peso igual após a média dos dias avaliáveis.
Em `paired_deltas` cada diferença usa somente avaliações comuns a ambos os
modelos. Valores positivos favorecem o Tiny pré-treinado. Resultados com
coberturas diferentes não são diretamente comparáveis. Os registros diários
privados preservam datas, tentativas, partições, erros e predições.
