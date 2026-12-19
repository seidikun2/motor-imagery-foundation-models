# MI-12 · Rodada 3

Na raiz do projeto, com o índice e os discos da segunda rodada disponíveis, execute

```bash
uv run --locked python -m motor_imagery.round3
```

Use `--plan-only` para conferir as contagens sem abrir os sinais. O padrão usa
o mesmo índice e revisão do Tiny da rodada 2. Aceita `--master arquivo.csv` e
`--tiny pasta` para pesos locais. `--tiny random` testa a infraestrutura sem
pré-treino. O número de repetições da calibração é configurável por `--repeats`.

## Plano exploratório

Incluímos os dias pareados Trn1 e BarTrn1 de desenvolvimento, inclusive os já
explorados no piloto e na rodada 2. Reservamos por participante o quinto final
arredondado para cima, antes da avaliação de qualidade. O contraste de interesse
é a diferença de acurácia balanceada do Tiny pré-treinado na terceira camada
contra OAS-TS-LR e contra o mesmo Tiny aleatório, no treino completo do dia
pareado anterior para o seguinte, de 0 a 1 s após a pista. A seleção da janela e
camada foi informada pela rodada 2. A pista visual pode contribuir para o sinal.

- Treino completo em Trn1 e teste em BarTrn1 do mesmo dia (transferência retrospectiva),
  ou treino em Trn1 do primeiro dia ou do dia pareado imediatamente anterior e
  teste em Trn1 do dia atual. O primeiro e o anterior coincidem no segundo dia.
  Dias inválidos não são substituídos. Exigimos duas tentativas por classe no
  conjunto de treino disponível e ambas as classes no teste.
- São oito métodos convencionais, Tiny congelado pré-treinado e aleatório com
  concatenação dos tokens da camada 3 ou média global da camada 12 e dois
  controles (máscara de interpolação e PSD com rótulos permutados no treino).
  Repetimos em janelas independentes de −1 a 0 s e 1 a 3 s para controle
  pré-pista e possível feedback. Mantemos 14 canais, interpolação de até dois
  canais ruins, referência média, filtros em 0,1–75 Hz com rejeição de 50 e
  60 Hz e reamostragem a 200 Hz, como na [rodada 2](round2.md).
- Para calibrar em Trn1 e testar no BarTrn1 fixo de cada dia, usamos a janela
  de 0 a 1 s e cinco repetições pareadas, semente base 42. Selecionamos sem
  reposição subconjuntos crescentes de 1, 2, 5, 10, 20 e 40 tentativas por classe
  quando disponíveis. Comparamos OAS-TS-LR, PSD-LR e os dois Tiny da camada 3.
  O treino completo é avaliado uma vez. Confira a cobertura por tamanho antes
  de comparar pontos da curva, pois os dias elegíveis podem mudar.

## Retomada e resultados

Mantenha o disco montado e evite suspensão. Repita o comando após interrupção.
Use apenas um processo por diretório de saída. O cache privado é por participante,
dia e janela. A chave inclui código, índice, hashes das gravações de desenvolvimento
da pessoa, configurações e pesos. Blocos com erros são registrados e retentados
na próxima execução. As partições e previsões estão no cache, com índices na
ordem das tentativas sem exclusões. O manifesto liga cada bloco à sua semente e
arquivo. Os dias no campo audits são indexados a partir de zero.

Em `results/MI-12-round3/<execução>/report.zip` há uma atualização cumulativa
após cada janela. Confira `blocks` versus `total` e falhas em `summary.json`.
A figura em PNG, PDF e SVG mostra a janela de 0 a 1 s. As tabelas `group.csv`
e `paired.csv` usam escala 0–1, com diferenças Tiny menos comparador sobre
resultados coincidentes. Agregamos repetições, depois dias e por fim pessoas
com peso igual. Os IC de 95% são pontuais, com 2.000 reamostragens de pessoas
quando há pelo menos três, sem correção por multiplicidade. Guarde os demais
arquivos localmente.
