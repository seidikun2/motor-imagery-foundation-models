# Etapa 2 · Carregamento e validação

Execute na raiz do projeto após `uv sync --locked`. Os comandos abaixo
processam uma pessoa de cada vez e exigem sessões explícitas. Substitua os
identificadores de exemplo pelos existentes nos seus arquivos. Nenhum dado
real foi usado nos testes. O esquema parte do [protótipo](prototipo.md) e da
[documentação consultada](stieger.md). Valide-o em uma sessão antes de ampliar.

## Inventário WAP a partir dos GDF originais

Para percorrer todas as pessoas sem o CSV do projeto anterior, indique a pasta
que contém as subpastas mensais. Use uma saída nova a cada execução.

```bash
uv run --locked python -m motor_imagery.datasets.index_wap --root "/caminho/WAP China Data" --output results/wap-index
```

O comando lê cabeçalhos e anotações com MNE sem pré-carregar os sinais.
Por exemplo, em `XX 2025-02/02/001XX_BarTr1_2025.02.02_08.01.02.gdf`,
confere o participante e a data com as informações disponíveis no nome,
nas pastas e no cabeçalho (data do MNE sem correção de fuso). Agrupa
`BarTr1` com `BarTrn1` e guarda a grafia em `original_condition`. Preserva `001`
como texto. O identificador provisório de gravação deriva do caminho relativo
e muda se o arquivo for renomeado.

- `summary.json` agrega eventos numéricos, canais EEG e frequências dos GDF
  lidos, inclusive os excluídos. Compare `observed_tasks` (condições reconhecidas)
  com `conditions` (candidatos). Pessoas e sessões contam apenas candidatos.
  Uma sessão é um dia por pessoa e condição. Motivos podem se sobrepor.
- `inventory.jsonl` registra caminhos, metadados e problemas por arquivo.
  Mantenha esse arquivo e o CSV privados.
- `candidates.csv` só fica disponível ao concluir a varredura. Requer pessoa,
  data e condição sem conflito, ao menos um canal EEG e um evento 769 ou 770.
  Links simbólicos e referências repetidas ao mesmo inode ficam de fora.
  Cópias físicas independentes ainda podem duplicar gravações.

Antes do benchmark, confira os marcadores e a montagem em uma sessão.
O índice não aplica reparos, exclusões manuais ou decisões do projeto anterior.
Use `--master results/wap-index/candidates.csv` nos comandos WAP ou aponte
`wap_master` para esse arquivo no YAML local.

## Protocolo WAP e auditoria em lote

O protocolo confirmado pela equipe usa Trn em malha aberta para calibração.
Em BarTrn o participante controla barras com o classificador treinado em Trn.
As condições permanecem separadas. A data comum indica um par candidato.
Para atribuir uma calibração específica, confira a cronologia e o registro
do classificador. O número da sessão é relativo a cada condição.

O leitor também agrupa as duas grafias de BarTrn1 nos índices antigos, antes de
numerar sessões. Não reaproveite números de sessões de análises anteriores à
unificação sem conferir as datas. BarTrn11 continua separado.

Nos GDF, apenas a sequência exata de Channel 1 até Channel 16 recebe, em ordem,
os nomes do template de aquisição. O metadado `channel_source` distingue a
atribuição presumida (`assumed_wap_template`) dos nomes do cabeçalho (`header`).

```text
FC1 FCz FC2 FCP1h FCP2h C3 C1 Cz C2 C4 CCP1h CCP2h CP1 CPz CP2 Pz
```

A montagem colin27_1005 fornece posições aproximadas para 14 canais. FCP1h e
FCP2h ficam sem posição até confirmar coordenadas. As séries temporais são
preservadas. O template não comprova a posição física em cada aquisição.

Com o CSV em `results/wap-index/candidates.csv`, audite todos os participantes
em Trn1 e BarTrn1. Para um piloto, acrescente `--sessions 1` e use outra saída.

```bash
uv run --locked python -m motor_imagery.datasets.audit_wap --output results/wap-quality
```

O comando mede a janela original [0,5, 2) s após 769/770 sem filtro novo.
Em `quality.jsonl` ficam as exclusões e, para janelas válidas, amplitude
pico a pico, desvio padrão, máximo absoluto em µV, canal constante e fração
de amostras nos extremos locais por canal. Essa fração isolada não comprova
saturação. As potências em µV² usam Welch com segmentos de 1 s e bandas
[8, 13), [13, 30), [49, 52) e [59, 62) Hz se disponíveis.
Nenhum limiar de qualidade exclui épocas automaticamente. O resumo agrega
as contagens e percentis do maior pico a pico entre canais por janela.
Sessões com erro são registradas separadamente e não contribuem com janelas.
Mantenha o arquivo detalhado privado.

## Primeira auditoria sem filtros

Crie `configs/local.yaml` (ignorado pelo Git). Basta informar o caminho da
fonte que será usada. Caminhos relativos partem do diretório de execução.

```yaml
wap_master: data/wap/final_master.csv
stieger_root: data/stieger
```

```bash
uv run --locked python -m motor_imagery.datasets wap --subject 01 --sessions 1 --condition Trn1 --output results/wap-check
uv run --locked python -m motor_imagery.datasets stieger --subject 1 --sessions 1 --output results/stieger-check
```

Também é possível passar `--master` no WAP ou `--directory` no Stieger.
Cada saída deve ser nova. Guarde **todos os relatórios em área privada**.
O arquivo `trials.jsonl` contém uma linha por tentativa, inclusive excluídas,
identificadores, canais, eventos, duração disponível, desfechos disponíveis e
motivos de exclusão. Não grava as amostras de EEG. A chave segue a ordem
dataset, pessoa, condição, sessão, run, tentativa. Os tempos são em segundos,
as frequências em Hz, EEG em volts. A classe 0 significa esquerda e 1 direita.

`summary.json` registra totais, classes incluídas, motivos, perfil, versões,
tempo e commit disponível (alterações locais não estão no commit). Motivos
podem coexistir. O total excluído conta tentativas únicas. Sem resumo, considere
a execução incompleta. Uma sessão sem tentativas válidas retorna erro mesmo
com resumo. Uma sessão monoclasse gera aviso. Confira também canais sem posição
(`positioned_channels`), rejeições por alvo e desfecho, taxa de amostragem,
referência e filtros já aplicados antes de escolher o perfil.

### WAP

- CSV UTF-8 com `subject` literal, `type`, `full_date` ISO e `recording_id`.
  Usa o primeiro caminho preenchido entre `final_repaired_file`, `repaired_file`
  e `gdf_file`. Caminhos relativos de cada gravação partem da pasta do CSV.
  Confirme que não houve mistura de arquivos reparados e originais.
- Sessão 1 é o primeiro dia disponível por pessoa e condição. Registros do
  mesmo dia são runs distintos. O valor original de `session_nb`, se presente,
  fica nos metadados. Verifique se a regra por dia e o uso de `recording_id`
  como run correspondem ao protocolo. Avalie BarTrn1 separadamente de Trn1.
- O leitor usa anotações terminadas nos códigos 769 e 770 e preserva a amostra
  absoluta do evento. Sem perfil, extrai [−0,5, 2) s para inspeção. Verifica
  bordas, sobreposição, outros cues, anotações BAD e amostras não finitas.
  Retém os canais que o MNE identifica como EEG, inclusive marcações de ruins,
  sem truncar em 16 ou inventar posições. Confira tipos, EOG e mapa da touca.
  A frequência do FIF pode ser posterior ao reparo. O suporte GDF depende de
  anotações legíveis pelo MNE e foi testado com GDF 1.25 sintético. Falta validar com dados reais do WAP.

### Stieger

Para baixar apenas a sessão selecionada, acrescente `--download`.

```bash
uv run --locked python -m motor_imagery.datasets stieger --subject 1 --sessions 1 --download --output results/stieger-download
```

O nome esperado é `S1_Session_1.mat`. O manifesto ao lado do arquivo fixa
a versão observada no Figshare. A transferência usa `.part` e HTTP Range.
Após interrupção, use a mesma pasta de dados e uma **nova** saída. Se o
servidor ignorar Range, apenas o temporário será reiniciado. A publicação
por hard link exige suporte do sistema de arquivos. Tamanho e MD5 são
verificados inclusive ao reutilizar arquivos com manifesto. Arquivos locais
sem manifesto são aceitos offline como `figshare_verified=false`. Use
`--download` para conferir um arquivo manual com o Figshare. Um original
inconsistente gera erro e permanece intacto. Use outra pasta para uma nova versão.

O leitor usa SciPy e mantém um MAT por vez em memória. Espera estrutura BCI
com células de sinal e tempo, TrialData, chaninfo e SRATE. MAT v7.3/HDF5
não é atendido por esse leitor. Segue o MOABB para converter µV em V e
identificar EEG pela montagem estimada colin27_1005. Preserva nomes originais
e índices MATLAB de canais ruidosos. Confirme unidades e canais descartados.
A tarefa candidata é `tasknumber=1`, alvo 2 esquerda e 1 direita. A posição
no MAT antes de exclusões identifica a tentativa. Artefatos, outras tarefas,
alvos LR inválidos e sinais não finitos ficam no relatório. Escalares originais
de TrialData são preservados sem converter códigos desconhecidos em acerto,
erro ou timeout. O resultado não define a classe nem seleciona tentativas.

O leitor aceita `BCI.time` em segundos ou milissegundos quando o vetor inteiro
corresponde à grade iniciada em −2 s com passo 1/SRATE. A tolerância é de
0,001 amostra. Em `trials.jsonl`, `metadata.time_unit` registra a escala
compatível e `metadata.zero_sample` indica o índice de zero, contado a partir
de 0. A conversão se aplica somente ao relógio. O sinal e o campo
`triallength` permanecem independentes dessa escala. A localização do zero
não identifica o evento físico. Sem perfil, o zero permanece desconhecido. Com perfil, o
comando exige `--time-origin target` ou `--time-origin feedback` após verificação
independente. A opção nomeia o zero existente, sem deslocar o sinal. A janela
é relativa a esse zero. Não compare períodos ancorados em eventos distintos.
O índice MATLAB `resultind` começa em 1. O relatório calcula
`result_time_s = (resultind - 1 - zero_sample) / SRATE` e, quando há duração,
`control_offset_s = result_time_s - triallength`. Confira a distribuição desse
deslocamento em cada sessão LR. Um deslocamento de 2 s é compatível com zero
na apresentação do alvo e dois segundos de pista antes do controle. Um
deslocamento de 0 s é compatível com zero no início do controle. A relação
aritmética sozinha não identifica o estímulo físico.

Com perfil, a janela e a baseline têm fim exclusivo e devem caber no sinal
antes da amostra do resultado. O leitor aceita diferença de uma amostra entre
o marcador e o fim previsto pela duração mais o deslocamento declarado.
Divergências geram `inconsistent_time_origin`. Um índice inválido gera
`invalid_result_index`. Na ausência do índice, só se usa a duração isolada
se o zero for `feedback`. Nos demais casos registra-se `missing_result_index`.
Uma tentativa de controle rápido pode conter a janela de pista inteira.
Não filtre tentativas com base no sucesso ou em códigos de desfecho ausentes.

## Pré-processamento opcional

```bash
uv run --locked python -m motor_imagery.datasets wap --subject 01 --sessions 1 2 --profile configs/conventional.yaml --output results/wap-filtered
```

Somente `--profile` ativa o perfil. Os YAMLs default, wap e stieger são notas
de planejamento. Ajuste uma cópia local do [perfil convencional](../configs/conventional.yaml).
O recorte [0,5, 2) s antecede o filtro Butterworth de quarta ordem em fase
zero e a reamostragem polifásica para 200 Hz. São 300 amostras quando o
recorte é exato. Há efeitos de borda e o procedimento é offline. A opção
`baseline_s` subtrai a média de um intervalo nativo antes dos filtros.
`reject_uv` limita a amplitude pico a pico em µV após a referência. Notch em
Hz, referência média, baseline e limiar ficam desligados inicialmente.
Não repita reparos ou filtros do FIF. O perfil é distinto da receita do UBM.

Defina `channels: [C3, Cz, C4]` somente se a montagem tiver sido confirmada.
A ordem é explícita. Canais ausentes excluem a tentativa. Com `channels: null`
mantém-se a montagem de cada registro. `bad_channels: reject` exclui uma
tentativa se algum canal solicitado for ruim. `drop` remove ruins só na
montagem nativa, preservando o contrato de largura fixa na comum por rejeição.
`interpolate` usa as posições disponíveis no registro e requer geometria válida.
Nenhum canal de treino é selecionado observando outras sessões.

### Canais ruins no Stieger

A lista `BCI.chaninfo.noisechan` vale para a sessão. Com o perfil convencional
e todos os canais selecionados, um único EEG marcado pode gerar `bad_channel`
em todas as tentativas LR. Isso não indica artefatos individuais em cada tentativa.

Para investigar a interpolação mantendo as demais escolhas do perfil convencional,
use o [perfil Stieger](../configs/stieger_interpolate.yaml) em uma saída nova.
O exemplo pressupõe que o tempo zero foi identificado como a apresentação do alvo.

```bash
uv run --locked python -m motor_imagery.datasets stieger --subject 1 --sessions 1 --time-origin target --profile configs/stieger_interpolate.yaml --output results/stieger-interpolated-S1
```

O MNE reconstrói os canais EEG marcados por interpolação espacial com os
demais sensores da tentativa. Usa a geometria estimada colin27_1005.
As exclusões por tarefa, artefato e tempo continuam ativas. O procedimento
não modifica o MAT. `channel_quality` no resumo lista por sessão os canais
marcados e aqueles interpolados em tentativas incluídas. Consulte também
`bads` e `interpolated_channels` em cada linha de `trials.jsonl`.

Confira quantos sensores foram reconstruídos e sua distribuição espacial.
Interpolar preserva as dimensões, mas pode reduzir o posto da covariância e
alterar mapas espaciais. Se C3, Cz ou C4 forem interpolados, identifique-os
como estimativas e compare com uma análise de sensibilidade sem esses canais
antes de interpretar lateralização.

## Uso em Python

```python
from motor_imagery.datasets import read_wap, validated
from motor_imagery.preprocessing import Preprocessing, prepare

records = read_wap("data/wap/final_master.csv", "01", [1], interval=(0.5, 2))
for trial in validated(records):
    processed = prepare(trial, Preprocessing(sampling_hz=200))
    if not processed.exclusions:
        print(processed.data.shape, processed.info["sfreq"])
```

Separe tentativas antes de gerar janelas. Para comparação intrassessão,
`motor_imagery.datasets.groups.intra_session_splits(keys, labels)` prioriza
runs completos. Com run único ou runs monoclasse, estratifica tentativas
únicas e mantém janelas da mesma chave juntas. O segundo caso gera aviso.
O método não elimina deriva temporal. Use `fit_normalizer(train, "standard")`
ou `fit_normalizer(train, "robust")` só nas tentativas do treino. A função
retornada transforma uma tentativa em array adimensional. O modo padrão
calcula estatísticas incrementais. Mediana e IQR exigem o treino em memória.
`sliding_windows` usa janelas completas de 1 s e passo de 0,2 s por padrão,
sem mudar a chave. Não alimente `validated` com janelas repetidas.

## Testes locais independentes de gravações

```bash
uv run --locked python -m pytest -q tests/test_wap.py tests/test_stieger.py tests/test_stieger_interpolation.py tests/test_download.py tests/test_groups.py tests/test_preprocessing.py
```

Os testes constroem FIF e MAT sintéticos e simulam as respostas HTTP.
O acesso ao manifesto público foi recusado pelo proxy desta instância
(HTTP 403). Falta confrontar os relatórios com os arquivos reais e o protocolo.

### Conferir escala e canais constantes após a auditoria WAP

```bash
uv run --locked python -m motor_imagery.datasets.check_wap
```

O comando reutiliza `results/wap-quality/quality.jsonl` e o índice original
`results/wap-index/candidates.csv`. Lê apenas campos do cabeçalho GDF para as
gravações representadas por tentativas e cria `results/wap-quality/check.json`
sem substituir arquivos existentes. Para outros caminhos use `--quality`,
`--master` e `--output`. Requer o índice GDF com identificadores únicos e o
template de 16 canais na ordem do protocolo.

O histograma conta janelas pelo número de canais constantes. Os percentis
por canal usam apenas amplitudes pico a pico positivas. A mediana entre
canais inclui os constantes. A contagem a partir de 1.000 µV é descritiva.
A escala em µV depende da calibração. Confira os perfis de unidades declaradas
(4275 para µV, 4274 para mV, 512 adimensional, 0 desconhecido) e valide os
ganhos com a configuração de aquisição antes de aplicar qualquer correção.
Nenhum sinal é reescalado ou rejeitado. Erros detalhados permanecem locais.

### Inspecionar uma gravação GDF 1.x em uV

```bash
uv run --locked python -m motor_imagery.datasets.inspect_wap "/caminho/gravação.gdf"
```

O comando espera canais com a mesma taxa e formato. Em uma pasta nova
`results/wap-signal` (ou `--output`), salva `summary.json`, `signal.png` e
`signal.pdf`. Mantenha os gráficos privados, pois mostram traçados reais.
O resumo omite data, caminho, identificador e texto livre do cabeçalho.

O diagnóstico compara a conversão linear dos valores digitais para µV com o
MNE e conta amostras nos limites declarados ou além deles. Concordância entre
leitores não confirma o ganho físico do amplificador. Os gráficos mostram a
primeira janela válida centrada por canal, com escalas independentes por
painel. A filtragem por janela usa Butterworth de ordem 4, fase zero, 5–35 Hz,
sem reamostragem. O espectro de Welch usa janelas originais de 0,5 a 2 s
após a pista, segmentos de 1 s e potência média entre tentativas válidas.
A potência abaixo de 5 Hz exclui a média removida de cada segmento.
As séries de horários dos marcadores permitem conferir a ordem de eventos.
