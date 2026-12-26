# Motor Imagery Foundation Models

Pesquisa sobre decodificação de imagética motora manual em EEG. Queremos
comparar métodos convencionais e o Universal Brain Model (UBM), medir a
generalização entre sessões e investigar a base neurofisiológica dos sinais
usados na decisão.

**Análise longitudinal com o projeto de alinhamento.** O módulo
[`paired_models.py`](src/motor_imagery/paired_models.py) treina EEGNeX e
EEGConformer e extrai representações do CBraMod congelado e de controles
aleatórios. Recebe épocas de 1 s a 200 Hz em µV, sem rótulos do teste.
Mantenha os dois repositórios na mesma pasta e execute
`bash scripts/overnight.sh --study` em
[motor-imagery-alignment](https://github.com/seidikun2/motor-imagery-alignment).
Esse comando prepara o ambiente opcional com Braindecode 2.1, separa as
tentativas, reaproveita o UBM da rodada 4 e calcula os contrastes pareados.
Os dados e pesos permanecem locais.

**MI-12 · [Rodada 4](docs/round4.md)** — quatro portes do UBM, múltiplas sementes, LOSO e janelas alinhadas aos eventos. Execute `uv run --locked python -m motor_imagery.round4`.

**MI-12 · [Rodada 3](docs/round3.md)** — transferência entre dias e curvas de calibração. Execute `uv run --locked python -m motor_imagery.round3`.

**Segundo benchmark integrado WAP.** Para executar todas as análises a partir
do índice local do piloto, use o comando abaixo. A [documentação da rodada](docs/round2.md)
descreve seleção de dias, retomada e relatório agregado.

```bash
uv run --locked python -m motor_imagery.round2
```

**Piloto WAP com UBM Tiny.** Com o índice local pronto, execute
`uv run --locked python -m motor_imagery.pilot`. O [guia do piloto](docs/pilot.md)
detalha os pesos, os controles e as comparações em três dias por participante.

**Etapa 3.** O benchmark local executa oito classificadores convencionais
para todos os participantes, uma sessão de cada vez. Priorize o WAP.
Confira a origem dos dados e filtros do reparo antes de interpretar resultados.

```bash
uv sync --locked
uv run --locked python -m motor_imagery.benchmark wap --all
```

- [Benchmark WAP e Stieger, modelos, saídas e retomada](docs/benchmark.md)
- [Revisão do protótipo original](docs/prototipo.md)
- [Como carregar e validar WAP e Stieger](docs/datasets.md)
- [Perguntas, hipóteses, experimentos e figuras](RESEARCH_QUESTIONS.md)
- [Etapas e critérios de aceite](ROADMAP.md)
- [UBM, checkpoints, artigo e tutorial](docs/ubm.md)
- [Stieger, tarefa horizontal e riscos temporais](docs/stieger.md)
- [Diretrizes de desenvolvimento](AGENTS.md)

## Instalação e diagnóstico

Perfil verificado em Linux x86-64, Python 3.12 e CPU. Instale
[uv](https://docs.astral.sh/uv/getting-started/installation/) e execute
na raiz do projeto. O uv usa a `.venv` deste projeto e as versões do
`uv.lock`. Não é necessário ativar outro ambiente Python.

```bash
uv sync --locked
uv pip check --python .venv/bin/python
uv run --locked python -m motor_imagery.diagnostics --context local
uv run --locked python -m pytest -q -rs
```

Na nuvem use `--context cloud`. A opção apenas identifica onde o comando
foi executado. O relatório JSON inclui CPU, RAM, limites cgroup v2, disco
do diretório atual, versões, GPU e VRAM detectáveis. Um valor nulo indica
leitura indisponível ou ausência de limite explícito. Para salvar o relatório
use um arquivo novo em `results/`. Se o cache padrão do uv for somente leitura,
defina `export UV_CACHE_DIR="$PWD/cache/uv"` antes da instalação.

Na instância inspecionada havia AMD EPYC 9V74, cinco CPUs lógicas visíveis,
cota equivalente a quatro núcleos, limite de 32 GiB de RAM e aproximadamente
57 GiB livres em disco. O PyTorch 2.10.0+cpu não dispõe de CUDA e não houve
leitura do driver NVIDIA. O Acer Nitro V15 ainda precisa de diagnóstico local.
O perfil CPU permite o teste mínimo. Uma instalação CUDA compatível com o
driver deverá ser validada separadamente antes de medir desempenho em GPU.

## Testes do UBM Tiny

O teste padrão é offline após a instalação. Usa `universal-brain==0.1.1`,
a configuração EEG Tiny oficial e pesos **aleatórios** com semente 42.
Salva um checkpoint temporário, recarrega via `load_encoder` e compara os
tokens antes e depois. O teste usa duas janelas sintéticas normalizadas em
escala arbitrária de 1 s a 200 Hz, com C3, Cz e C4 da montagem MNE
`colin27_1020` convertidos do referencial da cabeça para MNI305 em metros.
Espera seis tokens de dimensão 192 por janela, finitos e sensíveis à entrada.
A entrada é direta, sem validar o processamento de gravações reais.
O teste isola a pasta pessoal temporariamente porque o NeuralSet cria um
cache nela durante a importação.

Para testar **pesos pré-treinados**, escolha um dos comandos a seguir.
O primeiro baixa apenas o Tiny e imprime a revisão resolvida. Para repetir,
defina `UBM_REVISION` com o SHA emitido. O segundo utiliza uma cópia local
oficial contendo `config.json` e `model.safetensors`. Verifique a origem
e registre seus hashes. Respeite a licença CC BY-NC 4.0 dos pesos.

```bash
HF_HOME="$PWD/cache/huggingface" UBM_TINY=hub uv run --locked python -m pytest -s -q -k pretrained
UBM_TINY=checkpoints/tiny uv run --locked python -m pytest -s -q -k pretrained
```

Sem `UBM_TINY`, o teste pré-treinado é omitido. Com a opção ativa, falhas
de acesso ou carregamento interrompem o teste. O proxy da instância retornou
HTTP 403 para o Hugging Face. O carregamento dos pesos publicados segue
pendente. A configuração de pré-treino menciona Stieger, portanto é preciso
verificar a exposição antes de interpretar generalização.

## Carregar e validar os datasets

Após a instalação, rode os testes da etapa 2 sem dados privados.

```bash
uv run --locked python -m pytest -q tests/test_wap.py tests/test_stieger.py tests/test_download.py tests/test_groups.py tests/test_preprocessing.py
```

Para inventariar os GDF originais de todos os participantes WAP, sem depender
de um CSV anterior, siga o [guia de dados](docs/datasets.md).

```bash
uv run --locked python -m motor_imagery.datasets.index_wap --root "/caminho/WAP China Data"
```

Para uma auditoria local sem filtros, adapte os caminhos e identificadores
de exemplo. O diretório de saída deve ser novo a cada execução.

```bash
uv run --locked python -m motor_imagery.datasets wap --master results/wap-index/candidates.csv --subject 01 --sessions 1 --output results/wap-check
uv run --locked python -m motor_imagery.datasets stieger --directory data/stieger --subject 1 --sessions 1 --output results/stieger-check
```

O Stieger só inicia transferências com `--download`. Consulte o [guia de
dados](docs/datasets.md) para retomada, configuração local, perfis, interpretação
de `trials.jsonl` e `summary.json` e limites da validação. Os relatórios podem
conter dados identificáveis. Mantenha-os em diretórios privados ignorados pelo
Git. Antes de treinar classificadores, valide uma sessão de cada fonte com os
protocolos originais.
