# Imagética manual em WAP e Stieger

Execute no Ubuntu com Python 3.12. Abra o terminal dentro de motor. Os dados ficam locais. A instalação precisa de internet, assim como o primeiro download de cada modelo e sessão pública.

## Primeiro teste em CPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python testar.py
python rodar.py demo --explicar todos --saida resultados/demo
```

Em outro terminal, reative o ambiente e as variáveis de threads. Para CUDA use a instalação PyTorch adequada ao driver em vez da linha de CPU, e acrescente --device cuda. Em caso de memória insuficiente reduza --batch 8 para --batch 2. Escolha um diretório de saída vazio a cada execução. O arquivo config.json e os CSV podem conter dados identificáveis. Mantenha-os fora do Git.

## 1. Stieger

```bash
python rodar.py stieger --sujeitos 1 --sessoes 1 2 --saida resultados/stieger
```

O script busca apenas os arquivos solicitados. Se o Figshare bloquear a API, baixe S1_Session_1.mat e S1_Session_2.mat em https://doi.org/10.6084/m9.figshare.13123148 e coloque em dados/stieger/ ou indique --pasta. Arquivos locais existentes são reutilizados. Cada MAT original é grande e carregado inteiro, um por vez. Comece pequeno.

Usamos BCI.data em µV, referência temporal do cue em BCI.time, tasknumber 1 (LR), artifact 0, targetnumber 2 para esquerda e 1 para direita, sem condicionar ao resultado. Excluímos noisechan (índices MATLAB), canais sem nome reconhecido e tarefas UD/2D. O período escolhido antecede o feedback de cursor. Confirme se a apresentação da pista é comparável no WAP.

## 2. WAP

Use a saída já reparada do passo 1c. Consulte a tabela antes de substituir o exemplo ID_WAP pelo valor literal, incluindo zeros iniciais.

```bash
MASTER="$HOME/Área de trabalho/WAP China Results/signal_repair_pass2/final_master.csv"
python -c 'import sys,pandas as pd; print(pd.read_csv(sys.argv[1],dtype=str).groupby(["subject","type"]).full_date.nunique().to_string())' "$MASTER"
python rodar.py wap --master "$MASTER" --tipo Trn1 --sujeitos ID_WAP --sessoes 1 2 --saida resultados/wap
```

Use BarTrn1 em uma execução separada. Cada sessão é a posição cronológica da data no conjunto do participante e tipo selecionados. A ordem começa em 1. O campo session_nb original representa dia do mês. Confira date em tentativas.csv. O master deve conter subject, full_date, type, recording_id e final_repaired_file (ou repaired_file). Caminhos relativos partem da pasta do CSV. O leitor usa os primeiros 16 EEG válidos e anotações terminadas em 769 (esquerda) e 770 (direita). Caso haja nomes genéricos, edite dados.py com o mapa real da touca. Não atribua posições pela ordem sem verificar.

## 3. Variações independentes

```bash
python rodar.py stieger --sessoes 1 --modo intra --saida resultados/intra
python rodar.py stieger --sujeitos 1 2 3 --sessoes 1 --modo loso --saida resultados/loso
python rodar.py stieger --sessoes 1 2 --modelos xtiny tiny small base --explicar nenhum --saida resultados/tamanhos
python rodar.py stieger --sessoes 1 2 --pooling mean --saida resultados/media
```

- sessoes treina na primeira das sessões solicitadas de cada sujeito e avalia separadamente cada sessão posterior. Para múltiplas sessões o ajuste é repetido.
- intra deixa um run de fora por vez. No WAP, run corresponde a recording_id. Se há só um, usa até 5 folds estratificados por tentativa, sem proteção contra deriva temporal.
- loso deixa um sujeito inteiro de fora. Cada base roda separadamente. Não há transferência direta WAP → Stieger.
- --modelos sem valores executa apenas os clássicos. --explicar aceita UBM-tiny (padrão), CSP-LDA, OAS-TS-SVM, OAS-TS-LR, UBM-small etc., todos ou nenhum. O custo de explicar cresce com o número de canais. Um diretório local com config.json e model.safetensors também funciona em --modelos. Use o nome final da pasta após UBM-.
- dados.py lê e harmoniza. modelos.py define os estimadores. rodar.py separa os dados e avalia. interpretar.py executa as perturbações. testar.py constrói MAT e FIF mínimos e verifica rótulos, datas e partições.

## Método e leitura

Cada tentativa gera uma janela [0,5, 2,0) s, 300 amostras a 200 Hz. Interseção ordenada dos canais disponíveis entre todos os registros solicitados. Confira os canais e contagens impressos. O filtro Butterworth de 5–35 Hz é aplicado em cada recorte com fase zero e pode produzir efeitos de borda. Esta é uma adaptação comum para imagética, diferente do pré-processamento de 0,1–75 Hz da Meta. O reparo prévio do WAP pode ter usado a sessão inteira. Não interprete como avaliação online. Posições aproximadas por montagem colin27_1005 em MNI305.

CSP de seis componentes + LDA, covariância OAS + espaço tangente com SVM RBF ou regressão logística, UBM congelado + regressão logística. Ajustes, mediana e IQR por canal usam apenas treino. flat preserva todos os tokens na ordem do encoder e aumenta a dimensão. mean usa média global. Para comparar representações com o mesmo classificador use OAS-TS-LR e UBM. Fixe as escolhas antes do teste final ou use validação aninhada.

- metricas.csv guarda acurácia balanceada e ROC AUC por fold. Segundos incluem fit e predição, excluindo carga do modelo e interpretação. predicoes.csv permite refazer métricas. Score positivo indica direita. Agregue por participante antes das comparações de grupo.
- interpretacao.csv e PNG mostram a queda em pontos percentuais no teste ao zerar um canal, silenciar 500 ms ou remover bins da FFT da janela em cada faixa [início,fim). O estimador permanece fixo. Valores negativos indicam melhora. esquerda e direita são quedas médias da margem em favor da classe verdadeira. Não compare escalas de margem entre modelos.
- A oclusão cria sinais artificiais, pode alterar covariâncias e gerar descontinuidades. Canais correlacionados podem mascarar efeitos. Só interprete padrões que se repetem com desempenho acima do acaso em dados independentes. O mapa mostra sensibilidade do classificador sobre sensores. Para inferir ERD/ERS é preciso uma análise de potência com baseline. Pistas visuais e movimentos oculares também podem discriminar classes.

## Verificação

exemplo_sintetico contém uma execução em CPU com Tiny e pesos oficiais locais, 48 tentativas de treino e 48 de teste. Há uma senoide de 10 Hz em C3 ou C4 conforme a classe. A distribuição temporal da senoide é uniforme. Não atribua significado fisiológico às diferenças entre janelas. Os testes de arquivo usam estruturas simuladas. Ainda é necessário verificar o primeiro participante real em cada base.

[Meta](https://github.com/facebookresearch/universal-brain) · [Pesos e licença CC BY-NC 4.0](https://huggingface.co/facebook/universal-brain-tiny) · [Stieger et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8016873/)
