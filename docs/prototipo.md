# Revisão do protótipo WAP e Stieger

Etapa 0 · Arquivo `UBM_WAP_Stieger.zip`, SHA-256
`7e19a34ae373257790532daf1c3e626f8b83dbe49a2b75548018a6c77d4264ef`.
As linhas abaixo referem-se à pasta `motor/` desse arquivo. O ZIP contém cinco
scripts Python, instruções, dependências, regras Git, quatro figuras e dois CSV
de exemplo sintético. Não contém gravações, tabela mestre real, código de reparo
WAP nem pesos. A execução pré-treinada descrita no ZIP não foi reproduzida.

## Verificação independente

Com o Python da instalação bloqueada por `uv.lock`, em pasta temporária com
apenas os cinco scripts, foram executados os comandos abaixo. Para repetir,
ative a `.venv` do projeto antes de entrar nessa pasta. Use uma saída vazia.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python testar.py
python rodar.py demo --modelos --explicar todos --saida check
```

O primeiro teste passou com FIF e MAT simulados, rótulos, ordenação e partições.
No segundo, `--modelos` sem argumentos desativa o UBM. Foram geradas 96 tentativas
em duas sessões, três linhas de métricas, 144 predições, 42 linhas de interpretação
e três figuras. Isso verifica a execução com os pacotes do projeto, inclusive
Matplotlib 3.11.2 em lugar de 3.10.8 do ZIP. Não estima desempenho em EEG real.

## Decisões antes de reutilizar

| Prioridade e fonte | Evidência | Mudança e teste de aceite |
|---|---|---|
| Montagem · `dados.py` 95–103, `rodar.py` 66–75 | A interseção dos canais após exclusões usa todas as sessões antes do particionamento. Em `demo()`, retirar o último canal só da segunda sessão reduziu de 7 para 6 os canais da primeira após `juntar`. | Predefinir a montagem por protocolo ou aprendê-la no treino. Definir política para ausências no teste. Conferir que mudanças de qualidade no teste preservam as entradas do treino. |
| Tempo Stieger · `dados.py` 42–57 | O índice zero a 2 s do início do vetor não prova que [0,5, 2) s precede o feedback, como afirma o README do ZIP. Faltam duração, desfecho e registro de exclusões. | Conferir [alvo e feedback](stieger.md) no artigo e em uma sessão. Preservar ambos os instantes, duração, tarefa, alvo, acerto, erro, timeout e artefato. Testar tentativas curtas antes de empilhar épocas. O acesso adicional ao PubMed Central retornou HTTP 403. |
| Sessões e canais WAP · `dados.py` 60–92 | A ordem deriva de `full_date` por pessoa e tipo. O leitor usa os primeiros 16 EEG após excluir ruins e atribui nomes pela montagem padrão. | Preservar a sessão original e a ordem derivada. Verificar datas repetidas, horários, condições, mapa da touca, referência, eventos 769/770 e reparo anterior nos FIF e no master. Validar se `recording_id` corresponde a run. |
| Janelas · `rodar.py` 27–35 | A alternativa de run único divide linhas. Ao atribuir um run à primeira sessão sintética e duplicar cada linha para simular duas janelas, houve tentativas compartilhadas em 5 de 5 folds de `divisoes`. | Hoje há uma linha por tentativa e `juntar` rejeita duplicatas. Antes de expandir janelas, dividir por tentativa com chave dataset, participante, sessão, run e tentativa. Testar ausência de interseção e classes insuficientes. |
| Filtros · `dados.py` 18–25 | Recorte curto, reamostragem, corte em 300 amostras e filtro bidirecional 5–35 Hz podem produzir efeitos de borda. | Parametrizar duração e banda, testar bordas e documentar o alcance temporal. Separar essa variante da [receita oficial do UBM](ubm.md). |
| Cache e resultados · `dados.py` 28–39, `rodar.py` 54–105 | A primeira transferência verifica MD5, mas um arquivo existente é aceito sem conferência. Configuração e CSV podem revelar caminhos, datas e IDs. | Verificar integridade também na reutilização, testar retomada parcial e salvar partições explícitas, versões e revisões em diretório privado. Usar tempo de carga separado de ajuste e inferência. |

## Componentes a aproveitar por etapa

- **2** · Adaptar os exemplos FIF e MAT de `testar.py` para pytest. Manter a
  seleção por sessão, a validação de duplicatas e a convenção esquerda 0,
  direita 1. Conferir a inversão entre WAP (769/770) e Stieger (2/1).
- **3 e 4** · Preservar os pipelines de `modelos.py` com CSP–LDA e OAS no
  espaço tangente com SVM RBF ou regressão logística. O UBM usa lotes,
  inferência sem gradientes e mediana e intervalo interquartil por canal
  ajustados no treino. Fixar a revisão dos pesos. Para cache, respeitar a
  dependência dos embeddings em relação ao treino de cada fold.
- **6 e 10** · Reaproveitar a divisão por run, primeira sessão selecionada e
  participante reservado. Diferenciar primeira sessão solicitada da primeira
  disponível e confirmar a ordem antes de cada comparação prospectiva.
- **7** · Manter a avaliação sem reajuste de `interpretar.py`. Derivar os
  intervalos da janela real em vez de fixar três blocos de 100 amostras.
  Comparar oclusão com permutação e controlar sinais fora da distribuição.
  Uma queda após oclusão não demonstra causalidade nem ERD/ERS.
