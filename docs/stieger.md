# Stieger 2021 — inspeção para a etapa 2

O primeiro recorte será a **tarefa horizontal LR**. O [leitor da etapa 2](datasets.md) permite ler os arquivos MAT originais por participante e sessão e usar o MOABB para conferência. Sua conversão para MNE concatena as tentativas em um único run por sessão e não exporta todos os campos comportamentais nas anotações. Isso inviabiliza recuperar só do objeto convertido as divisões por run de que precisamos.

## Fontes e alcance da verificação

- Stieger, J. R., Engel, S. A. e He, B. (2021). [Continuous sensorimotor rhythm based brain computer interface learning in a large population](https://doi.org/10.1038/s41597-021-00883-1). *Scientific Data*, 8, 98. [Registro do conjunto no Figshare](https://doi.org/10.6084/m9.figshare.13123148).
- Foram consultados o resumo, a descrição dos métodos e o código de [Stieger2021 no MOABB](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/stieger2021.py), em especial `METADATA`, `data_path` e `_get_single_subject_data`. A versão consultada do arquivo tem SHA-256 `aa08892f5d076657e02574bfd56edb16368ce99b18246b1056a0531fc0f738d4`.
- O proxy recusou o acesso ao texto integral na Nature, à API do Figshare e à consulta na Europe PMC (HTTP 403). A descrição abaixo é **indireta**. Antes de fixar a segmentação, conferir o artigo, o dicionário de dados e uma sessão real. Nenhum EEG foi baixado ou analisado.

## Tarefa e tempo

Segundo a documentação consultada, há 62 participantes e até 11 sessões por pessoa. Uma sessão completa tem dois blocos de cada tarefa (LR, vertical UD e bidimensional 2D), três runs por bloco e 25 tentativas por run. Assim, esperamos seis runs LR e 150 tentativas LR antes das exclusões. Conferir os identificadores originais em vez de reconstruí-los pela contagem. Os alvos horizontais também podem ocorrer na tarefa 2D. Filtrar a tarefa **antes** de selecionar os alvos. O mapeamento do MOABB usa `TrialData.targetnumber` 1 para direita e 2 para esquerda. O desfecho do cursor deve ficar em coluna separada.

| Referência | Evidência e implicação |
| --- | --- |
| Intervalo entre tentativas | O resumo metodológico informa 2 s. Conferir se esse período integra o sinal armazenado antes de usá-lo como baseline. |
| Apresentação do alvo | A documentação descreve 2 s antes do controle. Preservar o instante do alvo separado do início do movimento do cursor. |
| Feedback visual | Controle por até 6 s, com atualização do cursor a cada 40 ms. A duração varia. A atividade observada pode incluir resposta visual e correções de trajetória. |
| Zero do arquivo | O leitor exige `BCI.time[i][2 * SRATE] == 0`, marca ali o alvo e chama o instante de *cue*. Esse índice por si só não identifica o evento físico. Verificar se zero corresponde ao alvo ou ao início do feedback comparando o vetor temporal, a duração e os marcadores originais. |

Compare o [deslocamento calculado pelo leitor](datasets.md) com a duração da pista. Se o zero corresponder ao alvo, [0,5, 2) s representa a parte final da pista. Se o zero corresponder ao início do feedback, a pista ocuparia [−2, 0) s. Nesse caso, a janela [0,5, 2,0) s relativa ao alvo corresponde a [−1,5, 0) s no arquivo. A mesma janela relativa ao feedback mede outro período. A janela [0,5, 3,75) s relativa ao alvo atravessa as duas fases. Salvar a referência temporal junto de cada janela e rejeitar cortes que ultrapassem as amostras da tentativa. Nunca completar uma janela usando a tentativa seguinte.

## Verificações planejadas para uma sessão

1. Solicitar explicitamente participante e sessão. Conferir versão, nome, tamanho e hash do arquivo contra o manifesto do Figshare. Na retomada, verificar cada par solicitado mesmo que o diretório já contenha outros arquivos. Manter originais intactos em área ignorada pelo Git.
2. Inspecionar `BCI.SRATE`, `data`, `time`, `chaninfo` e `TrialData`. Verificar dimensões, unidades, posições, referência, filtros de aquisição e canais ruidosos antes de converter ou interpolar. O MOABB informa 1.000 Hz, aplica fator 10⁻⁶ aos sinais, seleciona canais por montagem padrão e interpola canais ruins por padrão. Registrar qualquer diferença frente aos arquivos e ao WAP.
3. Preservar participante, sessão, bloco, run, tentativa, tarefa, alvo, acerto, erro, timeout, duração e qualidade. Confirmar a codificação dos desfechos no dicionário. Manter uma tabela de exclusões com motivos separados para artefato (`artifact != 0` no MOABB) e duração insuficiente. Não selecionar apenas acertos.
4. Comparar contagens e duração por classe, sessão e desfecho antes e depois do corte. O MOABB usa `triallength >= tmax`. O leitor deste projeto verifica o limite do resultado no referencial da janela. Janelas longas podem excluir sucessos rápidos e induzir viés na análise de aprendizagem. Definir o recorte primário antes da avaliação final e manter todas as janelas de uma tentativa na mesma partição.
5. O controle horizontal usa potência alfa lateralizada em C4 e C3. Uma associação com essas regiões durante o feedback pode refletir também o mecanismo de controle. Separar fases e documentar as diferenças de feedback, montagem e protocolo em relação ao WAP antes de inferir transferência ou equivalência fisiológica.

O adaptador `Stieger2021Continuous` do NeuralFetch 0.5.0 em
`neuralfetch/studies/moabb2025.py` especifica `fix_bads=False` e quatro
eventos (direita, esquerda, ambas as mãos e repouso). Essa diferença em
relação à interpolação padrão do MOABB importa para comparar entradas e
avaliar a possível [sobreposição com o UBM](ubm.md).
