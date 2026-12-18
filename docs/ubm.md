# Universal Brain Model para EEG

## Evidência e alcance

[Banville et al. (2026), apêndices A.4 e A.5][paper] descrevem um
transformer com tokenizadores específicos por modalidade, treinado para prever
sinais mascarados e características dos estímulos. Os resultados principais do
artigo usam o Large treinado por 396 mil passos. Os quatro checkpoints públicos
v0.1 seguem a receita de 90 mil passos com um subconjunto dos estudos. Não se
pode atribuir ao Tiny os resultados ou as 113,1 mil horas do corpus integral.

O [README][readme] e o [carregador oficial][loader] identificam os seguintes
modelos. As contagens aproximadas referem-se ao encoder, sem as projeções de
entrada das cinco modalidades.

| Modelo no Hub | Camadas | Dimensão por token | Parâmetros do encoder |
|---|---:|---:|---:|
| [XTiny](https://huggingface.co/facebook/universal-brain-xtiny) | 6 | 128 | 1,6 M |
| [Tiny](https://huggingface.co/facebook/universal-brain-tiny) | 12 | 192 | 5,3 M |
| [Small](https://huggingface.co/facebook/universal-brain-small) | 12 | 384 | 21 M |
| [Base](https://huggingface.co/facebook/universal-brain-base) | 12 | 768 | 85 M |

Na inspeção inicial, o proxy respondeu HTTP 403 ao tentar conectar à API
do Hugging Face para os quatro modelos. A listagem acima documenta o suporte
oficial. A disponibilidade de cada arquivo e a revisão dos pesos precisam de
confirmação no ambiente de execução. O carregador aceita `revision` para nomes
do Hub ou uma pasta local com `config.json` e `model.safetensors`. Registrar o
SHA da revisão do Hub separadamente da revisão do código e calcular hashes dos
arquivos locais. Código MIT, pesos [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Uso de pesquisa, sem diagnóstico ou decisões individuais.

## Sobreposição com o pré-treino

- **Stieger 2021 tem risco explícito de sobreposição.** A [grade de tamanhos][grid]
  seleciona `extended` inclusive para o Tiny. A [configuração EEG][eeg] inclui
  `Stieger2021Continuous` nesse conjunto. A lista indica elegibilidade e não
  identifica quais sessões ou participantes contribuíram para cada revisão.
  O código pode ignorar estudos indisponíveis.
- O artigo descreve a exclusão de estímulos de teste do NeuralBench e, nas
  divisões por indivíduo, dos sujeitos de validação e teste. O [NeuralBench
  para Stieger][stieger] usa quatro classes. Nossas divisões binárias e
  longitudinais podem conter sinais usados no pré-treino. Reconstruir e conferir
  os identificadores retidos na versão correspondente antes de alegar avaliação
  em sujeitos inéditos. Se isso for impossível, reportar a exposição como
  incerta, mesmo em LOSO e transferência, e comparar com um controle aleatório.
- **WAP** não foi identificado por esse nome na configuração EEG ou no artigo.
  Confirmar a proveniência e possíveis nomes alternativos com os responsáveis
  pelos dados. Ausência do nome não prova independência.

## Contrato de entrada e decisões para a etapa 4

1. A receita de pré-treino EEG usa 0,1–75 Hz, notch em 50 e 60 Hz,
   reamostragem a 200 Hz, escala robusta por canal e saturação em ±20.
   As janelas de pré-treino têm 8 s, com até 64 canais amostrados.
   O [processador][processor] usa os extratores definidos pelo checkpoint e
   prepara a gravação antes dos recortes. Auditar os filtros anteriores, a
   extensão temporal da filtragem e a origem das estatísticas de escala.
   Bloquear ajuste conjunto de treino e teste. Se for necessária adaptação
   usando uma gravação de teste inteira, tratar essa condição separadamente
   como transdutiva. Não empilhar automaticamente a banda de 5–35 Hz com
   essa receita.
2. Para entrada direta, `x` tem dimensões (janelas, canais, amostras) e
   `channel_positions` tem (janelas, canais, 3). Seguir a mesma ordem dos
   canais e usar MNI305 em **metros**. O [NeuralSet][channels] transforma
   posições da cabeça MNE via `fsaverage_head_to_mni()`. Trata-se de uma
   aproximação rígida para eletrodos digitalizados. Validar o referencial de
   origem e a montagem antes de converter. Coordenadas de um modelo padrão
   servem ao teste sintético e não comprovam a montagem do WAP.
3. No [tutorial EEG/MEG][tutorial], 1 s com 60 canais resulta em 120 tokens
   de dimensão 192 no Tiny. Cada trecho de 100 amostras de um canal gera
   um token. Usar intervalos semiabertos e conferir os índices de amostra.
   A janela [0,5 s, 2 s) tem 300 amostras. Já [0,5 s, 3,75 s) tem 650 e o
   [encoder consultado][encoder] completa o último trecho com zeros.
   Registrar o preenchimento e testar sua influência antes de comparar janelas.
4. O encoder achata os eixos de tokens. Verificar a ordem com a versão instalada
   e testar a correspondência entre canais e tempos antes de aplicar pooling
   espacial ou temporal. Excluir preenchimento do cálculo de médias quando
   aplicável. O teste com sinais sintéticos verifica a interface e a saída
   numérica. A qualidade das representações requer dados e divisões reais.

[paper]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/paper/universal_brain_model.pdf
[readme]: https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed
[loader]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/checkpoints.py
[grid]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/grids/scaling.yaml
[eeg]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/eeg.yaml#L120
[stieger]: https://github.com/facebookresearch/neuroai/blob/022998522288596e5ffd28e31453377daefc70ed/neuralbench-repo/neuralbench/tasks/eeg/motor_imagery/datasets/stieger2021.yaml
[processor]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/processor.py
[channels]: https://github.com/facebookresearch/neuroai/blob/022998522288596e5ffd28e31453377daefc70ed/neuralset-repo/neuralset/extractors/channels.py#L39-L44
[tutorial]: https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/tutorials/eeg_meg_decoding.ipynb
[encoder]: https://github.com/facebookresearch/neuroai/blob/022998522288596e5ffd28e31453377daefc70ed/neuraltrain-repo/neuraltrain/pretrain/encoder.py#L316-L356
