# Orientações permanentes

Leia README.md, ROADMAP.md e RESEARCH_QUESTIONS.md antes de alterar o escopo.
Trabalhe por etapas, com evidência inspecionável. Use português na documentação
principal e inglês em identificadores e figuras. Prefira funções pequenas em
`src/motor_imagery` e deixe notebooks para exploração sem lógica exclusiva.
Quando houver agentes especializados, distribua tarefas independentes e revise
as interfaces, fontes, testes e a integração final.

## Responsabilidades

1. **Data Engineering** — preservar originais e proveniência. Conferir unidades,
   montagem, eventos, duração, comportamento, exclusões e reparos nas fontes.
   Usar download seletivo e retomável. Nunca baixar um corpus por padrão.
2. **Machine Learning** — usar implementações oficiais e revisões fixadas.
   Comparar representações com classificadores equivalentes. Documentar custo,
   pesos aleatórios, congelamento, formas dos tensores e possíveis sobreposições.
3. **Neurophysiology and Interpretability** — distinguir alvo, resposta e feedback.
   Validar explicações com perturbações, controles nulos e medidas fisiológicas.
   Não inferir causalidade a partir da atenção.
4. **Statistics and Validation** — salvar partições idênticas entre modelos.
   Manter todas as janelas de uma tentativa juntas. Ajustar normalização, CSP,
   referência tangente, alinhamento e PCA apenas no treino. Usar validação aninhada
   para seleção. Isolar o teste final e declarar análises transdutivas. Tratar
   participantes como unidades independentes nas análises de grupo.
5. **Scientific Visualization and Reproducibility** — registrar configuração,
   commit, versões, sementes, pesos e revisão, partições, sessões, participantes
   pseudonimizados, exclusões e tempos em diretórios privados. Invalidar caches
   quando mudar qualquer entrada, transformação, peso ou ajuste por fold.
   Usar fundo branco, paleta acessível, unidades e pontos individuais quando
   apropriado. Exportar PNG a pelo menos 300 dpi e versões PDF e SVG.

## Antes de entregar

Execute `uv sync --locked`, `uv run --locked python -m pytest -q -rs` e confira
`git status --short`. Documente falhas e testes omitidos. Não apresente testes
sintéticos como resultados científicos. Não altere dados originais ou resultados
anteriores. Nunca versione identificadores, dados de participantes, dados clínicos,
caminhos privados, segredos, pesos ou embeddings. Revise também saídas e metadados
de notebooks. Use `configs/local.yaml` para caminhos reais. Verifique a licença
antes de redistribuir artefatos.
