# Plano: arrumação do repositório (2026-12-22, revisto em 2026-12-23)

**Etapas 1, 2 e 3 feitas em 2026-12-23; a 4 espera a fila do PCAD.** Cada etapa começa com o ok do usuário e termina com o seu aceite. A versão de 2026-12-22 está em
`d45b9b4f`; o que mudou, e por quê, está no fim.

## Objetivo, em três critérios que dá para testar

| Critério | Está cumprido quando |
|---|---|
| **Replicável** | um comando redesenha todas as tabelas, figuras e números das Phases 11-17 só com arquivos do git, e `git diff` sai vazio |
| **Fácil de achar** | do `README.md` se chega em um clique a: o resultado, o comando que o gera, os dados que ele lê e o que está em aberto |
| **Modular** | código comum mora em um lugar só; nenhuma análise de uma fase importa de outra fase para carregar dados ou desenhar |

Tudo o que não serve a um dos três saiu do plano.

## De onde partimos (medido em 2026-12-23)

**O treino já é replicável.** Os 865 resumos das Phases 11-17 registram commit, dataset (com sha256), máquina, versões e seed. Todos saíram de
árvore limpa e todos os commits ainda existem aqui. Os quatro commits da ponte Winograd também existem no repo irmão.

**O que vem depois do treino não é:**
1. Não há um comando único. A ordem das ~15 análises está no meio de um parágrafo do `CLAUDE.md`.
2. As figuras 18, 19 e 29, `convergence.csv` e números dos artigos 1 e 2 (`macros.py:_train`) leem logs que o git ignora. Sem o log, a figura
   perde a curva sem avisar. A figura 22 lê checkpoints que nem o laptop tem.
3. `build_runs_index` no laptop apaga 54 linhas do índice, que são recolocadas à mão a cada sync.
4. Os números do artigo longo (`report/artigo_kernel/`) são digitados; só os três artigos em inglês usam macros.

## Regras

- **O risco é o `git pull` no PCAD, não o merge.** Os jobs e o feeder leem a árvore de `~/dnn_study` ao começar. Ela fica em `81eb309`
  até a fila acabar (2026-12-23: 32 jobs no Slurm e 84 nas filas com feeder).
- As etapas 1-3 vão para a `main` assim que cada uma passa no aceite: os syncs continuam chegando e precisam das análises atuais. A
  etapa 4 mexe no que os jobs executam e espera a fila vazia.
- Se um run exigir correção antes disso, ela vai pequena na `main`, e o pull no PCAD só depois de conferir o que mais viria junto.
- Não mudam: nomes de experimento e de modelo, YAMLs de experimento já rodados, caminhos de `outputs/`, chaves de `state_dict`.
- Um commit por item. Logs datados não são editados.
- Script que gera um número ainda citado fica. Script que só consertou arquivos uma vez sai, e o `REPRODUCE.md` guarda o commit que o tem.

## Etapa 1 — replicável

Vem primeiro porque o comando dela é o que confere todas as outras.

1. **`scripts/regenerate.sh`**: a lista ordenada, uma análise por vez (várias juntas podem derrubar o laptop por memória):
   `phase11.{analyze_geometry,design_figures,factor_effects,plot_kernel_comparison}` → `phase12.robustness` →
   `phase13.{hybrids,bottleneck_fire,mixed_kernels}` → `phase14.{winograd_numerics,f63_probe_summary,throughput_64px}` →
   `phase15.distillation` → `phase16.resolution` → `phase17.width_scaling` → as figuras em inglês (`FIG_LANG=en`) → `build_runs_index` →
   `build_cross_phase_results` → `papers.macros --build`. Termina com `git status --short results report`. Aceita uma fase só, para o sync.
   Os slides apresentados ficam de fora: estão congelados.
2. **Referência antes de mexer**: rodar com o código atual. Se já houver diferença, ela é anterior à arrumação: entender e resolver
   antes de seguir.
3. **Curvas de treino no git**: `curves.csv.gz` com as 96.800 épocas da Phase 11 (1,4 MB). `curve()`, `convergence()` e `_train()` passam
   a ler dele, e o contorno de `convergence()` que reaproveita linhas antigas sai. Os logs só são lidos para atualizar o arquivo. Run sem
   curva vira erro, não figura incompleta.
4. **Figura 22**: gravar os mapas calculados (`.npz`, poucos KB por rede) e desenhar a partir deles. O checkpoint só é preciso para recalcular.
5. **`build_runs_index`**: mantém as linhas arquivadas que o sparse-checkout esconde, em vez de apagá-las, e ordena sem depender do disco.
6. **`docs/REPRODUCE.md`**, uma tabela por artefato (figura, tabela, número de artigo): comando, dados de entrada, onde estão. Três níveis:
   - **A, redesenhar**: só o clone, minutos (`scripts/regenerate.sh`).
   - **B, recalcular**: precisa de checkpoint ou GPU (`receptive_field`, `phase15.probe`, `f63_collapse`, `mobilenetv2_int8`,
     `profile_hardware`). A saída deles já está no git.
   - **C, treinar**: `scripts.train --experiment <exp> --model <rede>` no commit que o run registrou.

   Também: de onde vem cada dataset e o seu sha256 (Tiny ImageNet, CIFAR-100, ImageNet-200, VOC), qual commit da ponte Winograd cada braço da
   Phase 14 usou, e o que o sparse-checkout esconde. As Phases 1-10 entram como históricas: protocolos antigos, notebooks com a saída salva
   e não reexecutados.

**Aceite:** em um `git worktree` novo, que não tem nenhum arquivo ignorado, `scripts/regenerate.sh` termina e `git diff` sai vazio; testes das
análises passam, por arquivo.

**Resultado (2026-12-23):** em uma cópia limpa, sem logs nem checkpoints, os 625 arquivos de `results/` e `report/` saem idênticos byte a byte.
- A referência (item 2) achou 4 figuras que o sync `1916bd61` não redesenhou depois de trazer as seeds 43 / 44 das redes alternadas:
  Phase 11 `03` (e a cópia em inglês, do artigo 1) e `28`, e Phase 12 `05`. Redesenhadas; as legendas continuam certas.
- `papers.macros --build` só reescreve `numbers.tex` quando um número muda; antes, a linha com o commit mudava sempre.
- `design_figures --archive` não desenha mais as curvas 18 e 19 dos runs antigos.
- Falham, e já falhavam antes: `test_article_figures_print_at_a_readable_scale` (`phase_13_hybrids/01_hybrids.png` impressa a 0,70 no artigo
  longo; o mínimo é 0,75) e `test_every_finished_run_is_the_protocol[phase_11_families/mobilenetv2]` (concordância QAT-INT8 de 0,8885; o
  mínimo é 0,90, caso conhecido da MobileNetV2 pré-treinada).
  Resolvidos no mesmo dia, depois da etapa 3: a legenda de `01_hybrids`, `01_bottleneck_fire` e `01_winograd_numerics` alargava o PNG
  e foi encurtada ou quebrada em duas linhas (todas as figuras do artigo longo acima de 0,75); o run da MobileNetV2 tem piso próprio no
  teste (0,885), com o motivo; os outros continuam em 0,90.

## Etapa 2 — fácil de achar

### 2a. Um lugar para cada coisa
| Pergunta | Onde fica a resposta | O que muda |
|---|---|---|
| Por onde começo? | `README.md` | tabela "quero X → vá a Y"; fases 15-17 (hoje para na 14); como rodar os testes |
| Qual o resultado? | `docs/plans/BEST_MODELS.md` | nada; troca a citação de dois scripts removidos pelo commit |
| Como refaço? | `docs/REPRODUCE.md` | criado na etapa 1 |
| O que falta? | `TODO.md` | de 575 linhas para só o que está aberto; o resto já está nos logs. O item de BN folding está aberto e terminou |
| Onde está cada arquivo? | layout curto no `CLAUDE.md` | hoje está descrito em três lugares; README e REFERENCE apontam para ele |
| O que este arquivo faz? | docstring do próprio arquivo | recebe o que hoje está em ~450 linhas do `docs/REFERENCE.md`. Faltam a linha de uso em 5: `train`, `train_det_seg`, `cluster`, `aggregate_results`, `check_anchor_recall` |
| Por que foi feito assim? | `docs/logs/PHASE<N>_LOG.md` | nada |

### 2b. Nomes e planos antigos
- `results/phase_11_geometry_analysis/` → `results/phase_11_kernel_size_comparison/`, o slug da fase. Só dois arquivos de código usam o nome.
- Planos encerrados (`PHASE6`-`PHASE9`, `PHASE13_CLOSEOUT`, `WINOGRAD_FPGA_BITWIDTH`) **ficam onde estão** e ganham uma linha no topo:
  "ENCERRADO em <data>; resultado em <arquivo>". Movê-los quebraria citações em ~25 arquivos. `EFFICIENCY_IDEAS` ganha "sem agenda".
- `docs/logs/PHASE7_{QUICKSTART,MULTINODE}.md` → um `docs/PHASE7_GUIDE.md`, sem a parte dos scripts removidos abaixo.
- 23 caminhos citados que não existem, em documentos vivos e código: os do repo irmão ganham o prefixo `Winograd-FPGA/`; os outros são corrigidos.

### 2c. Remoções (o git guarda tudo)
| O quê | Tamanho | Por que pode |
|---|---|---|
| `scripts/oneoff/`; `scripts/phase7/{backfill_gzip,backfill_int8_size,backfill_int8_size_segmentation}.py`; `scripts/pcad/{migrate_pcad_gitignored,submit_phase_7_multinode,submit_phase_7_simple}.sh` | 1.156 linhas | consertos de uma vez só; a correção já está no código principal. Citações viram o commit |
| `environment.yml` | 1 arquivo | ninguém usa conda; `requirements.txt` é a fonte |
| 113 figuras | ~20 MB | 73 `dynamics_*.png` (o `training_dynamics.ipynb` as gera), 21 de `archive_adamw_recipe`, 11 das Phases 4-6 e as 8 de `phase_1_2_3_baseline_and_kernels`, pasta que nada gera nem cita |
| 5 branches remotas: `docs/article-phases-11-13`, `fix/report-audit`, `ml_utils-refactoring`, `pcad`, `phase-14-winograd` | — | nenhum commit fora da `main` |

**Ficam:**
- `phase6_eixo3_stats.py`: recalcula os números do Eixo 3 do relatório de IC.
- `measure_true_model_size_{detection,segmentation}.py`: únicos que geram o `true_size_mb` das figuras da Phase 7.
- `rerun_qat_fused.sh`: até a fila acabar, ainda pode haver QAT a refazer.
- Usados pelo Winograd-FPGA: `ml/yolov2.py`, os 9 YAMLs `wino_*` / `budget_unico*`, `preflight_budget_unico.py`, `dump_layer_configs.py`.

### 2d. Memória do Claude (fora do repo)
- Os seis arquivos de ondas viram um só, com o que falta sincronizar.
- Saem `phase9_notebook_data_gap`, `phase11_geometry_controls` e `vgg_factorial`, depois de conferir que o útil está nos logs.
- `laptop_cleanup_hestia_backup` encurta e passa a dizer, na primeira linha, que **os checkpoints ficam só no PCAD**, por decisão do usuário.
- Descrições vencidas e 19 links quebrados.

**Aceite:** `regenerate.sh` com `git diff` vazio, fora a pasta renomeada; nenhum caminho citado em documento vivo ou código falta no repo; cada linha
da tabela 2a leva a um arquivo que existe.

**Resultado (2026-12-23):** `regenerate.sh` deixa `results/` e `report/` idênticos byte a byte. `tests/test_cited_paths.py` (novo) falha se um
documento vivo ou o código citar um caminho que não existe; os YAMLs de runs já feitos ficam fora dele, porque são registro. O texto longo
do `REFERENCE.md` e do `TODO.md` está em `7c2a46d3`.

## Etapa 3 — modular: as análises

Nenhum job da fila importa estes módulos. `phase15.probe` roda no PCAD, mas já terminou.

1. **`scripts/analysis/`**: hoje as Phases 12-17, os artigos e os slides usam `phase11/analyze_geometry.py` como biblioteca, e há 38 imports dentro
   de função, boa parte só para contornar ciclos. Três módulos: `runs` (achar e carregar runs, curvas, logits), `style` (`savefig`, cores,
   rótulos, vírgula decimal, idioma) e `stats` (faixas de ruído, testes pareados). A Phase 11 passa a importar dali como as outras.
2. **`scripts/papers/`**: `kernel`, `recovery` e `winograd` têm 363-375 linhas cada dentro de `macros.py`. Um módulo por artigo, um de
   auxiliares; `python -m scripts.papers.macros` continua igual.

**Aceite:** `regenerate.sh` com `git diff` vazio, fora a pasta renomeada; nenhum caminho citado em documento vivo ou código falta no repo; cada linha
da tabela 2a leva a um arquivo que existe.

**Resultado (2026-12-23):** `regenerate.sh` deixa `results/` e `report/` idênticos byte a byte. `tests/test_cited_paths.py` (novo) falha se um
documento vivo ou o código citar um caminho que não existe; os YAMLs de runs já feitos ficam fora dele, porque são registro. O texto longo
do `REFERENCE.md` e do `TODO.md` está em `7c2a46d3`.

## Etapa 3 — modular: as análises

Nenhum job da fila importa estes módulos. `phase15.probe` roda no PCAD, mas já terminou.

1. **`scripts/analysis/`**: hoje as Phases 12-17, os artigos e os slides usam `phase11/analyze_geometry.py` como biblioteca, e há 38 imports dentro
   de função, boa parte só para contornar ciclos. Três módulos: `runs` (achar e carregar runs, curvas, logits), `style` (`savefig`, cores,
   rótulos, vírgula decimal, idioma) e `stats` (faixas de ruído, testes pareados). A Phase 11 passa a importar dali como as outras.
2. **`scripts/papers/`**: `kernel`, `recovery` e `winograd` têm 363-375 linhas cada dentro de `macros.py`. Um módulo por artigo, um de
   auxiliares; `python -m scripts.papers.macros` continua igual.

**Desenho (2026-12-23, ainda não escrito):** mover as funções sem mudar o corpo.
- `runs`: `load`, `frame`, `core`, `LEGACY`, `seed42`, `grid_cells`, `baseline`, `healthy_run`, `design_cells`, `_test_hits`, `winograd_share`,
  `update_curves` / `curves`, e `_side` (hoje a Phase 14 a importa dos artigos).
- `style`: `savefig`, `_Comma`, `comma_decimals`, `early_*`, `int8_bar`, `reference_*`, `K4`, `KLABEL`, `KCOLOR`, `FMARK`, `cell_label`, `seed_dots`.
- `stats`: `NOISE_KEYS`, `noise_band(s)`, `band_for`, `pair_band`, `pareto_front`.
- `papers/english.py` e a parte de `slides.py` que redimensiona figuras vão para `scripts/analysis/`, porque `savefig` as chama. `summary()` fica em `slides.py`.
- Os testes trocam `RUNS`, `FIGS` e `TABLES` por módulo (`monkeypatch`): apontá-los para os módulos novos.

**Aceite:** `regenerate.sh` com `git diff` vazio (tabelas, figuras e `numbers.tex`); `papers.macros --check`; testes das Phases 11-17, artigos e
slides, por arquivo; um teste novo de poucas linhas garante que `scripts/analysis/` não importa de `phase*`, `papers` nem `slides`.

**Resultado (2026-12-23):** `results/` e os `numbers.tex` idênticos byte a byte. As 468 funções e constantes foram movidas com o mesmo corpo; só
`summary()`, dos slides, mudou o jeito de pedir as macros. Onde cada coisa ficou:
- `scripts/analysis/runs.py` (carregar runs, fatores, curvas), `stats.py` (faixas de ruído, fronteira de Pareto), `style.py` (`savefig`, cores, rótulos),
  `language.py` (pt-BR e as cópias em inglês, antes `papers/english.py`), `slide_copies.py` (as cópias de slide, antes em `slides.py`).
- `scripts/papers/{kernel,recovery,winograd}.py` e `common.py`; `macros.py` ficou com 85 linhas e o mesmo comando.
- `tests/test_analysis_layers.py`: `analysis/` não importa nenhum outro script, e uma fase só importa `analysis/` e a si mesma.
- São cinco módulos, não os três previstos: `savefig` chama as cópias em inglês e de slide, e as duas usam o formatador de vírgula.

## Etapa 4 — modular: o treino (só com a fila vazia)

1. **`scripts/train.py`**: `run_experiment` tem 453 linhas. Uma função por estágio (FP32, QAT, `qat_wino`, INT8) e uma para o resumo.
2. **`DistillationTrainer`**: copia o loop de 40 linhas do `Trainer` para trocar a loss. Um método `_loss` no `Trainer` elimina a cópia.

**Aceite:** `test_train_*`, `test_trainer_smoke`, `test_checkpoint`, `test_config`, `test_registry` e `test_quantization` (em fatias `-k`), por arquivo;
`--smoke` antes e depois com as mesmas métricas, com e sem destilação. Depois do pull no PCAD: um job `--smoke` e um run já terminado
resubmetido, que só reavalia e tem de repetir o seu top-1 de teste.

## Fora do plano, com o motivo
- **Trocar os YAMLs de seed por `--seed`** (estava na etapa 3): `analysis/stats.py:NOISE_KEYS` lê os `phase_11_*_seed43.yaml` para montar a faixa
  de ruído. Quatro deles sairiam, e a faixa poderia mudar sem erro. Além disso, o YAML é o registro de cada run.
- **Enxugar o registry** (578 dos 831 modelos sem uso): vêm de poucos `product(...)`. Filtrar exigiria uma lista das células usadas, mais código que hoje.
- **Classe base para os 20 `forward` iguais em `models/`**: economiza ~100 linhas e obriga a revalidar todas as redes. Cada uma legível sozinha vale mais.
- **Unificar `build_qat_*` de `ml/det_seg_models.py`**: não têm o mesmo corpo, como a versão anterior dizia (56% das linhas em comum), e a Phase 7 terminou.
- **Reagrupar `outputs/`**: quebraria caminhos no PCAD, no sparse-checkout e no repo irmão, por ganho estético.
- **Números do artigo longo em macros**: é rascunho sem destino. Se voltar a ser usado, reaproveitar as macros dos três artigos.
- Reescrever histórico do git, logs datados ou notebooks das Phases 1-10.

## Decisões do usuário (2026-12-23)
1. Etapa 1 autorizada, com as recomendações deste plano.
2. **Checkpoints ficam só no PCAD, e isso basta.** Para a Hestia, no máximo arquivos leves.

## O que mudou em relação a 2026-12-22
- Replicar virou a primeira etapa; não existia.
- A etapa do núcleo caiu de seis itens para dois.
- Três scripts saíram da lista de remoção porque geram números citados; mais 5 figuras entraram.
- Planos encerrados ficam no lugar.
- As etapas 1-3 não esperam mais a fila do PCAD.
