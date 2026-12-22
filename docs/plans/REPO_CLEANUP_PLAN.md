# Plano: arrumação do repositório (2026-12-22)

Origem: auditoria só de leitura pedida pelo usuário (pastas, documentos, memória, código duplicado ou sem uso). **Nada abaixo foi
executado.** As três decisões do fim estão em aberto; cada etapa começa com o ok do usuário.

"Sem uso" = sem referência em código, YAML, notebook ou texto deste repo. O Winograd-FPGA (repo irmão) foi consultado para os
itens da seção "Usado pelo Winograd-FPGA". Os testes não foram rodados na auditoria.

## Regra que vale para tudo: o PCAD fica em 81eb309 até a fila acabar

Cada job (`scripts/slurm/train.sbatch`) e cada submissão do feeder leem a árvore de `~/dnn_study` na hora em que começam. O risco,
portanto, é o `git pull` no PCAD, não a edição no laptop.

- Trabalho na branch `chore/repo-cleanup`; merge na `main` e pull no PCAD só com a fila vazia e os runs sincronizados.
- Se um run precisar de correção antes disso, ela vai direto na `main`, pequena, e a branch faz rebase.
- Não mudam: nomes de experimento, nomes de modelo com resultado, caminhos de `outputs/`, chaves de `state_dict`.
- Estado em 2026-12-22: ~120 runs por fazer = 30 no Slurm + 92 em filas (`queue_wave2_normal` 78, `queue_mixed_short` 12,
  `queue_wave3_kd_nols` 2, esta à espera do professor via `~/nols_chain.sh`). Phases 11, 13, 15, 16 e 17.
- `~/queue_phase16_seed42.txt` tem 14 linhas e nenhum feeder: os 14 runs já estão sincronizados. É sobra; não religar.

## Etapa 1 — memória, documentos e remoções (pode começar já)

### 1a. Memória do Claude (~200 KB, fora do repo)
- Juntar os seis arquivos de ondas (`followup_runs`, `wave2`, `wave3`, `wave4`, `mixed_kernels`, `unit_hybrids`) em um só, com o que falta.
- Remover os resolvidos ou superados: `phase9_notebook_data_gap`, `phase11_geometry_controls`, `vgg_factorial`. Antes, conferir
  que o que têm de útil está nos logs.
- Encurtar `laptop_cleanup_hestia_backup` (20 KB). Corrigir as descrições vencidas: `article_kernel` ainda fala em Phases 11-13,
  `phase12_plan` ainda diz que os 71 runs estão na fila.
- Consertar 12 links `[[...]]` quebrados: a maioria é `_` no lugar de `-`; dois ou três apontam para memórias apagadas.

### 1b. Documentos
| Onde | Problema | O que fazer |
|---|---|---|
| `TODO.md` | 570 linhas, 15 itens abertos; o de BN folding está aberto e terminou em 2026-12-19 | só o que está aberto; o resto já está nos logs |
| Layout do repo | descrito em `README.md`, `CLAUDE.md` e `docs/REFERENCE.md` (~450 linhas só neste) | uma versão curta no `CLAUDE.md`; o README aponta para ela; o detalhe por arquivo vai para a docstring do arquivo |
| `docs/plans/` | documentos vivos (`BEST_MODELS`, `MODELS`, `PROTOCOL`) misturados a planos encerrados | encerrados em `docs/plans/archive/`: `PHASE6`-`PHASE9`, `PHASE13_CLOSEOUT`, `WINOGRAD_FPGA_BITWIDTH` |
| `docs/logs/PHASE7_{QUICKSTART,MULTINODE}.md` | são guias, não logs | um guia só, fora de `logs/` |
| `README.md` | para na Phase 14 | incluir 15-17 |
| Caminhos que não existem | 36 em 21 arquivos | corrigir só nos documentos vivos e nos comentários de código; vários são do repo irmão: dizer isso no texto |

Logs datados não são editados: são o histórico.

### 1c. Remoções (o histórico do git guarda tudo)
| O quê | Tamanho | Nota |
|---|---|---|
| `scripts/phase7/{backfill_gzip,backfill_int8_size,backfill_int8_size_segmentation,measure_true_model_size_detection,measure_true_model_size_segmentation}.py`, `scripts/oneoff/` (3), `scripts/pcad/{migrate_pcad_gitignored,rerun_qat_fused,submit_phase_7_multinode,submit_phase_7_simple}.sh`, `scripts/phase6/phase6_eixo3_stats.py` | 1.583 linhas | já cumpriram a função; os pares detecção / segmentação são quase cópias. O notebook da Phase 7 cita os dela em texto: trocar pelo hash do último commit que os tem. `rerun_qat_fused.sh` só sai se não houver mais QAT a refazer |
| `environment.yml` | 1 arquivo | conda, que nem o laptop nem o PCAD usam; `requirements.txt` é a fonte. Ajustar a menção em `ml/reporting.py` |
| 108 figuras que nenhum texto ou script cita | parte dos 34 MB de `results/figures_generated/` | 73 são `dynamics_*.png`, que `training_dynamics.ipynb` gera; 21 são de `archive_adamw_recipe`; 14 das Phases 1-6. Tira da árvore, não do histórico |
| 5 branches remotas | — | `docs/article-phases-11-13`, `fix/report-audit`, `ml_utils-refactoring`, `pcad`, `phase-14-winograd`: nenhum commit fora da `main` |

### Usado pelo Winograd-FPGA: não remover sem combinar lá
A primeira versão desta auditoria listava estes como remoção; a busca no repo irmão mostrou que ele os usa.
- `ml/yolov2.py` (404 linhas, nada daqui importa): `confere_yolo_rtl.py` o lê em `~/Documents/dnn_study/ml/yolov2.py`, e
  `yolo_rtl_v3.sh` procura o processo pelo caminho. Mover para lá exige mudar os dois.
- `configs/experiments/{wino_*,budget_unico*}.yaml` (9) e `scripts/pcad/preflight_budget_unico.py`: receita antiga aqui
  (`archive_winograd_old_recipe/`), mas `pcad_snapshot.sh` e `pcad_seed43.sh` os leem no clone `~/dnn_study_m7` (504d3c4). O clone tem a
  própria cópia: só quebra se alguém der pull nele.
- `scripts/winograd_fpga/dump_layer_configs.py`: gera os `layer_configs` de lá. Fica.

## Etapa 2 — análises (na branch, com a fila rodando)

Nenhum job importa estes módulos.

1. **`scripts/analysis/`**: 11 arquivos fora da Phase 11 usam `scripts/phase11/analyze_geometry.py` como biblioteca, e há ciclos de
   import (`analyze_geometry` ↔ `design_figures` ↔ `factor_effects`, `analyze_geometry` ↔ `papers.english` e `slides`,
   `winograd_numerics` ↔ `papers.macros`), hoje contornados com imports dentro de função. Separar em carga de runs (`load`, `ROOT`,
   `RUNS`), estilo (`savefig`, cores, rótulos, vírgula decimal) e estatística (`noise_band*`). A Phase 11 passa a importar dali.
2. **`scripts/papers/macros.py`** (1.338 linhas): `kernel`, `recovery` e `winograd` têm 363-375 linhas cada. Um módulo por paper e
   um com os auxiliares; a linha de comando não muda.

**Aceite:** todas as tabelas CSV / JSON de `results/` idênticas byte a byte antes e depois; `python -m scripts.papers.macros --check`
passa; figuras comparadas por pixel; testes das Phases 11-17, papers e slides passam, por arquivo.

## Etapa 3 — núcleo (só com a fila vazia)

Em ordem de ganho; um commit por item.

1. **`scripts/train.py`**: `run_experiment` tem 453 linhas. Uma função por estágio (FP32, QAT, qat_wino, INT8) e uma para o resumo.
2. **Loop de treino**: `DistillationTrainer._train_one_epoch` copia o do `Trainer` para trocar a loss. Um método `_loss` no `Trainer`
   resolve.
3. **`ml/det_seg_models.py`**: `build_qat_ssd_detector` / `build_qat_deeplabv3_segmenter` e os dois `convert_*` têm o mesmo corpo.
4. **`models/`**: 20 classes repetem o mesmo `forward`. Uma classe base, sem renomear atributos.
5. **Seeds**: 70 dos 166 YAMLs são réplicas. 38 mudam só `seed` e `name`: `--seed` os substitui e mantém o diretório `<exp>_seed43`.
   Dos outros, 20 rodam menos modelos, 10 trocam o professor da destilação e 2 não têm YAML base: ficam. `resolved_config.json` já
   guarda a config completa de cada run.
6. **Registry**: 580 dos 831 modelos registrados não têm YAML, resultado nem citação; vêm de grades `product(...)` em
   `ml/model_registrations.py`. Registrar só as células usadas.

**Aceite:** por arquivo, `test_config`, `test_registry`, `test_train_*`, `test_trainer_smoke`, `test_det_seg_*` e `test_quantization` (em
fatias `-k`; nunca `pytest tests` inteiro); chaves de `state_dict` iguais em todos os modelos registrados; um checkpoint salvo por
família reproduz os logits de teste; `scripts.train --smoke` antes e depois. Só então merge, pull no PCAD e um job `--smoke` lá.

## Fora do plano
- **Reagrupar `outputs/`** (as Phases 12-17 são planas, a 11 é agrupada): quebraria caminhos no PCAD, no sparse-checkout, nas análises e
  no repo irmão, por ganho só estético.
- Reescrever o histórico do git, os logs datados e os notebooks das Phases 1-10.

## Decisões em aberto
1. Apagar os scripts de uso único da 1c? Recomendado: sim.
2. `ml/yolov2.py`: mover para o Winograd-FPGA ou deixar aqui? Recomendado: deixar até o artigo ISCAS fechar.
3. Começar a etapa 1?
