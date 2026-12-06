# Plano de artigos: como dividir o projeto (decidido em 2026-12-03)

Recomendação do Claude de 2026-12-02, **aprovada pelo usuário em 2026-12-03**: os três artigos abaixo, aproveitando o
`report/ic_report/` e o que o projeto tem como um todo (seção "O que se aproveita"). **Nada foi implementado ainda**: o próximo
passo está no fim. A pergunta de partida foi: desconsiderando os textos já escritos (`report/ic_report/`,
`report/artigo_kernel/`, ambos com mais de 20 páginas), quantos artigos o projeto sustenta, quais e em que ordem.

## Critério

Cada artigo responde **uma pergunta**, com dados de **um protocolo**, e tem ~8–10 páginas no formato do evento.

O corte segue a linha do protocolo:

- **Fases 11–15:** receita única (`configs/experiments/_protocols/no_patience.yaml`), seeds e controles. São a evidência
  sólida.
- **Fases 1–4 e 6–9:** protocolos antigos, com early stopping e diferenças de BN, head e geometria entre os modelos
  comparados. O próprio `BEST_MODELS.md` registra que, na receita única, a maior parte dos ganhos antigos era do protocolo.
  Essas fases não sustentam um artigo sem ser refeitas.

## Os três artigos, na ordem recomendada

| # | Artigo | Fases | Situação (2026-12-06) |
|---|---|---|---|
| 1º | Quanto custa restringir o kernel | 11 + 12 | pronto, nenhuma run pendente |
| 2º | O custo do Winograd empacotado em FPGA: acurácia e throughput por tamanho de tile | 14 | pronto: os braços `su` e `ranked` chegaram em 2026-12-03, nenhuma run pendente |
| 3º | Como recuperar a perda com kernels pequenos | 13 + `phase_11_families` + 15 | pronto: as seeds das famílias (6 de 6) e as 12 runs de KD da Fase 15 chegaram em 2026-12-06, nenhuma run pendente |

### 1. Quanto custa restringir o kernel (Fases 11 + 12)

**Pergunta:** quanto se perde de 11-5-3 para 3×3 e para 2×2, e essa perda vem do kernel ou da capacidade?

**Achados:**
- 3×3 → 2×2 custa −2.5 pp e economiza 54 % dos MACs.
- Nos controles de largura com GAP + BN, o 2×2 custa exatamente os MACs que economiza (53.83 contra 53.81, 3 seeds).
- Com head FC + Dropout + BN, a perda é do kernel: −2.7 pp mesmo com a largura igualada.
- O kernel é fator de segunda ordem: stride vale +9.7 pp, BN +5.2, Dropout +4.9 e pré-treino +4.1. Kernel 5×5 não compensa.
- O efeito do INT8 não depende do kernel (ρ = +0.06).
- A ordem dos kernels se mantém com lr ×0.5 e ×2 e no CIFAR-100 (τ de Kendall = +1).
- Os blocos 2×2 no VGG16 e na ResNet-18 também entram.

**Por que é o primeiro:** é a base dos outros dois. Define a receita, o piso de ruído e a pergunta central, e o 2 e o 3 citam ele.
Também é o único que não depende de nada externo.

**Metodologia que entra aqui:** os falsos ganhos de INT8 vêm de runs com melhor época cedo (26 de 166, em que o QAT continua
treinando), e a independência de máquina (TF32 desligado, qnnpack, guard de concordância).

### 2. O custo do Winograd empacotado em FPGA (Fase 14)

**Pergunta:** o que o datapath INT8 empacotado custa em acurácia e entrega em throughput, por tamanho de tile?

**Acurácia:** mediana sobre 16 redes de F(2,3) −0.16, F(4,3) −6.3 e F(6,3) −40 pp.
- **Mecanismo do colapso do F(6,3):** o shift de pior caso zera U, o observer sobe, e o erro se acumula em cadeias de convs.
- **Escalas calibradas:** F(4,3) −0.8 e F(6,3) −4.6 pp, sem colapso.
- **Posicionamento:** a quantidade e a posição das convs importam. Na resnet18, a segunda metade custa −13.7 pp a mais (3 seeds).
- **Braços `su`:** o `sucal` (calibrado por conv) e o `sushared` (aprendido, compartilhado) ficam a ±0.7 pp do f63c, então o
  custo restante não é a escala de U. O `sulearned` não saiu do su de pior caso com o lr do QAT (1e-4) e volta ao colapso.
- **Escolher as convs pelo erro próprio (`ranked`)** não ganha da primeira metade (−1.0 / −3.6 pp; com F(2,3) no resto, −1.3 /
  −0.4).

**Throughput:** a 64 px (simulado, desde 2026-12-02), o F(2,3) é o mais rápido em 11 de 16 redes, o F(4,3) em 5 e o F(6,3) em
nenhuma. A figura 05 junta as duas coisas: perda para o FP32 × tempo por imagem, por bloco.

**Conclusão de projeto, com números dos dois lados:** o F(2,3) não custa acurácia e é o mais rápido na maioria das redes. O F(6,3)
custa mais em acurácia e nunca é o mais rápido. É o artigo mais original dos três.

**Antes de começar:** o hardware é do repo irmão (Winograd-FPGA/WinoCNN). Combinar autoria e a descrição do circuito com quem fez o
acelerador. **Se houver prazo de evento de hardware antes de um de ML, inverter a ordem com o artigo 1.**

**Metodologia que entra aqui:** a latência em GPU não segue os MACs (ρ = 0 em 82 redes), e o INT8 em batch 1 é mais lento na CPU.
Junto com a fração da rede elegível para Winograd (figura 30), isso serve de motivação.

### 3. Como recuperar a perda com kernels pequenos (Fase 13 + famílias da Fase 11 + Fase 15)

**Mensagem central:** com o corpo empilhado, o 2×2 passa a ganhar do 3×3 (+1 a +2 pp). O all-2×2 com stride 1 chega a 60.5 %,
contra 59.3 % do VGG16, com 862 M MACs e 2.5 M params contra 1255 M e 14.8 M.

**Achados:**
- Ordem dos fatores: stride 1 vale +3.0 pp, duas convs por estágio +2.1, 3×3 → 2×2 +1.2, skip +0.4 e conv1 11×11 −0.1.
- Os ganhos somam só em parte: cada um mantém 37–82 % do ganho isolado.
- Unidades Fire, duas por estágio, mantêm a acurácia com 1/4 a 1/5 dos params.
- As famílias de compensação ficam a até 1.5 pp umas das outras na receita única. Com 3 seeds, o bypass no Fire ganha pouco, mas
  ganha: +0.74 pp FP32 / +0.80 INT8, positivo nas 3 (não os +6.6 dos protocolos antigos); a FinalBottleneckResidual (55.93 %, média
  de 3 seeds, 54 M MACs) segue à frente da FireBypass (55.39 %, 178 M MACs).
- A distilação (Fase 15) é a alternativa pelo treino: a KD soft de um professor 3×3 fecha 2.76 dos 5.03 pp do 2×2 com FC + BN
  (2.04 em INT8; o controle 3×3 também ganha +1.84), e a hard não faz nada (−0.15 pp).

**Por que é o último:** era o único com dados pendentes; desde 2026-12-06 não há mais nenhum. As seeds 43/44 de FireBypass, Fire e
FinalBottleneckResidual decidiram o bypass e a recomendação de acurácia por parâmetro (PHASE13_LOG "2026-12-06"); a KD decidiu que
o treino fecha parte da lacuna do 2×2 com FC (PHASE15_LOG "2026-12-06").

**Metodologia que entra aqui:** a MobileNetV2 pré-treinada sob o guard de INT8 (escalas esticadas por picos raros; o clipping por
percentil resolve) é um caso de quantização de rede compacta.

**Relação com o artigo 1:** cita o 1 e não repete a tabela fatorial.

## O que se aproveita do `ic_report` e do resto do projeto

O `report/ic_report/` é o relatório de IC (bolsa CNPq, 24 pp, Fases 1–10 em 7 eixos). Ele usa o protocolo antigo, com early
stopping, diz isso e cita o `artigo_kernel` como continuação na receita única. Continua valendo como o relatório da bolsa e como
base para um evento de IC, se houver; não vira um 4º artigo. A regra para reaproveitar: entra o que **não depende de treino**
(texto, diagramas, medidas por camada); **números de acurácia das Fases 1–9 não entram como evidência**, só citados como "o que se
viu no protocolo anterior".

**Nos três artigos:**
- A introdução do `ic_report` sobre Winograd (redução de multiplicações, mau condicionamento com bloco grande, a tensão com a
  AlexNet) e as referências, revisadas para o recorte de cada artigo.
- A descrição da receita única e do protocolo: `docs/plans/PROTOCOL.tex` e a metodologia do `artigo_kernel`.

**Artigo 1 (custo do kernel):**
- As seções do `artigo_kernel` sobre o estudo principal, os controles, o INT8, a latência das 82 redes e os testes de robustez (Fase 12).
- A figura `kernel_restriction_cost.png` do `ic_report` **não** entra (protocolo antigo); a Fase 11 a substitui.

**Artigo 2 (Winograd empacotado):**
- A seção `sec:numerica` e o parágrafo da vazão do `artigo_kernel`, com as figuras 01–06 da Fase 14.
- Da **Fase 6**, só o teste por camada, que não depende de treino: kernels 2×2 / 3×3 / 5×5 em 32 configurações de camada na RTX 4090
  (3×3 sistematicamente mais rápido que 5×5, Wilcoxon p = 4.7e-10, mas só em 31 % dos grupos com folga; o detector de kernels Winograd
  do cuDNN nunca disparou). Motivação: a GPU não dá uma resposta clara sobre o Winograd, daí medir num acelerador dedicado. Figura
  `report/ic_report/figures/phase6_latency_vs_kernel_size.png`, a refazer no estilo do artigo; dados em
  `outputs/*/phase_6_hardware_profiling/` e `results/phase_6_hardware_profiling/`, análise em
  `notebooks/phase_6_hardware_profiling/hardware_profiling_phase6.ipynb` (TF32 ligado de propósito nessa fase: anotar).
- A descrição do perfilamento de hardware do `ic_report` (Metodologia, "Perfilamento de hardware"), só para essa medida.
- Não entram: a fronteira acurácia × latência da Fase 6 (`phase6_accuracy_vs_latency_pareto.png`, acurácias antigas) e o
  `winograd_quant_error.py` (erro do F(2×2,3×3) em INT8), que a Fase 14 substitui com a aritmética completa.

**Artigo 3 (recuperar a perda):**
- Os 4 diagramas de arquitetura do `ic_report` (Bottleneck, Fire, FinalFireResidual, FireBypass;
  `generate_architecture_figures.py`), **depois de conferir** que batem com as redes registradas hoje (geometria de 64 px, GAP + BN
  das famílias da Fase 11 e das unidades da Fase 13).
- O bypass do Eixo 4 do `ic_report` e da Fase 9, citado como o ganho visto no protocolo anterior (+6.6 pp sobre o Fire, com a
  ressalva de 152 contra 71 épocas); as seeds 43 / 44 das famílias dizem se ele se mantém na receita única.
- O caso da MobileNetV2 com clipping por percentil (Fase 12), já listado acima.
- Os Eixos 6 (detecção e segmentação, Fase 7) e 7 (atenção, Fase 8) do `ic_report` só como estudo piloto que motiva o 5º artigo
  futuro, nunca como evidência.

**Não se aproveita:** os números de acurácia dos Eixos 1–5 (`accuracy_vs_size_all_models.png`, `macs_vs_accuracy_all_models.png`,
`extreme_compression_methods.png`) e os da Fase 10.

## O que não vira artigo

- **Um quarto artigo, curto, só sobre armadilhas de INT8:** os pontos dele já estão distribuídos acima. Separado, seria fraco.
- **Fases 1–4 e 9:** a Fase 11 substitui as duas primeiras, e `phase_11_families` mais a Fase 13 Stage B substituem o resto.
- **Fases 4.1 e 9 (INT4, binário, pruning):** a pergunta "abaixo de INT8" está fora da pergunta do kernel.
- **Fase 6 como artigo próprio:** a parte por rede usa os modelos do protocolo antigo, e a reavaliação de latência numa máquina só
  (82 redes, 2026-11-17) já cobre essa medida. Só o teste por camada vai para o artigo 2 (acima).
- **Fase 10 (`phase_10_final_summary`):** não tem runs próprias. São dois notebooks (`final_summary`, `training_dynamics`) que
  consolidavam as Fases 1–9; hoje `results_cross_phase`, `runs_index` e `BEST_MODELS.md` fazem esse papel. O "Phase 10" do TODO (busca
  de arquiteturas) é outra coisa, uma lista de ideias.
- **Fase 8 (ViT):** usou a receita do DeiT (AdamW). Não há comparação limpa com as CNNs da receita única, nem mantendo o AdamW nem
  trocando para SGD.
- **Fase 7 (detecção e segmentação):** 3 backbones, 1 seed e protocolo antigo. **Só como um 5º artigo futuro**, sobre
  transferência para predição densa. Seria um experimento novo, com os vencedores da Fase 13 (all-2×2 stacked e residual, stride 1)
  e os gêmeos 3×3 como backbones, com seeds. É a opção mais cara; fica para depois dos artigos 1–3.

## Próximo passo (aprovado, ainda não começado)

Montar o esqueleto do artigo 1: seções, figuras e tabelas, e o que sai do `artigo_kernel` atual e do `ic_report`. As seções de
Winograd, híbridos e unidades vão para os artigos 2 e 3.
