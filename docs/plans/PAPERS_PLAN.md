# Plano de artigos: como dividir o projeto (decidido em 2026-12-03)

Recomendação do Claude de 2026-12-02, **aprovada pelo usuário em 2026-12-03**: os três artigos abaixo, aproveitando o
`report/ic_report/` e o que o projeto tem como um todo (seção "O que se aproveita"). Revisão e plano de escrita de 2026-12-06 no fim. A pergunta de partida foi: desconsiderando os textos já escritos (`report/ic_report/`,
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
  (82 redes, 2026-11-17) já cobre essa medida. O teste por camada também fica fora (RTX 4060 Laptop com TF32; revisão de 2026-12-06).
- **Fase 10 (`phase_10_final_summary`):** não tem runs próprias. São dois notebooks (`final_summary`, `training_dynamics`) que
  consolidavam as Fases 1–9; hoje `results_cross_phase`, `runs_index` e `BEST_MODELS.md` fazem esse papel. O "Phase 10" do TODO (busca
  de arquiteturas) é outra coisa, uma lista de ideias.
- **Fase 8 (ViT):** usou a receita do DeiT (AdamW). Não há comparação limpa com as CNNs da receita única, nem mantendo o AdamW nem
  trocando para SGD.
- **Fase 7 (detecção e segmentação):** 3 backbones, 1 seed e protocolo antigo. **Só como um 5º artigo futuro**, sobre
  transferência para predição densa. Seria um experimento novo, com os vencedores da Fase 13 (all-2×2 stacked e residual, stride 1)
  e os gêmeos 3×3 como backbones, com seeds. É a opção mais cara; fica para depois dos artigos 1–3.

## Revisão e plano de escrita (2026-12-06, aprovado)

Decisões do usuário: escrita na ordem **1 → 3 → 2**; artigo 2 com os autores do acelerador como coautores; o `artigo_kernel` fica congelado como versão longa (português); os três artigos novos em **inglês, no padrão dos artigos do grupo** (`~/Documents/Winograd-FPGA`: ISCAS 2027, OJCAS, SIM); e-mail do Rafael `rassouza@inf.ufrgs.br`. Esta seção substitui o que conflitar acima (Fase 6 fora do artigo 2; ρ = +0,06 fora; MobileNetV2 no artigo 1; large stem no 3).

### O padrão do grupo (lido nos artigos ISCAS, OJCAS e SIM)

- **Classe e pacotes:** `\documentclass[conference]{IEEEtran}`, com `cite`, `amsmath`, `graphicx`, `xcolor`, `array`, `stfloats`,
  `hyperref[hidelinks]` e `url`, e `\raggedbottom`. O preâmbulo base é o do ISCAS (`main.tex`, linhas 1–15).
- **Autores:** um `\IEEEauthorblockN` com todos os nomes e um `\IEEEauthorblockA` com a afiliação em inglês, assim:
  `\textit{Institute of Informatics (INF)}, \textit{Federal University of Rio Grande do Sul}, Porto Alegre, Brazil` e
  `\{rassouza, mateus.grellert, ...\}@inf.ufrgs.br`. O nome é "Mateus Grellert", como nos artigos do grupo.
- **Resumo e palavras-chave:** o resumo é um parágrafo denso com os números principais; depois vem `IEEEkeywords`.
- **Introdução:** segue o roteiro comentado no SIM: contexto, problema, o que a literatura deixa aberto, "This paper ...", e
  as contribuições "(i)…(iv)" na linha (ISCAS) ou numa lista curta (OJCAS).
- **Background and Related Work:** em subseções, termina numa frase que diz a lacuna ("...what the tile itself is worth
  remains open. We hold those fixed...").
- **Experimental Results:** abre com "Setup and verification". As subseções têm título declarativo, e cada número vem com o
  mecanismo que o explica.
- **Conclusion:** de um a três parágrafos, sem seção de trabalhos futuros nem de limitações. O alcance da evidência entra num
  parágrafo curto no fim dos resultados.
- **Prosa:** densa e técnica, em inglês, com ponto e vírgula e travessão; `\emph` para termos. Não há negrito no corpo, e
  nenhum parágrafo abre com rótulo; isso vale também pela memória `feedback_article_prose_style`.
- **Números nunca transcritos à mão:** vêm de um bloco de `\newcommand` gerado por script, com a fonte e o commit num
  comentário (`macros_iscas.py --build`, "nada aqui é transcrito à mão"; um auto-teste roda por padrão). As diferenças são
  calculadas pelo script ou com `\fpeval` (OJCAS). Pendências usam `\TODO{}`, com `\ifdraftnums`.
- **Referências:** BibTeX com `refs.bib` por artigo e `\bibliographystyle{IEEEtran}`; as chaves seguem `autor_tema_ano`
  (`lavin_gray_2016`, `schmitz_sbcci_2026`).
- **Figuras:** legendas com frases completas que dizem como ler a figura; `figure*` quando a figura é larga.

### Correções ao PAPERS_PLAN (o que a revisão encontrou)

Conferi os números contra `results/*.csv`. Batem:
- Fase 11 (`factorial_pair_summary.csv`): 3×3→2×2 −2,51 p.p. e −54 % de MACs; stride +9,72; BN +5,19; Dropout +4,90;
  pré-treino +4,10.
- Medianas da Fase 14 (`medians.csv`): F23 −0,16 / F43 −6,30 / F43c −0,83 / F63 −40,09 / F63c −4,58.
- Vazão (`throughput_64px.csv`): F23 é o mais rápido em 11 de 16 redes, F43 em 5, F63 em 0.
- Posição (`placement.csv`): na ResNet-18, a 2ª metade fica 13,7 p.p. abaixo (3 seeds).
- Fase 13: +3,03 / +2,12 / +1,23 / +0,41 / −0,12; soma parcial de 37–82 %; τ = +1.

O que muda:

1. **O ρ = +0,06 está fora de contexto.** Ele mede a relação entre a razão de outliers de ativação e a variação do INT8, e não
   o efeito do kernel; o log tem ainda as versões −0,05 e +0,01. O artigo 1 usa a mediana de +0,04 p.p. em 140 treinos sem
   anel; se precisar de um ρ por kernel, ele sai do script de macros.
2. **A Fase 6 sai do artigo 2.** A medida por camada foi feita na RTX 4060 Laptop, e não na 4090, com TF32 ligado, e o
   detector do cuDNN nunca disparou. A motivação vem da latência das 82 redes numa máquina só (4090 + i9-14900KF, Spearman 0,0
   com os MACs), em uma frase.
3. **A mensagem do artigo 3 ganha uma ressalva.** O 2×2 vence o 3×3 com dois por estágio em 3 de 3 seeds sem atalho, mas em
   só 2 de 3 com atalho. A frase firme é outra: a rede só com 2×2 supera a VGG16 (60,47 contra 59,27 %, 3 seeds) com 1/6 dos
   parâmetros.
4. **A MobileNetV2 com clipping vai para o artigo 1**, e não para o 3.
5. **A conv1 grande com corpo pequeno vai para o artigo 3** (fig. 27). O campo receptivo efetivo (fig. 22) vira uma frase.
6. **A Fase 15 fica no artigo 3.** O achado "com FC, o 2×2 perde por generalização" é evidência do 1 e aparece no 3 só como
   motivação. Cada resultado é evidência em um artigo só.
7. **A figura 10 da Fase 11 não é a das famílias** (ela mostra pares de compensação). O artigo 3 ganha uma tabela das
   famílias.
8. **Faltavam referências.** As redes usadas sem citação são GoogLeNet, RepVGG, WRN e MobileNetV2. O artigo 2 não tinha
   trabalhos relacionados de Winograd quantizado; o `.bib` do OJCAS já traz `fernandez_winoaware_2020`, `andri_tapwise_2022`,
   `lu_2017_eval`, `li_winogen_2024` e `jacob_quant_2018`.
9. **O artigo 2 se sobrepõe ao ISCAS 2027 e ao OJCAS** (os mesmos autores; o ISCAS já diz que F(4,3) e F(6,3) colapsam com
   empacotamento, sem retreino). O recorte do 2 é **a acurácia**:
   - o que o datapath empacotado custa em 16 redes depois do QAT;
   - por que o F(6,3) colapsa;
   - as escalas calibradas;
   - a posição das convs;
   - acurácia × vazão.

   A arquitetura e o empacotamento são citados (`schmitz_iscas_2027`, sob revisão, e o OJCAS) e descritos só no necessário. A
   vazão a 64 px usa os netlists e o fmax do `throughput_64px.csv` (o F43 a 170,9 MHz no netlist calibrado), que diferem do
   ponto de projeto do ISCAS (223,9 MHz). 2026-12-14: o texto dá as duas convenções (1000/P fechado contra
   1000/(P−WNS) do ISCAS) e o clock de empate, 193 MHz (PHASE14_LOG "2026-12-14"); o grupo confirma se o F(4,3) fecha acima disso.

### Infraestrutura comum (feita uma vez, antes do artigo 1)

**A. Figuras em inglês sem tocar nas atuais.**
- O ponto único é o `savefig` em `scripts/analysis/style.py`, usado pelas Fases 11–17. Com `FIG_LANG=en` no
  ambiente, ele:
  - grava em `results/figures_generated_en/<fase>/` no lugar de `figures_generated`;
  - não chama `comma_decimals`, então os decimais saem com ponto;
  - traduz cada `Text` por um dicionário de frases (e regras para padrões como "p.p." → "pp");
  - tira o suptitle, porque nos artigos novos a legenda carrega a informação e nenhum `trim` é necessário;
  - **falha listando** qualquer texto que ainda tenha marca de português (letras acentuadas ou palavras de uma lista curta).
- Sem `FIG_LANG`, nada muda: os PNGs atuais saem byte-idênticos.
- As figuras dos três artigos (a lista abaixo) são regeradas rodando os scripts das fases com `FIG_LANG=en`.
- Teste novo: uma figura falsa sai traduzida, e uma com texto sem tradução faz o `savefig` falhar.

**B. Números.** O `scripts/papers/macros.py` segue o `macros_iscas.py`: um auto-teste roda por padrão, e
`--build --paper {kernel,recovery,winograd}` grava `report/<pasta>/numbers.tex`, com a fonte e o commit num comentário. Ele lê
os CSVs de `results/` e o `load()` de `scripts/analysis/runs.py`. O `.tex` faz `\input{numbers}`.

**C. Pastas.** `report/paper_kernel_cost/`, `report/paper_recovery/` e `report/paper_winograd_fpga/`, cada uma com `main.tex`,
`refs.bib`, `numbers.tex` e o PDF:
- `\graphicspath{{../../results/figures_generated_en/}}`;
- compilação com `latexmk -pdf -outdir=<fora do repo>` e cópia do PDF para a pasta;
- o `refs.bib` parte das entradas já usadas pelo grupo (OJCAS/ISCAS) e das 45 do `artigo_kernel` convertidas para BibTeX;
- cada referência nova é conferida na fonte (DOI ou editora) antes de entrar.

**D. Fomento.** O agradecimento ao CNPq segue a RN-017/2006 item 5.3 no idioma do trabalho. A redação em inglês é conferida
na norma antes de fechar.

### Artigo 1: o custo de restringir o kernel (Fases 11 + 12)

**Autores e tamanho:** Rafael Silva de Souza e Mateus Grellert; ~8–9 pp. Título de trabalho: *How Much Does Restricting
Convolution Kernels Cost? A Single-Recipe Study for Winograd-Friendly CNNs*.

**Seções:**

| Seção | Conteúdo |
|---|---|
| I. Introduction | — |
| II. Background and Related Work | A. Winograd and small kernels; B. Kernel size in CNN design (VGG, kernels grandes, kernels pares); C. Fair architecture comparisons. Fecha com a lacuna: o custo do kernel medido um fator por vez, com uma receita, em FP32 e INT8 |
| III. Experimental Setup | Data and recipe; networks and one-factor pairs; width controls and per-block VGG; robustness; INT8 and the agreement guard; seed band and rules fixed before the numbers |
| IV. Results | A. Geometry outweighs the kernel; B. The cost of 3×3→2×2 (AlexNet, VGG16, ResNet-18); C. Kernel or capacity; D. INT8 (os falsos ganhos por melhor época cedo; MobileNetV2 com clipping); E. Robustness; F. What the kernel buys on a Winograd engine; G. Scope of the evidence |
| V. Conclusion | — |

**Floats** ("núcleo" fica em uma versão de 5 pp; "extra" sai primeiro, se o evento tiver limite curto):
- Núcleo:
  - `phase_11_kernel_size_comparison/11_factorial_matched_pairs.png`;
  - tabela do grid (AlexNet GAP/FC × kernel, 3 seeds, MACs);
  - `26_kernel_controls.png`;
  - `30_winograd_eligible.png`.
- Extra: tabela da receita; `03_kernel_vgg16.png`; `16_quantization_robustness.png`;
  `phase_12_robustness/04_kernel_effect_everywhere.png`.
- Ficam fora, na versão longa: 13, 14, 05, 20, 24 e 18/19.

**Referências:**
- As da receita e da estatística do `artigo_kernel`, mais: lavin, barabasz, krizhevsky, simonyan, liu2022convnext,
  ding2022scaling, wu2019convolution, bello, wightman, radosavovic, le2015tiny, chrabaszcz, li2020rethinking, hooker,
  jacob/nagel/wu2020, efron, bouthillier, kendall.
- Nova: Sandler 2018 (MobileNetV2).

### Artigo 3: recuperar a acurácia com kernels pequenos (large stem e famílias da Fase 11, Fase 13, Fase 15)

**Autores e tamanho:** Souza e Grellert; ~8–9 pp. Título de trabalho: *Recovering the Accuracy of Small-Kernel CNNs: Depth,
Stride, Cheap Units and Distillation*.

**Seções:**

| Seção | Conteúdo |
|---|---|
| I. Introduction | — |
| II. Background and Related Work | A. Stacking small kernels and stems; B. Cheap units and the bypass (Bottleneck, Fire, MobileNetV2); C. Knowledge distillation. Fecha com a lacuna: ganhos medidos em protocolos diferentes, refeitos numa receita |
| III. Experimental Setup | Receita curta; a base AlexNet de 64 px com GAP+BN; a grade de 24; as unidades; as seeds das famílias; o desenho da KD; as regras fixadas antes |
| IV. Results | A. A large first conv; B. Which gains add up; C. The path to the best net; D. Bottleneck and Fire units; E. Compensation families under one recipe (bypass +0,74 p.p., FBR); F. Distillation; G. Scope |
| V. Conclusion | — |

**Floats:**
- Núcleo:
  - `phase_13_hybrids/02_caminho.png`;
  - `phase_13_hybrids/01_hybrids.png`;
  - **tabela nova das famílias**: FP32, INT8, parâmetros, MACs e % Winograd; médias de 3 seeds para Fire, FireBypass e FBR,
    seed 42 para o resto; números do script de macros;
  - `phase_15_distillation/01_distillation.png`.
- Extra: `phase_11_kernel_size_comparison/27_large_stem.png`; a tabela dos fatores (as medianas da grade);
  `phase_13_bottleneck_fire/01_bottleneck_fire.png`.
- Opcional, se couber: o diagrama das unidades, regerado por `report/ic_report/generate_architecture_figures.py` com a
  geometria atual.

**Referências:**
- he2016, iandola, simonyan, he2019bag, hinton, touvron, furlanello, muller e souza2026relatorio (o bypass de +6,6 no protocolo
  antigo).
- Novas: Sandler 2018; Tian et al. 2020 (o a = 0,9 da KD).

### Artigo 2: o custo da aritmética Winograd empacotada (Fase 14), escrito por último

**Autores e tamanho:** Rafael Silva de Souza, Thomas Henrique Schmitz, Pedro T. L. Pereira e Mateus Grellert (o conjunto do
ISCAS); nomes e ordem confirmados com o grupo. ~8–9 pp. Título de trabalho: *What Packed Winograd Arithmetic Costs in
Accuracy: F(2,3), F(4,3) and F(6,3) Across 16 CNNs*.

**Seções:**

| Seção | Conteúdo |
|---|---|
| I. Introduction | — |
| II. Background and Related Work | A. Winograd F(m,3), com a equação do ISCAS; B. Quantized Winograd (Fernandez-Marques, Andri, Chikin, LANCE, Barabasz); C. The packed datapath: requantização de U/V para 9/8 bits, dois produtos por DSP48E2, escalas de pior caso × calibradas; cita ISCAS/OJCAS e leva `\TODO{revisão do grupo}` |
| III. Method | As 16 redes; FP32 na receita; braços de QAT com 50 épocas; sondas na época 0; braços de posição, `su` e `ranked`; modelo de vazão |
| IV. Results | A. Cost per tile; B. Why F(6,3) collapses (o erro se acumula); C. Scales; D. Where to place F(6,3); E. Accuracy versus time per image; F. Scope |
| V. Conclusion | — |

**Floats:**
- Núcleo:
  - `phase_14_winograd_numerics/01_winograd_numerics.png`;
  - **tabela nova**: as medianas com mínimo e máximo, e qual bloco é o mais rápido em cada rede (`medians.csv`,
    `throughput_64px.csv`);
  - `04_f63_conv_error.png`;
  - `05_accuracy_vs_time.png`.
- Extra: `03_f63_scales.png`; `02_f63_placement.png`; um diagrama da aritmética em TikZ (transformação → escala e
  empacotamento → ⊙ → transformação inversa → requantização), a menos que o grupo prefira adaptar a figura do OJCAS (`fig_arq_pack4`).
- Fica fora: a 06 (curvas de QAT).

**Referências:**
- schmitz_sbcci_2026, schmitz_iscas_2027, OJCAS, lavin, winograd_1980, barabasz, fernandez_winoaware_2020,
  andri_tapwise_2022, jacob, nagel, li_winogen_2024, lu_2017_eval.
- Novas: Chikin 2022, LANCE (Li 2020), GoogLeNet, WRN, RepVGG, ResNet, VGG.

### Sequência de trabalho

0. Depois de aprovado:
   - gravar este plano no `PAPERS_PLAN.md`;
   - memórias: o padrão do grupo para os artigos novos (inglês, IEEEtran, `refs.bib`, macros, sem negrito) e o e-mail
     `rassouza@`.
1. Infraestrutura A–C:
   - figuras em inglês;
   - script de macros;
   - pastas e `refs.bib`.

   Gerar as figuras dos três artigos com `FIG_LANG=en`; os PNGs atuais devem continuar iguais.
2. Para cada artigo (1, depois 3, depois 2):
   1. esqueleto com seções, floats e legendas;
   2. Results;
   3. Setup;
   4. Introduction e Related Work;
   5. Abstract e Conclusion, por último.

   Cada número entra por macro.
3. Verificação por artigo, depois revisão do PDF pelo usuário. Commit e push quando ele pedir, um artigo por commit.
   `CLAUDE.md` (Layout: `report/paper_*`) no primeiro commit.

### Arquivos críticos

- Padrão: `~/Documents/Winograd-FPGA/docs/ISCAS_2026___Thomas___Multifilter_Winograd/{main.tex,refs.bib}`,
  `~/Documents/Winograd-FPGA/artigos/OJCAS/main.tex`, `~/Documents/Winograd-FPGA/scripts/avaliacao_redes/macros_iscas.py`.
- Conteúdo: `report/artigo_kernel/artigo_kernel.tex`; `docs/logs/PHASE{11..15}_LOG.md`.
- Figuras: `scripts/analysis/style.py` (`savefig`), `scripts/analysis/language.py` (`comma_decimals`, `pt_br`, `english`) e os scripts que o chamam:
  `scripts/phase11/design_figures.py`, `scripts/phase12/robustness.py`, `scripts/phase13/{hybrids,bottleneck_fire}.py`,
  `scripts/phase14/winograd_numerics.py`, `scripts/phase15/distillation.py`.
- Números: `results/phase_11_kernel_size_comparison/*.csv`, `results/phase_12_robustness/all_runs.csv`, `results/phase_13_*/`,
  `results/phase_14_winograd_numerics/{medians,placement,su_arms,throughput_64px}.csv`, `results/phase_15_distillation/`.

### Verificação

- `FIG_LANG` ausente: `git status` sem nenhum PNG alterado. Com `FIG_LANG=en`: o `savefig` passa sem texto em português.
- `python -m scripts.papers.macros` (o auto-teste) e `--build` sem diferença do `numbers.tex` commitado.
- Cada `main.tex` compila (latexmk + bibtex) sem referência ou citação indefinida e sem overfull; nenhuma letra acentuada ou
  palavra em português no `.tex`; nenhum número de resultado digitado à mão nas seções IV (grep por decimais fora de macros).
- Nenhum resultado é evidência em dois artigos (grep das macros-chave nos três).
- `pytest tests/test_artigo_trim.py` (o `artigo_kernel` intacto) e o teste novo das figuras em inglês, cada arquivo
  separadamente.

### Estado (2026-12-13): os três rascunhos no GitHub e conferidos

| Artigo | Pasta | Páginas | Macros | Pendências |
|---|---|---|---|---|
| 1. custo do kernel | `report/paper_kernel_cost/` | 10 | 155 | nenhuma |
| 3. recuperar a perda | `report/paper_recovery/` | 9 | 164 | nenhuma |
| 2. Winograd empacotado | `report/paper_winograd_fpga/` | 8 | 169 | 4 `\TODO` para o grupo: ordem dos autores; o aval da descrição do datapath (II-C, já conferida contra o código em 2026-12-07); o fmax (2026-12-14: as duas convenções no texto; falta o grupo dizer se o F(4,3) fecha acima de 193 MHz e que builds o ISCAS final reporta); o fomento dos outros autores. Confirmar também o título e o estado do OJCAS no `refs.bib` |

- Revisão de conteúdo de 2026-12-13 (45186c9 e a seguinte), sem treino novo. Artigo 3: as multiplicações num motor Winograd
  (`macros._engine`, só a aritmética dos tiles: a melhor rede 2×2 tem 64 % dos MACs da VGG16, mas 81 / 100 / 110 % das
  multiplicações com tiles m = 2 / 4 / 6), a definição de cada família, a geometria própria da VGG16 e a primeira camada 11×11 lida
  como patchify. Artigo 1: a Fig. 6 ganhou os controles de largura com FC (com FC, o 2×2 perde mesmo com os MACs de convolução
  iguais), a figura da parcela Winograd virou a Tabela III (a vantagem do 2×2 cai de 2,2× em MACs para 1,8× / 1,5× em
  multiplicações com tiles 2×2 / 4×4; escolha do usuário) e VGG16 / ResNet-18 aparecem na geometria de ImageNet (mapa final 2×2).
  Artigo 2: as melhores redes do artigo 3 são 2×2 (a gêmea 3×3 as representa), o efeito da posição vale com shifts de pior caso
  (com os calibrados, F(6,3) em todas as convs passa qualquer metade; `assert` no `macros.py`), o F(2,3) fecha o clock mais alto,
  coluna de multiplicações por saída. Nas Figs. 3 e 5 do artigo 3, cada fileira de MACs tem o seu rótulo ("MACs 3×3" /
  "MACs 2×2"): o rótulo de duas linhas era lido como duas grandezas. Os slides ganharam as mesmas ressalvas. Corte de páginas:
  só com o venue (usuário).
- Em aberto para o usuário: o e-mail dos autores (os artigos e o ISCAS do grupo usam `rassouza@`, o artigo longo usa
  `rafael.souza@inf.ufrgs.br`).
- Conferência de 2026-12-07: as macros dos três, refeitas a partir dos dados, saíram iguais às do repositório; os três
  compilam sem aviso; as afirmações escritas à mão foram conferidas contra as configs, o código e os logs. Corrigido (25c8acb,
  d0fb95d): no artigo 2, a subseção do datapath (as escalas de pior caso só valem para `s_u`, `s_v` segue o V de cada camada;
  o realinhamento vem antes da transformada inversa; o DSP faz `A·B`, sem pré-somador; as escalas calibradas vêm de uma VGG16
  do ImageNet), as camadas fora do Winograd (e o BN) em FP32, e não em INT8, e os sorteios das sondas, que mudam valores mas
  nenhuma conclusão; no artigo 3, a TinyHybridNet entra no grupo das redes depthwise (45,76 a 48,36 %), que fica no fim da
  tabela junto com as redes agrupada e dilatada com FC (`assert` no `macros.py`); no artigo 1, os canais fixos exceto nos
  controles de largura. Detalhes do datapath: PHASE14_LOG "2026-12-07".
- 2026-12-08: os logs de treino da Fase 11 da Hestia passaram para a estrutura nova (`outputs/pcad/phase_11/phase_11_*/`, como no
  laptop e no PCAD), e `--build` roda nas três máquinas.

- Cada PDF está na pasta do artigo (`paper_*.pdf`); compilar com `latexmk -pdf -outdir=<fora do repo> main.tex`.
- `python -m scripts.papers.macros` roda o auto-teste; `--check` refaz tudo e falha se algum `numbers.tex` difere do que os
  dados dão agora (rodar antes de cada commit); os `assert` do script guardam cada afirmação do texto que depende de um número
  (sinais, "em todas as seeds", "empatam", "dentro da faixa", "nenhuma rede colapsa"; os que faltavam entraram em 2026-12-08).
- Os slides de 15/12 (`presentation/2026-12_fases_11-14/`) leem as macros dos artigos, com vírgula (`--paper slides`; o total
  de 404 treinos é contado em `results/runs_index.csv`); só as definições ficam digitadas.
- Revisão de 2026-12-08: as diferenças e razões saem das médias de acurácia arredondadas às 2 casas impressas
  (`macros.acc`), para que toda conta feita com os números da página feche: 5,04 → 5,03 (FC 2×2 / 3×3, artigos 1 e 3, igual
  ao artigo longo), 6,57 → 6,56, 1,91 → 1,90, 0,44 → 0,43, INT8 depois do KD 2,75 → 2,76, bypass +0,74 → +0,73, 6,3× → 6,4×
  menos parâmetros; o ganho máximo do ajuste fino (14,85, empate decidido por ruído de float) ficou 14,9. Texto: artigo 1, a
  MobileNetV2 com corte no percentil 99,99 não é mais dita "dentro do ruído" (+1,1 p.p. passa da faixa INT8 de ±0,85, e ela
  não tem seeds) e Wu et al. passa a ser "2,5 p.p. numa ResNet-50 de meia largura"; artigo 2, os números depois do QAT da
  seção do erro próprio são das 1000 primeiras imagens de teste, e a conclusão sobre a posição vale para a ResNet-18 (a
  VGG-13 fica abaixo dos 2 p.p.); artigo 3, as quatro células com 3 seeds são as de conv1 11×11. Slides: o anel do INT8 (a
  melhor época veio cedo, não "ainda melhorava"), o 2×2 com FC 45,6 % (não 45,7), e o ruído (0,8 p.p. é o limite de uma
  diferença entre dois treinos).
- Mudanças de valor em relação ao `artigo_kernel` (valores mais precisos, não erros): a redução do erro próprio pelo QAT sai como mediana por convolução (38 / 54 %
  no início, 26 / 41 % no fim), no lugar de "metade" e "um quarto"; o observador da ResNet-18 em F(6,3) chega a 61× (sorteio
  s0; 51× na medida sem seed do artigo longo).
- Ficou de fora do artigo 2: a regra "duas vezes ou mais" entre as metades depois do QAT (o artigo longo dá 2,6× / 1,8×,
  sem dizer como foi calculado); e o estudo antigo (AdamW) com +0,05 / −5,1 / −18,9 p.p.
