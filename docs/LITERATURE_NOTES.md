# Notas de literatura

Bloco de notas: o que a literatura diz sobre as perguntas em aberto do projeto. Buscas feitas em 2026-12-24. Não repete o que já está nos `refs.bib` dos artigos.

**Marca de leitura.** `[PDF]`: abri o PDF e li os trechos que sustentam a frase (não o artigo inteiro). `[resumo]`: só o resumo. `[metadados]`: só título, autores e
venue, conferidos no Crossref ou no arXiv. Antes de citar num artigo uma entrada que não seja `[PDF]`, leia o texto. "Não encontrei" quer dizer que as buscas listadas não acharam,
não que não exista.

## Respostas curtas

1. **Vale trabalhar com as redes que alternam 2×2 e 3×3? Sim, como parte de um artigo; não como tese única.** A 3-2 é a melhor das quatro no AlexNet GAP e empata com
   o 3×3 na VGG16 com 32 % menos MACs. Mas, com duas convs por estágio, a rede toda 2×2 ganha dela em acurácia e em MACs. Misturar 2×2 e 3×3 na mesma rede já foi feito (He e Sun
   2015; SESR). O que não encontrei: a alternância conv a conv estudada com seeds, com a ordem controlada e numa conta de Winograd. Falta separar três causas (bloco 1).
2. **Alguém já fez algo parecido?** Partes, sim. O mais próximo em kernel par é Wu et al. (2019); em escolha por camada com Winograd, wiNAS (2020), que escolhe o algoritmo e
   mantém o kernel. Não encontrei o conjunto: um kernel só na rede inteira, uma receita só, FP32 → INT8 → numérica do acelerador (bloco 3).
3. **O que já existe de hardware em volta do Winograd?** Depthwise e 1×1 no mesmo motor já foram feitos (WinoMobi, 2026), e uma unidade de ativação para SiLU em poucos bits também
   (GRAU, 2026). Não encontrei depthwise em 4 bits com packing (bloco 2).
4. **Compressão de imagem e vídeo é ponte boa, com ressalva.** cheng2020 tem 96–98 % dos MACs em 3×3, e a EDSR, 100 %. O bmshj2018 usa 5×5 com stride 2 (0–2 % em 3×3), e os
   filtros neurais leves de VVC trocam o 3×3 por 1×1 + 3×1 + 1×3 (bloco 6).
5. **Onde publicar em 2027:** prazos oficiais no bloco 8. Pelo acordo CAPES–IEEE, periódico IEEE sai sem taxa de publicação para artigo aceito até 30/10/2027.

---

## 1. Redes que alternam 2×2 e 3×3

### O que já medimos

Top-1 de teste, FP32 / INT8, médias de 3 seeds, banda de 0,46 pp (`results/phase_13_mixed_kernels/{cells,contrasts}.csv`, `docs/logs/PHASE13_LOG.md` "2026-12-23"):

| corpo | 3×3 | 2×2 | alternada 3-2 | alternada 2-3 |
|---|---|---|---|---|
| AlexNet GAP | 53,81 / 53,89 (167M) | 52,58 / 52,36 (75M) | **54,58 / 54,52** (120M) | 52,57 / 52,61 (122M) |
| AlexNet FC | **50,68 / 50,62** (223M) | 45,65 / 45,82 (130M) | 49,78 / 49,75 (175M) | 46,40 / 46,45 (177M) |
| duas convs por estágio, stride 1 | 58,70 / 58,61 (1803M) | **60,47 / 60,63** (803M) | 58,82 / 58,83 (1174M) | 59,08 / 59,24 (1432M) |
| VGG16 GAP | **59,27 / 59,45** (1255M) | 56,84 / 57,01 (559M) | 58,96 / 59,04 (857M) | 58,24 / 58,15 (958M) |

No AlexNet GAP a 3-2 também fica acima da curva acurácia × MACs das redes alargadas: +1,03, +1,27 e +1,14 pp nas larguras 0,67, 1 e 1,5; só a do meio tem 3 seeds
(`results/phase_17_width_scaling/designs.csv`). A 2-3 fica 0,76 pp abaixo dela.

### Veredito

- **Novidade: média.** Misturar os dois tamanhos não é novo. Não encontrei a alternância conv a conv com a ordem controlada.
- **Evidência: boa no GAP, dividida no resto.** Ganha num corpo, empata em dois, perde 0,90 pp com FC. Contra o todo 2×2, ganha em três e perde 1,65 pp no de duas convs por estágio.
- **Hardware: só interessa se o motor rodar os dois tamanhos.** Num motor só de 3×3 a camada 2×2 não economiza nada. F(2,3) e F(3,2) poupam o mesmo fator (2,25×), então a redução de
  MACs é o teto do ganho; custo fixo por camada e memória ficam com uma parte.
- **O que falta:** na 3-2 e na 2-3 mudam juntos a ordem, o número de convs 3×3 (3 contra 2 de 5) e o kernel da primeira conv.

### Experimento que separa as causas (Fase 18, `docs/logs/PHASE18_LOG.md`)

Corpo AlexNet GAP, sempre três convs 3×3 e duas 2×2, 3 seeds, receita da Fase 11, slug próprio. São 9 runs novos; a 3-2-3-2-3 já existe.

| rede | MACs das convs | o que testa |
|---|---|---|
| 3-2-3-2-3 (existe) | 120M | referência |
| 3-3-3-2-2 | 115M | 3×3 juntas no começo |
| 2-2-3-3-3 | 150M | 3×3 juntas no fim |
| 2-3-2-3-3 | 142M | mesma contagem, primeira conv 2×2 |

**Regra, fixada antes dos números.** Compara-se o resíduo de cada rede contra a curva de largura da Fase 17, porque os MACs diferem; banda de 0,46 pp entre médias de 3 seeds.
1. A referência passa as duas agrupadas por mais de 0,46 pp: alternar ajuda, e o assunto sustenta uma seção própria.
2. A 3-3-3-2-2 empata ou ganha: o que vale é ter 3×3 no começo, e "alternar" sai do texto.
3. A 2-3-2-3-3 perde da referência por mais de 0,46 pp, e a 3-3-3-2-2 não: a causa provável é a primeira conv.
4. Tudo dentro da banda: o que importa é quantas convs são 3×3.

### Referências

> **He, Sun, "Convolutional Neural Networks at Constrained Time Cost", CVPR 2015.** [arXiv 1412.1710](https://arxiv.org/abs/1412.1710) · `[PDF]`
> *O que faz.* Troca kernels mantendo o custo. Três 3×3 viram seis 2×2 e o erro top-5 cai de 15,9 para 14,9 % na ImageNet; com a profundidade fixa, largura e tamanho do
> filtro (3×3 ou 2×2) "não mostram prioridade" um sobre o outro. *Por que importa.* É o precedente direto do nosso resultado com duas 2×2 por estágio, e mistura tamanhos por
> estágio. Usa pad 0 e pad 1 em pares de 2×2. *Ação:* citar nos artigos 1 e 3 (não está em nenhum `refs.bib`).

> **Bhardwaj et al., "Collapsible Linear Blocks for Super-Efficient Super Resolution" (SESR), MLSys 2022.** [arXiv 2103.09404](https://arxiv.org/abs/2103.09404) · `[PDF]`
> *O que faz.* Uma busca guiada pela latência de uma NPU monta uma rede com 3×3 nas pontas e 2×2, 2×1, 3×2 e 2×3 no meio: 15 % menos latência que a SESR-M5 com a mesma
> qualidade. *Por que importa.* É o trabalho mais próximo de misturar 2×2 e 3×3 por causa do hardware, e a busca também pôs 3×3 no começo. *Ação:* citar; é a comparação que
> um revisor vai pedir.

> **Wu et al., "Convolution with even-sized kernels and symmetric padding", NeurIPS 2019.** [arXiv 1903.08385](https://arxiv.org/abs/1903.08385) · `[PDF]`
> *O que faz.* Explica a perda do 2×2 pelo deslocamento de meio pixel, que se acumula com a profundidade, e corrige com padding simétrico por grupos de canais (C2sp). *Por que
> importa.* Nossas 2×2 já usam C2sp, então a perda que resta não vem do deslocamento de um lado só. O texto não fala de Winograd. *Ação:* já citado.

> **Szegedy et al., "Rethinking the Inception Architecture", CVPR 2016.** [arXiv 1512.00567](https://arxiv.org/abs/1512.00567) · `[PDF]`
> *O que faz.* Descarta trocar um 3×3 por dois 2×2 (economia de só 11 %) e prefere 3×1 + 1×3. *Por que importa.* A conta deles é em MACs. *Ação:* já citado.

> **Chen et al., "XSepConv: Extremely Separated Convolution", 2020.** [arXiv 2002.12046](https://arxiv.org/abs/2002.12046) · `[PDF]`
> *O que faz.* Põe uma depthwise 2×2 com padding simétrico alternado em quatro camadas junto de k×1 e 1×k; a ablação é na Tiny ImageNet. *Por que importa.* Mesma base de dados e outra
> forma de padding simétrico. *Ação:* testar só se o 2×2 depthwise voltar à pauta.

> **Tan, Le, "MixConv: Mixed Depthwise Convolutional Kernels", BMVC 2019.** [arXiv 1907.09595](https://arxiv.org/abs/1907.09595) · `[PDF]`
> *O que faz.* Mistura tamanhos dentro da camada; a busca usa kernels pequenos no começo e grandes no fim. *Por que importa.* É a ordem oposta à nossa 3-2, mas em depthwise de 3×3
> para cima. *Ação:* citar ao discutir a ordem.

> **Rajeev, Babu, "Finding Optimal Kernel Size and Dimension in CNNs", 2025.** [arXiv 2506.14846](https://arxiv.org/abs/2506.14846) · `[PDF]`
> *O que faz.* Preprint que escolhe o kernel por camada e relata até +3,1 pp e −42,8 % de FLOPs contra 3×3 uniforme. *Por que importa.* Mesma tese em termos gerais; não vi 2×2
> nos trechos lidos. *Ação:* só saber.

> **Chen et al., "A Dislocated 2*2 Convolution…", MCTE 2024.** [10.1109/MCTE62870.2024.11117828](https://doi.org/10.1109/MCTE62870.2024.11117828) · `[resumo]`
> *O que faz.* Outra solução para o padding do 2×2. *Ação:* só saber.

**Não encontrei** um estudo que alterne 2×2 e 3×3 conv a conv, nem um que ligue essa alternância ao Winograd. Buscas: "2x2 convolution kernels alternating with 3x3…", "per-layer kernel
size selection Winograd-aware NAS 2x2 3x3", "even-sized kernels CNN 2x2 Winograd F(3x3,2x2)", "heterogeneous kernel sizes per layer CNN hardware co-design", "first layer 3x3 then smaller
kernels", e as citações de Wu 2019, He e Sun 2015 e MixConv.

---

## 2. Hardware que serve de base para um bloco novo

O que já existe em volta de um motor Winograd: outros tipos de conv no mesmo circuito, banda de pesos, ativação em poucos bits, stride e packing.

> **Zhang et al., "WinoMobi: A General-Purpose Winograd IP for Efficient MobileNet Acceleration…", ISCAS 2026.** [10.1109/ISCAS66217.2026.11562550](https://doi.org/10.1109/ISCAS66217.2026.11562550) · `[resumo]`
> *O que faz.* Conv comum, depthwise, pointwise e FC num motor GEMM só, no Zynq-7020. *Por que importa.* Tira a novidade de "depthwise em Winograd" por si só. *Ação:* ler
> inteiro.

> **Liu et al., "GRAU: A Generic Runtime-Reconfigurable Activation-Requantization Unit…", FPT 2026.** [arXiv 2602.22352](https://arxiv.org/abs/2602.22352) · `[PDF]`
> *O que faz.* Junta BN, ativação e requantização em segmentos com inclinação potência de dois; aceita SiLU e GELU e gasta cerca de 90 % menos LUTs que a unidade de múltiplos limiares.
> *Ação:* ler; o código de treino é aberto.

> **Venieris et al., "Mitigating Memory Wall Effects in CNN Engines with On-the-Fly Weights Generation" (unzipFPGA), TODAES 2023.** [arXiv 2307.13412](https://arxiv.org/abs/2307.13412) · `[PDF]`
> *O que faz.* Gera pesos dentro do chip nas camadas limitadas por banda. *Ação:* citar quando o assunto for banda de pesos.

> **Li et al., "A Tile-Based Feature Map Compression Method for Multi-Stride Winograd Algorithm", TCAS-II 2026.** [10.1109/TCSII.2026.3693787](https://doi.org/10.1109/TCSII.2026.3693787) · `[resumo]`
> *O que faz.* Stride 2 com Winograd: 45,9 a 75,3 % menos multiplicações em VGG16 e MobileNetV1. *Por que importa.* Nossa conv1 tem stride 2. *Ação:* citar no artigo 2.

> **Lu et al., "WinTA: An Efficient Reconfigurable CNN Training Accelerator With Decomposition Winograd", TCAS-I 2024.** [10.1109/TCSI.2023.3338471](https://doi.org/10.1109/TCSI.2023.3338471) · `[resumo]`
> *O que faz.* Decomposição de Winograd com transformadas unificadas para vários tipos de conv, em treino. *Ação:* só saber.

> **Wang et al., "An FPGA-Based Accelerator Enabling Efficient Support for CNNs with Arbitrary Kernel Sizes", ISCAS 2024.** [arXiv 2402.14307](https://arxiv.org/abs/2402.14307) · `[PDF]`
> *O que faz.* Segmenta kernels de 3×3 a 31×31 no mesmo circuito, sem Winograd nos trechos lidos. *Por que importa.* É a alternativa à nossa tese: adaptar o hardware ao kernel, em vez de restringir o
> kernel. *Ação:* citar na introdução do artigo 1.

> **Jiang et al., "Accelerating Large Kernel Convolutions with Nested Winograd Transformation", 2021.** [arXiv 2102.13272](https://arxiv.org/abs/2102.13272) · `[PDF]`
> *O que faz.* Decompõe kernels grandes em 3×3 aninhados, com 1,41 a 3,29× menos multiplicações que a decomposição linear de 5×5 a 9×9 (número do resumo). *Por que importa.* Mantém os
> pesos; nós trocamos a rede. *Ação:* citar no artigo 3.

> **Packing em DSP.** SA4, FPL 2024 ([10.1109/FPL64840.2024.00036](https://doi.org/10.1109/fpl64840.2024.00036), `[PDF]`): packing de 4 bits numa matriz sistólica. UDP, FPGA 2026
> ([10.1145/3748173.3779194](https://doi.org/10.1145/3748173.3779194), `[resumo]`): framework geral de packing. HiKonv, ASP-DAC 2022 ([arXiv 2112.13972](https://arxiv.org/abs/2112.13972),
> `[metadados]`). *Por que importa.* Nenhum dos trechos lidos trata depthwise. *Ação:* ler o UDP.

Buscas sem resultado direto: "depthwise convolution DSP packing 4-bit FPGA", "Winograd accelerator depthwise unified datapath 2024 2025 2026", "pointwise 1x1 weight bandwidth Winograd engine".

---

## 3. Alguém já fez algo parecido?

| artigo nosso | trabalho mais próximo | o que nos separa |
|---|---|---|
| 1. Custo de restringir o kernel | Wu et al. 2019; He e Sun 2015 | uma receita só, rede inteira com um kernel, vários corpos e seeds, INT8 e controle da cabeça (FC ou GAP) |
| 2. Numérica do Winograd no acelerador | wiNAS (Fernandez-Marques et al., MLSys 2020); Andri et al. 2022; Wino Vidi Vici 2024 | a aritmética exata de um motor com packing, e também F(3,2) em redes 2×2 |
| 3. Recuperar a perda dos kernels pequenos | SESR 2022; Nested Winograd 2021 | mecanismos comparados na mesma receita, com destilação e controle |

> **Fernandez-Marques et al., "Searching for Winograd-aware Quantized Networks", MLSys 2020.** [arXiv 2002.10711](https://arxiv.org/abs/2002.10711) · `[resumo]`
> *O que faz.* A wiNAS escolhe, por camada, conv direta ou F2 / F4 / F6; o kernel fica em 3×3. *Por que importa.* "Escolha por camada com Winograd" já existe; "kernel por camada com
> Winograd" é o que não encontrei. *Ação:* já citado; deixar essa diferença explícita.

**Por que o 2×2 perde 5 pp com FC e pouco com GAP?** Não encontrei quem compare as duas cabeças por tamanho de kernel. O que ajuda a formular a hipótese:

> **Kayhan, van Gemert, "On Translation Invariance in CNNs", CVPR 2020.** [arXiv 2003.07064](https://arxiv.org/abs/2003.07064) · `[PDF]`
> *O que faz.* Mostra que uma conv com zero-padding já codifica posição absoluta, mesmo com pooling global no fim. *Por que importa.* A FC lê a posição direto do mapa; o GAP só vê o que as
> convs codificaram. *Ação:* citar na discussão FC × GAP, como hipótese.

> **Islam et al., "Global Pooling, More than Meets the Eye", ICCV 2021** ([arXiv 2108.07884](https://arxiv.org/abs/2108.07884)) e **"Position, Padding and Predictions", 2021**
> ([arXiv 2101.12322](https://arxiv.org/abs/2101.12322)) · `[metadados]`. *Ação:* ler junto com o anterior.

> **Alsallakh et al., "Mind the Pad", ICLR 2021.** [arXiv 2010.02178](https://arxiv.org/abs/2010.02178) · `[PDF]`
> *O que faz.* Padding aplicado de forma desigual deixa os pesos assimétricos e cria pontos cegos na detecção de objetos pequenos. *Por que importa.* Aviso para levar redes 2×2 à detecção.
> *Ação:* só saber.

---

## 4. Co-projeto de rede e acelerador

> **Li et al., "WinoGen", DAC 2024.** [10.1145/3649329.3657392](https://doi.org/10.1145/3649329.3657392) · `[PDF]`
> *O que faz.* Gera o IP em Chisel. O IP F(6,3) roda 1×1, 3×3, 5×5 e 7×7 **no mesmo circuito** (tabela 1), e a tabela 2 traz VGG16, AlexNet e YOLOv2 em 8–16 bits. *Por que importa.* Trocar de kernel por
> camada num motor Winograd não é inédito. *Ação:* já citado; ver o aviso abaixo.

> **Aviso para os artigos 2 e 3.** Eles citam o WinoGen como exemplo de motor com 2×2 por F(m,2) (`paper_winograd_fpga/main.tex:68`, `paper_recovery/main.tex:66` e `:104`). O texto do
> WinoGen promete kernel arbitrário, mas a tabela 1 não lista nenhum F(m,2) e a seção de fundamentos diz que o kernel costuma ser ímpar ("usually, k is even and n is odd"). Reler e
> trocar por "aceita kernel arbitrário", ou tirar a citação dessa frase.

> **Ye et al., "HybridDNN", DAC 2020.** [arXiv 2004.03804](https://arxiv.org/abs/2004.03804) · `[PDF]`
> *O que faz.* Cada instrução leva um campo `WINO_FLAG` que escolhe conv direta ou Winograd, e a exploração decide o modo; o modelo de latência erra 4,27 % (VU9P) e 4,03 % (PYNQ-Z1).
> *Por que importa.* É a régua para o erro de um modelo analítico. *Ação:* já citado; usar esses erros como referência.

> **Liu et al., "WinoCNN", ASAP 2021.** [arXiv 2107.04244](https://arxiv.org/abs/2107.04244) · `[PDF]`
> *O que faz.* Um elemento de processamento atende vários tamanhos de kernel com os mesmos DSPs. *Ação:* já citado.

> **Mok et al., "OSCAR: An Open-Source Flexible and Hierarchical AI Accelerator Generator with Accurate Power Model", TODAES 2026.** [10.1145/3841479](https://doi.org/10.1145/3841479) · `[resumo]`
> *O que faz.* Ferramenta aberta que produz Chisel e RTL sintetizável, com modelo de potência; o espaço de projeto inclui Winograd e matriz sistólica. *Por que importa.* Junta Winograd,
> geração de RTL e potência num trabalho só. *Ação:* **ler inteiro**; o PDF da ACM não abriu daqui.

> **Outras ferramentas que geram aceleradores, conferidas no texto.** Gemmini, DAC 2021 ([arXiv 1911.09925](https://arxiv.org/abs/1911.09925), `[PDF]`): matriz sistólica em Chisel, fabricada em 16 e 22 nm. AutoDNNchip, FPGA 2020
> ([arXiv 2001.03535](https://arxiv.org/abs/2001.03535), `[PDF]`): gera FPGA e ASIC, com predição a menos de 10 % do **medido** em 15 redes e 4 plataformas. FINN-R, TRETS 2018
> ([arXiv 1809.04570](https://arxiv.org/abs/1809.04570), `[PDF]`) e hls4ml ([arXiv 2103.05579](https://arxiv.org/abs/2103.05579), `[PDF]`): da rede ao FPGA. A palavra "Winograd" não aparece no texto de nenhum dos quatro.

> **Saglam, Zwolinski, "A Suitability Score to Optimize CNNs on an FPGA Accelerator", IEEE Access 2026.** [10.1109/ACCESS.2026.3740042](https://doi.org/10.1109/ACCESS.2026.3740042) · `[resumo]`
> *O que faz.* Uma nota por camada escolhe quais trocar por versões amigas do hardware. *Por que importa.* Método simples para decidir onde pôr 2×2. *Ação:* ler; é aberto.

> **Jiang et al., "Hardware/Software Co-Exploration of Neural Architectures", 2019.** [arXiv 1907.04650](https://arxiv.org/abs/1907.04650) · `[PDF]`
> *O que faz.* Busca conjunta de rede e FPGA, com kernels ímpares (3, 5, 7 num dos espaços). *Por que importa.* O 2×2 fica fora do espaço de busca. *Ação:* citar como lacuna. Fazer uma busca
> própria reabriria a decisão "sem NAS"; não proponho.

---

## 5. Winograd em poucos bits, 2023–2026

> **Mori et al., "Wino Vidi Vici", WACV 2024.** [10.1109/WACV57701.2024.00013](https://doi.org/10.1109/WACV57701.2024.00013) · `[PDF]`
> *O que faz.* 8 bits em todas as etapas, com fator de corte treinável no domínio Winograd e números complexos: cerca de 1 pp de perda na ResNet-18 / ImageNet, com 2,45× menos MACs.
> *Por que importa.* Corte treinável é alternativa à calibração da Fase 14. *Ação:* citar no artigo 2.

> **Pan et al., "Data-Free Group-Wise Fully Quantized Winograd Convolution via Learnable Scales", CVPR 2025.** [arXiv 2412.19867](https://arxiv.org/abs/2412.19867) · `[PDF]`
> *O que faz.* Ajusta só as escalas das matrizes, sem dados do domínio; em F(6,3) ganha 1,62 pp (ResNet-18) e 2,56 pp (ResNet-34) sobre o melhor PTQ anterior. *Por que importa.* É a via
> mais barata para o nosso F(6,3). *Ação:* **testar** se a Fase 14 reabrir.

> **Lohia, "NOVA: Discovering Well-Conditioned Winograd Transforms…", 2025.** [arXiv 2512.18453](https://arxiv.org/abs/2512.18453) · `[PDF]`
> *O que faz.* Busca pontos fracionários como ±5/6 e ±7/6: condicionamento 415× melhor em F(8,3), e a VGG16 em FP16 sai de 4,7 % para 75–78 %. *Por que importa.* Ponto com
> denominador 6 não vira só deslocamento, o que custa no hardware. Preprint de um autor. *Ação:* só saber.

> **He et al., "SFC: Achieve Accurate Fast Convolution under Low-precision Arithmetic", ICML 2024.** [arXiv 2407.02913](https://arxiv.org/abs/2407.02913) · `[PDF]`
> *O que faz.* Troca Winograd por uma transformada de Fourier simbólica, melhor em poucos bits. *Ação:* já citado.

> **Wang et al., "Fast Convolution Meets Low Precision" (LoWino), TACO 2024.** [10.1145/3632956](https://doi.org/10.1145/3632956) · `[resumo]`. Quantiza dentro do domínio Winograd, em CPU. *Ação:* só saber.

> **Park et al., "WINS: Winograd Structured Pruning", ICCV 2025.** [10.1109/ICCV51701.2025.02087](https://doi.org/10.1109/ICCV51701.2025.02087) · `[PDF]`. Poda estruturada no domínio
> Winograd: até 2,8× em GPU mantendo a acurácia da ResNet-18. *Ação:* só saber.

> **Para ler; por ora, só `[metadados]`:** WinoTrain, DAC 2023 ([10.1109/DAC56929.2023.10247805](https://doi.org/10.1109/DAC56929.2023.10247805)); Chen et al., quantização completa, NeurIPS 2023
> ([10.52202/075280-0885](https://doi.org/10.52202/075280-0885)); Protsenko et al., ECCV 2024 ([10.1007/978-3-031-73636-0_11](https://doi.org/10.1007/978-3-031-73636-0_11)); HAW, IEEE SPL 2023
> ([10.1109/LSP.2023.3258863](https://doi.org/10.1109/LSP.2023.3258863)); CAT-8Q, 2025 ([10.1145/3784013.3784035](https://doi.org/10.1145/3784013.3784035)).

> **Liu, "Precision Complexity of Algebraic Computation", 2026.** [arXiv 2612.21447](https://arxiv.org/abs/2612.21447) · `[resumo]`
> *O que faz.* Limites teóricos de quantos bits custa economizar uma multiplicação; para matrizes 2×2, um bit extra. *Ação:* citar como motivação teórica, depois de ler.

**Leitura do bloco.** A linha principal é 8 bits. Não encontrei 4 bits com treino no domínio Winograd em 2025–2026 (busca: "4-bit quantized Winograd convolution training Winograd domain weights").

---

## 6. Pontes: compressão de imagem, vídeo e super-resolução

Hipótese testada: essas redes são quase só 3×3 em alta resolução. **Vale para umas e não para outras.** Conta minha, em MACs por pixel, com as arquiteturas lidas no código do CompressAI
(`google.py`, `waseda.py`, `layers.py`) e, para EDSR, FSRCNN e SESR, com as configurações dos artigos escritas à mão:

| rede | 3×3 | outros |
|---|---|---|
| cheng2020-anchor (compressão), codificador / decodificador | **95,9 % / 97,9 %** | 1×1 |
| EDSR-baseline ×2 (super-resolução) | **100 %** | – |
| SESR-M5 ×2 | **85 %** | 5×5 nas pontas |
| FSRCNN ×2 | 42 % | 9×9 36 %, 5×5 11 %, 1×1 11 % |
| bmshj2018-hyperprior, com o hyperprior | **2 %** | 5×5 com stride 2: 86 %, 1×1 (GDN) 12 % |

Consequência: restringir o kernel tem o que fazer no bmshj2018 (trocar 5×5 por 3×3 ou 2×2), e o cheng2020 já serve a um motor 3×3 como está.

> **Augusto, Arguilar, da Silveira, Grellert, "Exploring Asymmetric Autoencoder Architectures for Computationally Efficient Neural Image Compression", IEEE Design & Test 2026.** [10.1109/MDAT.2025.3615794](https://doi.org/10.1109/mdat.2025.3615794) · `[resumo]`
> *O que faz.* Poda camadas do decodificador: 18 % menos tempo em GPU e 46 % em CPU, por 3,4 a 5 % mais bits. *Por que importa.* Mesma pergunta que a nossa (quanto custa simplificar), em outra tarefa. *Ação:* citar; ponte mais direta.

> **Lorenzon, Pereira, Grellert, "Design of a Flexible Hardware Accelerator for Fast Convolutions Using Row-Stationary Dataflow", SBCCI 2026.** [10.1109/SBCCI69725.2026.11706755](https://doi.org/10.1109/sbcci69725.2026.11706755) · `[resumo]`
> *O que faz.* Acelerador aberto, 65 nm, 200 MHz, com vários tamanhos de filtro e stride, avaliado na LeNet-5. *Por que importa.* Ponto de comparação sem Winograd: nele, 2×2 e 3×3 mostrariam o ganho direto de MACs. *Ação:* citar no artigo 1.

> **Gomes, Grellert, Ramos, Bampi, "End-to-End Neural Video Compression: A Review", OJCAS 2025.** [10.1109/OJCAS.2025.3559774](https://doi.org/10.1109/ojcas.2025.3559774) · `[metadados]`. *Ação:* ler primeiro, para entrar no assunto.

> **Zhang, Mao, Wang, "VCNPU", TVLSI 2025.** [10.1109/TVLSI.2024.3515113](https://doi.org/10.1109/TVLSI.2024.3515113) · `[resumo]`
> *O que faz.* Compressão neural de vídeo com rede reparametrizável e acelerador projetados juntos. *Por que importa.* É o modelo de artigo "rede + hardware" nessa área. *Ação:* ler inteiro.

> **Shi et al., "Efficient Super-Resolution System With Block-Wise Hybridization and Quantized Winograd on FPGA", TCAD 2023.** [10.1109/TCAD.2023.3247621](https://doi.org/10.1109/TCAD.2023.3247621) · `[resumo]`
> *O que faz.* Super-resolução em FPGA com Winograd quantizado. *Por que importa.* A combinação já existe. *Ação:* citar se formos para super-resolução.

> **Filtros neurais de VVC.** Shao et al., workshop da ICML 2023 ([página](https://icml.cc/virtual/2023/28404), `[resumo]`): troca o 3×3 por 1×1 + 3×1 + 1×3 e chega a 17,7 kMAC por pixel. Li et al.
> ([arXiv 2309.05846](https://arxiv.org/abs/2309.05846), `[PDF]`): filtro com blocos residuais 3×3, até 673 kMAC por pixel. *Por que importa.* A linha leve foge do 3×3; um motor Winograd só ajuda na pesada.
> *Ação:* a pergunta boa é se 3×3 com Winograd empata com a versão decomposta em custo real.

> **Compressão neural em FPGA.** Mazouz et al. ([arXiv 2503.04832](https://arxiv.org/abs/2503.04832), `[PDF]`): destilação, quantização híbrida e GDN amiga do hardware. VQ-LIC ([arXiv 2609.29727](https://arxiv.org/abs/2609.29727),
> `[PDF]`): codificador depthwise + pointwise em INT8, 47,98 quadros/s, código aberto. *Ação:* citar se a ponte virar trabalho.

---

## 7. Medir hardware com credibilidade

| ferramenta | mede | observação |
|---|---|---|
| Verilator | função e ciclos do RTL | aberta; combina com teste bit a bit e com tensores reais |
| Vivado com atividade da simulação (SAIF) | potência no FPGA | bem mais defensável que a estimativa sem vetores |
| OpenROAD + ASAP7 | área, frequência e potência com place and route | PDK preditivo: serve para comparar projetos entre si, não como silício |
| OpenROAD + SKY130 | idem, em PDK fabricável de 130 nm | tecnologia antiga; o grupo já usou um PDK aberto (abaixo) |
| CACTI | área, tempo e energia de SRAM | para as memórias que o PDK não traz |
| Ramulator / DRAMsim | latência de DRAM | troca o modelo de memória otimista |
| Timeloop + Accelergy | energia por mapeamento, antes do RTL | conferir antes se dá para descrever o Winograd |

As linhas acima, fora o ASAP7, vêm de conhecimento geral das ferramentas, não de um artigo lido hoje; não testei nenhuma nas nossas máquinas.

> **Alexakis et al., 2026.** [arXiv 2606.19866](https://arxiv.org/abs/2606.19866) · `[PDF]`. Mede o custo de alterar uma matriz sistólica em 7 nm com OpenROAD e os ciclos com SCALE-Sim. *Por que importa.*
> É o formato de avaliação que uma mudança pequena de hardware pede: antes e depois, na mesma ferramenta. *Ação:* copiar o formato.

> **Pires et al., "Physical Implementation of the NoX RISC-V Core Using an Open PDK", SBCCI 2025.** [10.1109/SBCCI66862.2025.11218642](https://doi.org/10.1109/sbcci66862.2025.11218642) · `[metadados]`
> *Por que importa.* Há experiência com PDK aberto entre coautores do orientador. *Ação:* perguntar a eles antes de montar o fluxo.

---

## 8. Onde publicar

Datas lidas nas páginas oficiais em 2026-12-24. Conferir de novo antes de submeter.

| lugar | prazo | tamanho | quando e onde | cabe |
|---|---|---|---|---|
| [FCCM 2027](https://www.fccm.org/call-for-papers-2027/) | resumo 10/01, artigo 17/01 | 8 ou 4 p. + refs | 9–12/05 | cedo demais; revisão duplo-cega |
| [IJCNN 2027](https://ijcnn.org/2027) | 31/01 | 6 p. | 14–18/06, Cidade do Cabo | artigos 1 ou 3 |
| [ISVLSI 2027](https://ieee-isvlsi.github.io/ISVLSI_2027_Website/) | 01/03 (provisório) | 6 p. | 7–9/07, Orlando | artigo 2 |
| [MWSCAS 2027](https://mwscas2027.org/) | 08/03 | não conferido | 8–12/08, Lafayette (EUA) | artigo 2 |
| [ESWEEK 2027](https://esweek.org/) | resumo 22/03, artigo 29/03; *late breaking* 04/06 | não conferido | 10–15/10, Long Beach | rede + hardware |
| [ICIP 2027](https://2027.ieeeicip.org/important-dates/) | 31/03 | 5 p. + 1 de refs | 29/11–03/12, Singapura | artigo 1; ponte com compressão |
| [WCAS 2027](https://chipontheisland2027.ufsc.br/wcas/) | 31/03 | 2 a 4 p. | 23–27/08, Florianópolis | trabalho curto de hardware |
| [**SBCCI 2027**](https://chipontheisland2027.ufsc.br/sbcci/) | **05/04** | 4 p. + 1 só de refs | 23–27/08, Florianópolis | artigo 2, ou redes alternadas |
| [**SForum 2027**](https://chipontheisland2027.ufsc.br/sforum/) | 28/05 | 2 a 4 p. | 23–27/08, Florianópolis | só pesquisa de graduação: bom para um primeiro trabalho |
| [FPL 2027](https://2027.fpl.org/) | não anunciado (o de 2026 foi em março) | – | 30/08–03/09, Lyon | artigo 2 com medida |
| [BMVC 2027](https://bmvc2027.bmva.org/dates/) | não anunciado | – | 13–16/09, Bath | artigos 1 ou 3 |
| [BRACIS / ENIAC 2027](https://bracis.sbc.org.br/2027/) | não anunciado | – | 20–23/10, **Porto Alegre** | artigos 1 ou 3, sem viagem |
| DATE 2028 | não anunciado ([o de 2027](https://www.date-conference.com/call-for-papers) foi 13 e 20/09/2026) | – | – | rede + hardware |
| LASCAS 2028 | não anunciado ([o de 2027](https://attend.ieee.org/lascas-2027/) foi 29/09/2026) | – | – | artigo 2 |
| WACV 2028, SIBGRAPI 2027, ICCAD 2027, ASP-DAC 2028 | não anunciado | – | – | – |
| [DAC 2027](https://dac.com/2027) | não achei a data na página oficial; um agregador diz 11/11/2026 | – | 11–14/07, San Jose | já passou, se o agregador estiver certo |
| [OJCAS](https://ieee-cas.org/publication/OJCAS/ojcas-manuscript-submission-guide), TCAS-I/II, TVLSI | contínuo | não conferido | – | artigo 2 estendido |
| [JICS](https://jics.org.br/ojs/index.php/JICS/about/submissions) | contínuo | não conferido | – | versão estendida do SBCCI |
| TRETS, IEEE ESL, Design & Test | contínuo | não conferido | – | trabalho curto (ESL), rede + hardware (D&T) |

- **Custo.** A OJCAS cobra US$ 2.160. O [acordo CAPES–IEEE](https://open.ieee.org/partners/capes-transformative-agreement/) cobre a taxa em periódicos IEEE abertos e híbridos, para artigo **aceito** entre
  05/11/2024 e 30/10/2027, com autor correspondente de instituição participante e e-mail institucional; páginas extras não entram. Falta confirmar a UFRGS na lista. Há também um contrato CAPES–ACM; não achei as regras dele.
- **SBCCI.** Exige DOI em toda referência que tenha um, pode rejeitar por referência não verificável e pede que o uso de IA generativa seja declarado nos agradecimentos. Dá selo de
  reprodutibilidade, e nosso repositório já é público. Os melhores artigos são convidados para D&T, OJCAS e JICS.
- **Revisão duplo-cega** (FCCM, WCAS): este repositório público tem o texto dos artigos. Ver a regra de cada lugar antes.
- Um artigo não pode estar em dois lugares ao mesmo tempo.
