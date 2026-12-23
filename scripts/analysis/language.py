"""The language of a figure's texts, for scripts/analysis/style.py:savefig. Every figure is written in pt-BR (comma_decimals:
decimal comma, true minus, '64 px'); with FIG_LANG=en in the environment savefig calls english() instead, for the papers' copies
(docs/plans/PAPERS_PLAN.md, 2026-12-06): a figure a paper uses is translated phrase by phrase, loses its suptitle (the caption
carries it) and goes to results/figures_generated_en/<phase>/; any other is skipped. A text left with Portuguese in it fails the
figure, naming the text, so no figure ships half translated.

    FIG_LANG=en python -m scripts.phase15.distillation      # and likewise each phase script
"""
import re
from pathlib import Path

import matplotlib.ticker as mticker
from matplotlib.table import Table
from matplotlib.text import Text

DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")  # only digit.digit: 'et al.' and the like stay
MINUS = re.compile(r"(?<![\w.,])-(?=\d)")  # a sign, not a joiner: '-0,5' -> '−0,5'; '11-5-3' and 'k11-2' stay
PX = re.compile(r"(?<=\d)px\b")  # '64px' -> '64 px', as the article writes it (the code's keys keep '64px')


def pt_br(text):
    """A figure text as the article prints it: decimal comma, true minus sign, '64 px'."""
    return PX.sub(" px", MINUS.sub("−", DECIMAL.sub(",", text)))


class _Comma(mticker.Formatter):
    """Any tick formatter, with a decimal comma: delegates to the one it wraps, then swaps the point (or applies `fn`: the
    papers' English copies translate their tick labels through it, english() below)."""

    def __init__(self, inner, fn=lambda s: DECIMAL.sub(",", s)):
        self.inner, self.fn = inner, fn

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def __call__(self, x, pos=None):
        return self.fn(self.inner(x, pos))

    def format_ticks(self, values):
        return [self.fn(s) for s in self.inner.format_ticks(values)]

    def get_offset(self):
        return self.fn(self.inner.get_offset())


def comma_decimals(fig):
    """Every number of a figure with a decimal comma, a true minus sign and '64 px', as the report and article write them (pt-BR):
    its texts (titles, labels, legends, table cells) now, its ticks when they are drawn (matplotlib's own minus) -- one
    pass here instead of a format per f-string."""
    texts = fig.findobj(Text) + [c.get_text() for t in fig.findobj(Table) for c in t.get_celld().values()]
    for t in texts:
        t.set_text(pt_br(t.get_text()))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):  # shared axes share one formatter: wrapped once
            if not isinstance(axis.get_major_formatter(), _Comma):
                axis.set_major_formatter(_Comma(axis.get_major_formatter()))
            if not isinstance(axis.get_minor_formatter(), _Comma):
                axis.set_minor_formatter(_Comma(axis.get_minor_formatter()))


# The papers' English copies
PAPER_FIGS = {  # name -> paper (kernel cost | recovery | winograd), as in PAPERS_PLAN
    "11_factorial_matched_pairs.png": "kernel", "26_kernel_controls.png": "kernel",
    "03_kernel_vgg16.png": "kernel", "16_quantization_robustness.png": "kernel", "04_kernel_effect_everywhere.png": "kernel",
    "02_caminho.png": "recovery", "01_hybrids.png": "recovery", "01_distillation.png": "recovery",
    "27_large_stem.png": "recovery", "01_bottleneck_fire.png": "recovery", "18_training_curves.png": "kernel",
    "22_effective_receptive_field.png": "recovery", "07_f63_collapse.png": "winograd",
    "01_winograd_numerics.png": "winograd", "08_f63_own_error.png": "winograd", "09_accuracy_vs_time_per_net.png": "winograd",
    "03_f63_scales.png": "winograd", "02_f63_placement.png": "winograd",
}

# (Portuguese, English), applied in order as plain substrings: longer phrases first, so a short one never splits them
PHRASES = [
    ("AlexNet 64 px com GAP + BN: 24 redes = 2 strides × 2 primeiras camadas × 3 corpos × 2 kernels do corpo",
     "64-px AlexNet with GAP + BN: 24 networks = 2 strides × 2 first layers × 3 bodies × 2 body kernels"),
    ("AlexNet 64 px com GAP + BN, primeira camada com stride 1, sem atalho: convs trocadas por blocos Bottleneck ou Fire",
     "64-px AlexNet with GAP + BN, first-layer stride 1, no skip: convolutions replaced by Bottleneck or Fire units"),
    ("conv1 = kernel do corpo", "first layer = body kernel"),
    ("conv1 11×11 +\n", "first layer\n11×11 +\n"),  # a wrapped panel title (22_effective_receptive_field): one more break
    ("conv1 11×11", "first layer 11×11"),
    ("stride da primeira camada", "first-layer stride"),
    ("seeds 43 e 44 (pontos grandes: 42)", "seeds 43 and 44 (large dots: 42)"),
    ("números: FP32 em cima, INT8 embaixo", "numbers: FP32 above, INT8 below"),
    ("VGG16 3×3 (GAP + BN), referência externa", "VGG16 3×3 (GAP + BN), external reference"),
    ("AlexNet 64 px, kernels próprios 11-5-3-3-3 (GAP + BN)", "64-px AlexNet, its own 11-5-3-3-3 kernels (GAP + BN)"),
    ("AlexNet 64 px com FC + Dropout + BN", "64-px AlexNet with FC + Dropout + BN"),
    ("AlexNet 64 px com GAP + BN", "64-px AlexNet with GAP + BN"),
    ("AlexNet 64 px", "64-px AlexNet"),
    ("conv comum (ref.)", "plain conv (baseline)"),
    ("AlexNet original sem adaptar (mapa 1×1): a referência, a mesma em todos os painéis (só a validação)",
     "unadapted AlexNet (1×1 map): the reference, the same in every panel (validation only)"),
    ("treino: média da época, com aumento de dados (e Dropout ligado no classificador FC)",
     "training: epoch mean, with augmentation (and Dropout on in the FC classifier)"),
    ("época escolhida: a melhor na validação, de onde o QAT parte", "chosen epoch: the best on validation, where QAT starts"),
    ("validação (10% do treino separados)", "validation (10% of the training set held out)"),
    ("Época (FP32)", "Epoch (FP32)"),
    ("sem BN", "without BN"),
    ("influência do pixel\n(1 = a maior)", "pixel influence\n(1 = the largest)"),
    ("(layout 64 px)", "(64-px layout)"),
    ("metade em ", "half in "),
    ("tempo por imagem ÷ o do F(2,3)\n(camadas que os três motores executam, 64 px)",
     "time per image ÷ F(2,3)'s\n(layers all three engines run, 64 px)"),
    ("braço da 1ª metade", "1st-half arm"),
    ("braço da 2ª metade", "2nd-half arm"),
    ("mediana de cada metade", "median of each half"),
    ("braço − FP32", "arm − FP32"),
    ("pior caso, F(6,3) em todas as convs", "worst case, F(6,3) on every conv"),
    ("pior caso, F(6,3) em uma conv a cada duas", "worst case, F(6,3) on every second conv"),
    ("deslocamentos calibrados (f63c), F(6,3) em todas", "calibrated shifts (f63c), F(6,3) on every conv"),
    ("faixa do observer\n÷ a do sinal limpo", "observer range\n÷ clean signal's"),
    ("U não zerado\npelo deslocamento (%)", "U not zeroed\nby the shift (%)"),
    ("conv F(6,3), na ordem da rede", "F(6,3) conv, in network order"),
    ("convs F(6,3))", "F(6,3) convs)"),
    ("Da AlexNet original à melhor rede, um fator por vez\n(média das seeds; entre parênteses, o ganho do passo em p.p.)",
     "seed mean; in parentheses, each step's gain (pp)"),  # 02_caminho's axes title: its first line is the caption's
    ("% dos MACs em convoluções que o Winograd executa\n(stride 1, kernel 2×2 ou 3×3)",
     "% of MACs in convolutions a Winograd engine runs\n(stride 1, 2×2 or 3×3 kernel)"),
    ("tempo por imagem ÷ o do F(2,3) (camadas que os três circuitos executam, 64 px)",
     "time per image ÷ F(2,3)'s (layers all three circuits run, 64 px)"),
    ("(melhor época FP32 antes de 80% do treino)", "(best FP32 epoch before 80% of training)"),
    ("liga as médias FP32: (a) mesmos MACs", "joins the FP32 means: (a) same MACs"),
    ("parte comum com menos da metade das ops", "shared part under half of the ops"),
    ("(a) mesmo custo: o kernel ou a capacidade?", "(a) same cost: kernel or capacity?"),
    ("(b) kernel maior em todas as convoluções", "(b) larger kernel in every convolution"),
    ("F(6,3) no braço (à direita, top-1 no teste)", "F(6,3) in the arm (right: test top-1)"),
    ("passo · MACs por imagem (custo efetivo)", "step · MACs per image (effective cost)"),
    ("um bloco por estágio (corpo de 5 convs)", "one unit per stage (5-conv body)"),
    ("cor = kernel (da 1ª à última conv)", "color = kernel (first to last conv)"),
    ("INT8 − FP32 (p.p.)\nnegativo = perde no INT8", "INT8 − FP32 (pp)\nnegative = lost in INT8"),
    ("Dropout 0 → 0,5 (só classificador FC)", "Dropout 0 → 0.5 (FC classifier only)"),
    ("(como na VGG16 original)", "(as in the original VGG16)"),
    ("com entrada\nampliada a", "with input\nupscaled to"),
    ("fronteira (sem as de anel)", "front (ringed runs left out)"),
    ("blocos mistos 3×3 / 2×2 (VGG16)", "mixed 3×3 / 2×2 blocks (VGG16)"),
    ("canais de entrada (entrada → saída)", "input channels (input → output)"),
    ("canais de entrada", "input channels"),
    ("entrada → saída", "input → output"),
    ("Classificador FC (+ Dropout) → GAP", "FC classifier (+ Dropout) → GAP"),
    ("calibrado por conv e posição", "calibrated per conv and position"),
    ("escalas calibradas do circuito", "circuit's calibrated scales"),
    ("shifts de pior caso", "worst-case shifts"),
    ("mediana calibrada", "calibrated median"),
    ("AlexNet FinalBottleneckResidual", "AlexNet Bottleneck + skip"),  # paper 3's names for these nets (tab:families)
    ("AlexNet FinalFireResidual", "AlexNet Fire + skip"),
    ("AlexNet FireBypass", "AlexNet Fire + bypass"),
    ("aprendido do pior caso", "learned (worst-case start)"),
    ("aprendido do circuito", "learned (circuit start)"),
    ("bits que U desce (su)", "bits U shifts down (su)"),
    ("dentro do ruído entre seeds", "within seed noise"),
    ("barra clara ao lado = INT8", "light bar beside = INT8"),
    ("barra cheia = FP32", "solid bar = FP32"),
    ("erro próprio\n(1 − cosseno)", "own error\n(1 − cosine)"),
    ("menor erro próprio", "lowest own error"),
    ("menos o último estágio", "all but the last stage"),
    ("só o último estágio", "last stage only"),
    ("mediana (barra: IC 95%)", "median (bar: 95% CI)"),
    ("mediana das 16 redes", "median of the 16 nets"),
    ("GAP (média global\n+ 1 linear)", "GAP (global average\n+ 1 linear)"),
    ("conv1 = kernel do corpo", "conv1 = body kernel"),
    ("Corpo 3×3 → 2×2, conv1 11×11 mantida", "Body 3×3 → 2×2, conv1 11×11 kept"),
    ("Stride da conv1 4 → 2", "Conv1 stride 4 → 2"),
    ("stride da\nconv1 → 1", "conv1\nstride → 1"),
    ("BatchNorm não → sim", "BatchNorm no → yes"),
    ("fator trocado: A → B", "factor changed: A → B"),
    ("← A melhor   ·   B melhor →", "← A better   ·   B better →"),
    ("seeds 43 e 44 (FP32)", "seeds 43 and 44 (FP32)"),
    ("cada seed (42, 43, 44)", "each seed (42, 43, 44)"),
    ("(uma seed por ponto)", "(one seed per point)"),
    ("média FP32 das seeds", "FP32 seed mean"),
    ("média das 3 seeds", "mean of 3 seeds"),
    ("média das seeds", "seed mean"),
    ("(média de 19 convs)", "(mean of 19 convs)"),
    ("(média de 10 convs)", "(mean of 10 convs)"),
    ("hard (classe do professor)", "hard (teacher's class)"),
    ("diferença fechada", "gap closed"),
    ("aluno 3×3 (controle)", "3×3 student (control)"),
    ("aluno 2×2", "2×2 student"),
    ("sem destilação", "without distillation"),
    ("com destilação", "with distillation"),
    ("Top-1 FP32 no teste (%)", "FP32 test top-1 (%)"),
    ("Top-1 no teste (%)", "Test top-1 (%)"),
    ("top-1 no teste (%)", "test top-1 (%)"),
    ("INT8 inflado pelo QAT", "INT8 inflated by QAT"),
    ("simulação inflada pelo QAT", "simulation inflated by QAT"),
    ("simulação − FP32", "simulation − FP32"),
    ("início do QAT", "start of QAT"),
    ("fim do QAT", "end of QAT"),
    ("1ª metade, resto F(2,3)", "1st half, rest F(2,3)"),
    (", resto F(2,3)", ", rest F(2,3)"),
    ("1ª metade", "1st half"),
    ("2ª metade", "2nd half"),
    ("1 a cada 2", "1 in 2"),
    ("1 a cada 3", "1 in 3"),
    ("kernel por bloco", "per-block kernel"),
    ("conv1 profunda", "deep conv1"),
    ("conv1\ngrande", "large\nconv1"),
    ("corpo\nde 5", "5-conv\nbody"),
    ("dois blocos por estágio", "two units per stage"),
    ("dois por\nestágio", "two per\nstage"),
    ("2 por\nestágio", "2 per\nstage"),
    ("dois 2×2 por estágio", "two 2×2 per stage"),
    ("dois 3×3 por estágio", "two 3×3 per stage"),
    ("dois por estágio", "two per stage"),
    ("2 por estágio", "2 per stage"),
    ("+ atalho", "+ skip"),
    ("mesmos MACs de convolução", "same convolution MACs"),
    ("mesmos MACs", "same MACs"),
    ("Pré-treino ImageNet", "ImageNet pretraining"),
    ("pré-treino ImageNet", "ImageNet pretraining"),
    ("pré-treino", "pretraining"),
    ("layout original", "original layout"),
    ("AlexNet original", "original AlexNet"),
    ("VGG16 original", "original VGG16"),
    ("AlexNet sem adaptar", "unadapted AlexNet"),
    ("sem adaptar", "unadapted"),
    ("FC sem Dropout", "FC without Dropout"),
    ("com BN", "with BN"),
    ("taxa ", "lr "),
    ("canais", "channels"),
    ("alternado", "alternating"),
    ("conv comum", "plain conv"),
    ("calibrada", "calibrated"),
    ("calibrado", "calibrated"),
    ("mediana", "median"),
    ("circuito (f63c)", "circuit (f63c)"),
    ("pior caso", "worst case"),
    ("exata", "exact"),
    ("MACs por imagem", "MACs per image"),
    ("redes na fronteira:", "nets on the front:"),
    ("outras redes", "other nets"),
    ("outras", "others"),
    ("um par de redes", "one pair of nets"),
    ("uma seed", "one seed"),
    ("pares", "pairs"),
    ("parâm.", "params"),
    ("todas", "all"),
    ("preenchimento / linhas", "fill / lines"),
    ("p.p.", "pp"),
]
RULES = [  # (regex, replacement), after the phrases: word order and number format
    (re.compile(r"INT8 \(não mostrado\): entre (\S+) e (\S+) pp do FP32 em cada rede"),  # hybrids.int8_note
     r"INT8 (not shown): \1 to \2 pp from FP32 in every network"),
    (re.compile(r"\bpar (AlexNet|VGG16|ResNet-18)\b"), r"\1 pair"),
    (re.compile(r"mapa final (\d+×\d+)"), r"\1 final map"),
    (re.compile(r"mapa\s(\d+×\d+)"), r"\1 map"),
    (re.compile(r"corpo (\d+×\d+)"), r"\1 body"),
    (re.compile(r"(?<=\d)(?<!F\(\d),(?=\d)"), "."),  # a decimal comma some labels carry, not the one of F(m,r)
    (re.compile(r"(?<![\w.,])-(?=\d)"), "−"),  # a sign, as on the ticks
]
WORDS = re.compile(r"[áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÇªº]|\b(com|sem|de|da|das|do|dos|para|por|pelo|pela|rede|redes|treino|teste|"
                   r"cada|mais|menos|entre|sobre|um|uma|ou|em|nos|nas|quanto|onde|aluno|professor|camada|camadas|largura|"
                   r"ganho|perda|melhor|pior|corpo|bloco|blocos|atalho|passo|todas|todos|fator|fatores|escala|escalas|metade|"
                   r"primeira|segunda|tempo|imagem|linha|ponto|pontos|mediana|faixa|sinal|antes|depois|igual|mesma|mesmo|"
                   r"contra|ainda|pendente|treinada|treinado|rodada|mapa|outras|pares|taxa|canais)\b")  # accents or a common word


def translate(s):
    for pt, en in PHRASES:
        s = s.replace(pt, en)
    for rx, en in RULES:
        s = rx.sub(en, s)
    return s


def texts(fig):
    return fig.findobj(Text) + [c.get_text() for t in fig.findobj(Table) for c in t.get_celld().values()]


def english(fig, name, figs):
    """Translate `fig` in place; return its English directory, or None when no paper uses it."""
    if name not in PAPER_FIGS:
        return None
    if getattr(fig, "_suptitle", None):
        fig._suptitle.remove()
        fig._suptitle = None
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for get, set_ in ((axis.get_major_formatter, axis.set_major_formatter),
                              (axis.get_minor_formatter, axis.set_minor_formatter)):
                if not isinstance(get(), _Comma):
                    set_(_Comma(get(), translate))
    fig.canvas.draw()  # tick labels exist only once drawn
    left = []
    for t in texts(fig):
        t.set_text(translate(t.get_text()))
        if WORDS.search(t.get_text()):
            left.append(t.get_text())
    if left:
        raise ValueError(f"{name}: untranslated text {sorted(set(left))}")
    return Path(str(figs).replace("figures_generated", "figures_generated_en"))
