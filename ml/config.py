"""Dataclasses of every protocol value (data, FP32, QAT, qat_wino, detection / segmentation). The YAMLs in configs/ fill them."""
from dataclasses import dataclass
from typing import Optional

DEFAULT_EPOCHS = 100
DEFAULT_QAT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_WEIGHT_DECAY = 5e-4  # must match configs/training.yaml, which always overrides this
DEFAULT_EARLY_STOPPING_PATIENCE = 5


@dataclass
class DataConfig:
    dataset_path: str = ""       # set at runtime via kagglehub
    img_size: int = 64
    num_classes: int = 200
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    train_val_split: float = 0.9
    seed: int = 42
    # "legacy": RRC(0.7-1) + rotation 15 + AutoAugment (Phases 1-10). "crop_flip_autoaug": 4-px pad + random crop + flip
    # (He et al. 2016) then AutoAugment's ImageNet policy (Cubuk et al. 2019) -- Phase 11 since 2026-10-03
    train_aug: str = "legacy"
    # enlarge every image to this side after augmenting at img_size (Phase 11 input-size block: torchvision's AlexNet
    # layout at its native 224 px input, docs/logs/PHASE11_LOG.md "Input 224 and VGG kernel blocks"); None = no resize
    upscale_to: Optional[int] = None


@dataclass
class TrainerConfig:
    # ── core ─────────────────────────────────────────────────────────
    epochs: int = DEFAULT_EPOCHS
    lr: float = DEFAULT_LEARNING_RATE            # override per-model via register_model(lr=...)
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    # ── regularisation ───────────────────────────────────────────────
    label_smoothing: float = 0.1
    grad_clip_norm: Optional[float] = None
    # ── optimizer ────────────────────────────────────────────────────
    optimizer: str = "adamw"     # "adamw" (Phases 1-10) | "sgd": momentum SGD, L2 weight decay (Krizhevsky et al. 2012)
    momentum: float = 0.9        # sgd only
    # ── training options ─────────────────────────────────────────────
    use_amp: bool = True         # set False for QAT fine-tuning
    early_stopping_patience: Optional[int] = DEFAULT_EARLY_STOPPING_PATIENCE
    warmup_epochs: int = 0       # linear LR warmup before cosine decay; 0 disables
    eta_min: float = 0.0         # cosine decay floor (QAT: 1% of its start lr, Wu et al. 2020 App. A.2)
    reset_scheduler_on_resume: bool = False  # skip the checkpoint's stale scheduler state
                                              # (wrong T_max) when resuming into a bigger epochs budget
    # ── distillation (Phase 15; FP32 stage only) ─────────────────────
    # "<experiment>/<model>": the teacher's run, its <model>_best.pth under ml.runtime.experiment_dir. All three None by
    # default: scripts/train.py:_protocol drops None fields, so every run saved before them keeps its protocol.
    distill_teacher: Optional[str] = None
    distill_alpha: Optional[float] = None
    distill_temperature: Optional[float] = None  # None: hard labels (DeiT); T: soft targets (Hinton et al. 2015)


@dataclass
class QATConfig:
    # ── fine-tuning schedule ─────────────────────────────────────────
    epochs: int = DEFAULT_QAT_EPOCHS
    lr: float = 1e-5
    weight_decay: float = 5e-4
    eta_min: float = 0.0
    # ── observer / BN freeze schedule ────────────────────────────────
    freeze_bn_epoch: Optional[int] = 3  # freeze BN running stats from this epoch on (None: never, Phase 11)
    disable_observer_epoch: Optional[int] = 5  # disable fake-quant observers from this epoch on (None: never)
    # activation ranges from this percentile of each batch instead of its max (None: the max, every run before
    # 2026-11-30); ml/quantization.py:_PercentileObserver
    act_clip_percentile: Optional[float] = None


@dataclass
class QATWinoConfig(QATConfig):
    """QATConfig + o que descreve CONTRA QUAL acelerador se treina.

    O estágio `qat_wino` não é "QAT genérico": ele troca as convs 3x3 pela
    numérica exata de uma linha de hardware do repo irmão Winograd-FPGA. Qual
    linha (`variant`) e se ela roda com 2 multiplicações por DSP (`pack`) mudam
    o resultado, então são CONFIG — não constante escondida na ponte.

    Até 2026-09-18 o bridge chamava `convert(model)` sem argumento nenhum, o que
    fixava F(4,3) sem packing; por isso as 14 medições de acurácia existentes são
    todas dessa combinação, e saem marcadas `≠HW` nas tabelas do artigo (o
    bitstream de deploy roda `--pack 1`).

    Os defaults abaixo reproduzem aquelas corridas. Mude-os pelo bloco
    `qat_wino:` do YAML do experimento, que é o mecanismo que o resto do repo já
    usa.
    """
    variant: str = "f43"      # f23 | f43 | f63 | f32 (F(3,2): the F(2,3) engine's 2x2 mode, its 2x2 convs; 2026-12-14)
    pack: bool = False        # 2 mult/DSP, com requantização por posição
    u_w: int = 9              # largura do campo de U dentro do DSP
    v_w: int = 8              # largura do campo de V
    k_dsp: int = 2            # acumulações dentro do DSP (não muda a aritmética)
    # Linha de hardware cujas escalas de packing (sv/ALIGN_BASE) ficam FIXAS, como no
    # netlist sintetizado (RT_SH=0): f23 | f23mf | f43 | f63 | f63ab18. None = sv
    # escolhido pelo V de cada camada (o M7 de 2026-09-24), um limite SUPERIOR.
    hw_params: Optional[str] = None
    # Quais convs elegíveis ficam Winograd: all | every2 / every3 (a 1ª, 3ª, ... / 1ª, 4ª, ... na ordem dos módulos) |
    # firsthalf / lasthalf (as primeiras / últimas ceil(n/2) em sequência, a contagem do every2) | only:<nomes> /
    # except:<nomes> (as convs com esses nomes ou abaixo deles / as outras) | cover (as convs cuja saída a 64 px tem lado >= o
    # m do tile, a cobertura do próprio motor: ml.winograd_bridge.small_map_convs, 2026-12-16); as outras voltam a conv exata
    # FP32 (ml.winograd_bridge.keep_winograd / wino_keep). Braços phase_14_winograd_f{43,63}_<modo>_pack (2026-11-24 em diante).
    wino_on: str = "all"
    # Variante das convs que wino_on deixa de fora (f23 | f43 | f63 | f32): None = conv exata FP32; senão, o mesmo packing com
    # essa variante -- o braço de blocos mistos phase_14_winograd_f63_firsthalf_f23rest_pack (2026-11-29). Com wino_on=all,
    # as convs elegíveis do outro kernel: f32 nas 2x2 de uma rede 3x3/2x2 alternada (phase_14_winograd_f23f32_pack, 2026-12-16).
    rest_variant: Optional[str] = None
    # O `su` (shift de U) além do netlist / analítico (qat_wino.make_wino_conv, 2026-12-01): None = o de sempre |
    # layer_cal (por camada, da faixa observada de U) | layer_learned (por camada, aprendido, TQT) | shared_learned (um
    # só para a rede, aprendido, sobre o sv / ALIGN_BASE do netlist: exige hw_params). Braços phase_14_winograd_f63_su*_pack.
    su_mode: Optional[str] = None
    # Fold each BatchNorm fed straight by a conv into that conv's weights and bias before the conversion, as a deployed
    # network would (ml.winograd_bridge.fold_batchnorms; the accelerator adds the bias in its inverse transform). False =
    # BN stays in FP32 between the convs, every arm until 2026-12-14. Arms phase_14_winograd_*_bnfold* (PHASE14_LOG).
    fold_bn: bool = False


@dataclass
class DetSegDataConfig:
    img_size: int = 256
    voc_root: str = ""  # set at runtime, e.g. ~/.cache/torchvision/datasets/voc
    batch_size: int = 16
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42
