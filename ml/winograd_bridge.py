"""Bridge to the sibling Winograd-FPGA repo -- the only place this repo imports from it.

Division of labor for the Winograd-FPGA study (configs/experiments/budget_unico.yaml):
Winograd-FPGA owns *what* gets trained -- model geometry (models_custom_wino.py,
models_torchvision_wino.py), the §4 stride-2 conversion, and the accelerator-numeric QAT
(qat_wino.py); this repo owns *how* (Trainer, SLURM/PCAD, summaries). Building the study's
models from the sibling's own builders means a checkpoint trained here loads 1:1 into the
definition Fase 2.5 evaluates there. The native classes in models/ can't stand in for them:
same tensor shapes, different state_dict keys (checked 2026-09-11 for vgg_style,
alexnet_fire, alexnet_fire_bypass, alexnet_bottleneck, alexnet_3x3_fc).

Resolved from $WINOGRAD_FPGA_ROOT -- the sibling's scripts/avaliacao_redes locally, or on
PCAD the avaliacao_redes/ dir of the tarball Winograd-FPGA/scripts/package_avaliacao_bridge_for_pcad.sh
builds -- default ~/Documents/Winograd-FPGA/scripts/avaliacao_redes.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from .quantization import load_best_model

DEFAULT_WINOGRAD_FPGA_ROOT = Path.home() / "Documents" / "Winograd-FPGA" / "scripts" / "avaliacao_redes"


def bridge_root() -> Path:
    return Path(os.environ.get("WINOGRAD_FPGA_ROOT", DEFAULT_WINOGRAD_FPGA_ROOT)).expanduser()


def import_bridge_module(name: str):
    root = bridge_root()
    if not (root / f"{name}.py").exists():
        raise FileNotFoundError(
            f"{name}.py not found at {root} -- set WINOGRAD_FPGA_ROOT to the "
            "Winograd-FPGA repo's scripts/avaliacao_redes directory"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module(name)


def custom_model(name: str, convert: bool = True):
    """Registry ctor for models_custom_wino.<name>.

    convert=True applies convert_stride2_and_pools right after construction, so FP32
    training already fits the eligible architecture end to end (a 3x3/s2 already followed
    by a pool -- alexnet_3x3_fc's conv1, the final_* stems -- is left for the host by that
    function itself).
    convert=False is for RepVGG: its 3-branch reparam needs the stride-2 branches intact,
    so it trains raw. Caveat (checked 2026-09-11): convert_stride2_and_pools builds a FRESH
    conv for every one it replaces, so converting after training (to_wino's reparam ->
    convert) discards the 4 stride-2 blocks' trained weights. Either those 4 convs run on
    the host, or the block needs a redesign (pool after the branch sum) before training.
    """
    def build(num_classes: int = 200):
        model = getattr(import_bridge_module("models_custom_wino"), name)(num_classes)
        if convert:
            import_bridge_module("models_torchvision_wino").convert_stride2_and_pools(model)
        return _he_init(model)
    return build


def torchvision_model(name: str):
    """Registry ctor for models_torchvision_wino.<name>_wino -- those builders already
    apply the stem/stride/pool conversions themselves."""
    def build(num_classes: int = 200):
        return _he_init(getattr(import_bridge_module("models_torchvision_wino"), f"{name}_wino")(num_classes))
    return build


def _he_init(model):
    """The study's one from-scratch init (models/baselines.py:he_init, He et al. 2015) on a net the sibling repo built:
    since 2026-11-05 (Phase 14, the one recipe) every *_fpga net starts from it, like every Phase 11 net. Last, after
    convert_stride2_and_pools, whose fresh convs would otherwise keep PyTorch's default. Loading a checkpoint
    overwrites it, so the sibling's Fase 2.5 loads the same weights as before."""
    from models.baselines import he_init

    he_init(model)
    return model


def wino_mask(n: int, mode: str) -> set[int]:
    """Indices, of n eligible convs in module order, that stay Winograd: all, every second / third one from the first
    (every2 / every3), or the first / last ceil(n/2) in a row (firsthalf / lasthalf: every2's count, chained instead of
    alternated)."""
    if mode == "firsthalf":
        return set(range((n + 1) // 2))
    if mode == "lasthalf":
        return set(range(n // 2, n))
    return set(range(0, n, {"all": 1, "every2": 2, "every3": 3}[mode]))


def wino_keep(names: list[str], wino_on: str) -> set[int]:
    """Indices of `names` (the eligible convs, module order) that stay Winograd: wino_mask's modes, or by name --
    `only:p1,p2,...` keeps the convs named p or under p (p.*), `except:p1,...` all the others. One yaml serves two nets,
    so the list may carry both nets' names; at least one must match this net's convs (a typo fails here, not silently)."""
    how, _, prefixes = wino_on.partition(":")
    if how not in ("only", "except"):
        return wino_mask(len(names), wino_on)
    hit = {i for i, n in enumerate(names) if any(n == p or n.startswith(p + ".") for p in prefixes.split(","))}
    if not hit:
        raise ValueError(f"wino_on={wino_on!r} matches none of {names}")
    return hit if how == "only" else set(range(len(names))) - hit


def to_exact(model, names) -> None:
    """Swap each named qat_wino conv back to an exact FP32 Conv2d with its weights (eligible = 3x3, stride 1, pad 1)."""
    for n in names:
        parent, _, child = n.rpartition(".")
        p = model.get_submodule(parent)  # "" -> the model itself
        w = getattr(p, child)
        c = torch.nn.Conv2d(w.weight.shape[1], w.weight.shape[0], 3, padding=1, bias=w.bias is not None)
        c.weight.data.copy_(w.weight.data)
        if w.bias is not None:
            c.bias.data.copy_(w.bias.data)
        setattr(p, child, c)


def keep_winograd(model, wino_on: str = "all") -> list[str]:
    """Keep Winograd on the qat_wino convs wino_keep picks (module order) and swap the others back to exact FP32 convs,
    the way a qat_wino model already keeps every non-eligible conv. One definition for the placement arms
    phase_14_winograd_f{43,63}_<wino_on>_pack and scripts/phase14/f63_collapse.py --wino-on. Returns the swapped names."""
    wino = [n for n, m in model.named_modules() if hasattr(m, "act_absmax")]  # duck-typed, as dump_wino_calibration
    keep = wino_keep(wino, wino_on)
    swapped = [n for i, n in enumerate(wino) if i not in keep]
    to_exact(model, swapped)
    return swapped


def bridge_provenance() -> dict[str, Any]:
    """Which Winograd-FPGA code a run used: git hash/dirty flag of the sibling's scripts/
    tree, or on PCAD (a tarball, no .git) the BRIDGE_COMMIT.json the packaging script
    writes next to avaliacao_redes/."""
    root = bridge_root()
    stamp = root.parent / "BRIDGE_COMMIT.json"
    if stamp.exists():
        return {"root": str(root), **json.loads(stamp.read_text())}
    try:
        git_hash = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        git_dirty = bool(subprocess.run(["git", "-C", str(root.parent), "status", "--porcelain", "--", "."],
                                        capture_output=True, text=True, check=True).stdout.strip())
    except Exception:
        return {"root": str(root), "git_hash": None, "git_dirty": None}
    return {"root": str(root), "git_hash": git_hash, "git_dirty": git_dirty}


def fold_batchnorms(model: torch.nn.Module, example: torch.Tensor) -> list[str]:
    """Fold every BatchNorm2d whose input is exactly a Conv2d's output into that conv (its running statistics, as a
    deployed network does), in place; the BN becomes Identity. The pairs come from one eval forward of `example` with
    hooks, not from module order: the registry's fuse_maps miss most of them in the nested nets (resnet18_fpga: 6 of 22).
    A BN fed by anything else (RepVGG's identity branch, a BN after a pool or a residual add) stays. Returns the folded
    BNs' names.
    ponytail: assumes the BN is the conv output's only consumer (hooks do not see functional uses such as an add); the
    bnfold arms' nets are checked output for output (tests/test_phase14_winograd.py::test_fold_bn_keeps_fp32_outputs),
    a new net needs that check too."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    mods = dict(model.named_modules())
    out_of, pairs, hooks = {}, [], []  # out_of keeps each conv output alive, so no later tensor can reuse its id
    for name, m in mods.items():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(lambda _m, _i, o, n=name: out_of.__setitem__(id(o), (n, o))))
        elif isinstance(m, torch.nn.BatchNorm2d):
            hooks.append(m.register_forward_hook(
                lambda _m, i, _o, n=name: pairs.append((out_of.get(id(i[0]), (None,))[0], n))))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(example)
    finally:
        for h in hooks:
            h.remove()
    folded, convs = [], set()
    for conv, bn in pairs:
        if conv is None or bn in folded or conv in convs:  # not fed by a conv / a BN called twice / a conv feeding two BNs
            continue
        convs.add(conv)
        for path, new in ((conv, fuse_conv_bn_eval(mods[conv], mods[bn])), (bn, torch.nn.Identity())):
            parent, _, attr = path.rpartition(".")
            setattr(model.get_submodule(parent), attr, new)
        folded.append(bn)
    model.train(was_training)
    return folded


# Output side m of each 3x3 line's tile: an F(m,3) engine skips a conv whose output side is under m
TILE_OUT = {"f23": 2, "f43": 4, "f63": 6}


def small_map_convs(model: torch.nn.Module, m: int, side: int = 64) -> list[str]:
    """The Winograd-eligible 3x3 convs (stride 1, groups 1, dilation 1) whose output side is under m at `side` px: the ones an
    F(m,3) engine leaves out (results/phase_14_winograd_numerics/gate64 drops exactly these at 64 px, f43v3 and f63c;
    tests/test_phase14_winograd.py::test_cover_skips_what_the_engine_skips). One eval forward of a zero image, hooks only."""
    sides, hooks = {}, []
    for name, c in model.named_modules():
        if (isinstance(c, torch.nn.Conv2d) and c.kernel_size == (3, 3) and c.stride == (1, 1) and c.groups == 1
                and c.dilation == (1, 1)):
            hooks.append(c.register_forward_hook(lambda _m, _i, o, n=name: sides.__setitem__(n, o.shape[-1])))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, side, side, device=next(model.parameters()).device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return [n for n, s in sides.items() if s < m]


def load_qat_wino_model(model_name: str, spec: dict[str, Any], checkpoints_dir: Path, device,
                        cfg=None):
    """FP32 best checkpoint -> qat_wino.convert() in place.

    A fresh instance built this way every time (rather than caching) so its
    state_dict keys always match a qat_wino checkpoint saved from a model
    built the same way -- convert() adds buffers (act_absmax, post_shift,
    sat_frac, BT/AT/G) that a plain ctor() instance doesn't have.

    `cfg` is a QATWinoConfig and says WHICH accelerator line to train against
    (`variant`) and whether it packs 2 multiplications per DSP (`pack`). Until
    2026-09-18 this called `convert(model)` bare, which pinned F(4,3) without
    packing -- that is why every accuracy number in the study so far is that one
    combination. `cfg=None` keeps that old behaviour, so a caller that has not
    been updated reproduces the old runs instead of silently changing numerics.
    """
    qat_wino = import_bridge_module("qat_wino")
    model = load_best_model(model_name, spec["ctor"], checkpoints_dir, device, eval_mode=False)
    if getattr(cfg, "fold_bn", False):
        # ponytail: a 64-px probe, Phase 14's only size; pass the input size here when another resolution folds
        folded = fold_batchnorms(model, torch.zeros(1, 3, 64, 64, device=next(model.parameters()).device))
        logging.getLogger(f"pcad_runner.{model_name}").info("folded %d BatchNorm(s) into their convs: %s",
                                                            len(folded), folded)
    wino_on = getattr(cfg, "wino_on", "all")
    if wino_on == "cover":
        # the engine's own 64-px coverage (phase_14_winograd_f{43c,63c}_cover_pack, PHASE14_LOG 2026-12-16): the tile only
        # on the convs whose output side reaches m, the others exact; read on the plain convs, before convert()
        small = small_map_convs(model, TILE_OUT[cfg.variant])
        if not small:
            raise ValueError(f"{model_name}: wino_on=cover leaves every conv on {cfg.variant}: the base arm is this run")
        wino_on = "except:" + ",".join(small)
    kw: dict[str, Any] = {}
    if cfg is not None:
        kw["variant"] = cfg.variant
        # `pack` default no convert() e' True (o hardware empacota); aqui o valor
        # e' SEMPRE explicito, para que o que roda seja o que o YAML declara.
        kw["pack"] = bool(cfg.pack)
        if cfg.pack:
            kw.update(u_w=cfg.u_w, v_w=cfg.v_w, k_dsp=cfg.k_dsp)
        if getattr(cfg, "hw_params", None):
            kw["hw_params"] = cfg.hw_params   # escalas do netlist, nao as da camada
        su_mode = getattr(cfg, "su_mode", None)
        if su_mode:
            # per layer = a scale no netlist has (its SU_FLAT is a synthesis generic): never on top of one; shared = the
            # one a netlist could take, on that netlist's sv / ALIGN_BASE
            if (su_mode == "shared_learned") != bool(kw.get("hw_params")):
                raise ValueError(f"su_mode={su_mode!r} with hw_params={kw.get('hw_params')!r}: shared_learned needs "
                                 "hw_params, layer_* must not have it")
            kw["su_mode"] = su_mode
    else:
        kw["pack"] = False
    # Logger NOMEADO, igual ao resto deste arquivo: `logging.info` no logger raiz
    # e' filtrado pela configuracao do runner e a linha some. E ela nao e'
    # decorativa — e' o unico registro, no log da corrida, de CONTRA QUAL
    # hardware aquele treino foi feito.
    logging.getLogger(f"pcad_runner.{model_name}").info(
        "qat_wino.convert(%s)", ", ".join(f"{k}={v!r}" for k, v in kw.items()))
    trocadas = qat_wino.convert(model, **kw)
    ks = 2 if kw.get("variant") == "f32" else 3  # F(3,2), the F(2,3) engine's 2x2 mode, takes the 2x2 convs
    if not trocadas:
        raise RuntimeError(f"{model_name}: qat_wino.convert() found no eligible {ks}x{ks} conv to replace")
    # Safety net for the class of bug this stage almost shipped with: convert()
    # silently SKIPS any 3x3 conv with stride/groups/dilation != 1 (see its own
    # "nao elegivel: converta antes (SS4)" comment) rather than erroring. A model
    # registered without custom_model(convert=True) would train qat_wino fine with
    # that layer silently left un-Winograd'd -- no exception, just a wrong number.
    ineligible = [n for n, m in model.named_modules()
                  if isinstance(m, torch.nn.Conv2d) and m.kernel_size[0] == ks
                  and (m.stride[0] != 1 or m.groups != 1 or m.dilation[0] != 1)]
    if ineligible:
        logging.getLogger(f"pcad_runner.{model_name}").warning(
            f"%s: %d {ks}x{ks} conv(s) left un-Winograd'd by qat_wino.convert() "
            "(stride/groups/dilation not eligible): %s -- expected for host-bound s2+pool "
            "convs (alexnet_3x3_fc's conv1, the final_* stems) and raw RepVGG's stride-2 "
            "blocks; anything else needs ml.winograd_bridge.custom_model(convert=True)",
            model_name, len(ineligible), ineligible)
    logging.getLogger(f"pcad_runner.{model_name}").info(
        "qat_wino converted %d conv layer(s): %s", len(trocadas), trocadas)
    exatas = None
    if wino_on != "all":
        exatas = keep_winograd(model, wino_on)
        logging.getLogger(f"pcad_runner.{model_name}").info(
            "wino_on=%s: %d conv(s) back to exact FP32: %s", wino_on, len(exatas), exatas)
    rest = getattr(cfg, "rest_variant", None)
    if rest:
        # convert() replaces only plain nn.Conv2d (its Winograd module is an nn.Module), so a second call with the
        # other variant takes exactly the convs keep_winograd just sent back: the mixed-tile arm, same packing. With
        # wino_on=all it takes the eligible convs of the other kernel size (convert picks by the variant's kernel): F(3,2)
        # on the 2x2 convs of a net alternating 3x3 and 2x2 (phase_14_winograd_f23f32_pack, 2026-12-16; none on a 3x3 net).
        if kw.get("hw_params"):
            raise ValueError("rest_variant with hw_params: the netlist's scales belong to one variant")
        mistas = qat_wino.convert(model, **{**kw, "variant": rest})
        if exatas is not None and sorted(mistas) != sorted(exatas):
            raise RuntimeError(f"{model_name}: rest_variant={rest} converted {mistas}, not the exact convs {exatas}")
        logging.getLogger(f"pcad_runner.{model_name}").info(
            "rest_variant=%s: %d conv(s) now %s: %s", rest, len(mistas), rest, mistas)
    return model.to(device)


def dump_wino_calibration(model) -> dict[str, Any]:
    """Per-layer act_absmax/post_shift/sat_frac -- the §5.1 calibration fields
    the plan calls irrecoverable without a re-eval. Duck-typed (not isinstance)
    because qat_wino.make_wino_conv() builds its conv class inside a closure.
    """
    calib: dict[str, Any] = {}
    for name, m in model.named_modules():
        if hasattr(m, "act_absmax") and hasattr(m, "post_shift") and hasattr(m, "sat_frac"):
            calib[name or "root"] = {
                "act_absmax": float(m.act_absmax.item()),
                "post_shift": int(round(float(m.post_shift.item()))),
                "sat_frac": float(m.sat_frac.item()),
            }
            if getattr(m, "su_mode", None):  # the U shift per position it ended with (su_mode arms, 2026-12-01)
                calib[name or "root"]["su"] = m.su.int().tolist()
    return calib
