"""Every YAML under configs/{experiments,runtime,slurm} must load into its dataclass cleanly.

Catches config drift (typo'd keys, missing fields) before it reaches a Slurm job.
"""
import re
from pathlib import Path

import yaml

from configs.loader import load_config
from scripts.train import _build_data_config, _build_qat_config, _build_trainer_config

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"


def _experiment_names():
    return sorted(p.stem for p in (CONFIGS_DIR / "experiments").glob("*.yaml"))


def _runtime_names():
    return sorted(p.stem for p in (CONFIGS_DIR / "runtime").glob("*.yaml"))


def _slurm_names():
    return sorted(p.stem for p in (CONFIGS_DIR / "slurm").glob("*.yaml"))


def test_every_experiment_config_resolves_into_dataclasses():
    base_data = load_config("data.yaml")
    base_training = load_config("training.yaml")
    base_qat = load_config("qat.yaml")

    for name in _experiment_names():
        experiment_cfg = load_config(f"experiments/{name}.yaml")
        if "models" not in experiment_cfg:
            continue  # Phase 7 configs (scripts/train_det_seg.py) use a per-model schema, not this one
        data_cfg = _build_data_config(base_data, experiment_cfg)
        trainer_cfg = _build_trainer_config(base_training, experiment_cfg)
        qat_cfg = _build_qat_config(base_qat, experiment_cfg)

        assert data_cfg.batch_size > 0, name
        assert trainer_cfg.epochs > 0, name
        assert qat_cfg.epochs > 0, name
        assert experiment_cfg.get("models"), f"{name} has no models"
        assert experiment_cfg.get("stages"), f"{name} has no stages"


def test_experiment_name_matches_filename_stem():
    """scripts/train.py:251 uses experiment_cfg["name"] (not the --experiment filename) to build
    outputs/<runtime>/<name>/ -- a config whose declared name drifts from its own filename silently
    forks the run tree (e.g. name: phase8 inside phase_8_efficient_vit.yaml wrote to outputs/*/phase8/).
    """
    stems = set(_experiment_names())
    for name in stems:
        experiment_cfg = load_config(f"experiments/{name}.yaml")
        if "models" not in experiment_cfg:
            continue  # Phase 7 configs use a per-model schema with no top-level `name`
        declared = experiment_cfg.get("name")
        # None falls back to "experiment" in scripts/train.py; a match to this file's own
        # stem or another real experiment's stem (a resume config sharing its parent's
        # output dir, e.g. large_scale_fire_residual_resume.yaml -> name: large_scale) is fine.
        assert declared is None or declared == name or declared in stems, (
            f"{name}.yaml declares name={declared!r}, which is neither its own filename "
            f"nor an existing experiment -- this becomes outputs/<runtime>/{declared}/, "
            f"silently diverging from the config file name"
        )


def test_large_scale_experiment_has_the_expected_budgets():
    experiment_cfg = load_config("experiments/large_scale.yaml")
    assert experiment_cfg["training"]["epochs"] == 1000
    assert experiment_cfg["training"]["early_stopping_patience"] == 50
    assert experiment_cfg["qat"]["epochs"] == 100
    assert len(experiment_cfg["models"]) == 12


def test_extends_merges_parent_and_child_fields():
    """configs/loader.py's `extends:` resolution: parent loads first, child's dict-valued
    keys merge field-by-field on top (not a wholesale block replace) and win on conflicts.
    """
    child = load_config("experiments/phase_8_efficient_vit.yaml")
    parent = load_config("experiments/_protocols/phase_8_vit.yaml")

    # fields only in the parent protocol survive into the child
    assert child["training"]["lr"] == parent["training"]["lr"]
    assert child["qat"]["epochs"] == parent["qat"]["epochs"]
    # a field the child adds on top of the parent block is present, not overwritten away
    assert child["training"]["reset_scheduler_on_resume"] is True
    # "extends" itself never leaks into the resolved config
    assert "extends" not in child


def test_every_phase_11_experiment_shares_the_protocol_exactly():
    """Every Phase 11 run (the report's single protocol) is only comparable to the others if nothing but
    name/models/seed differs: epochs, early stopping, QAT budget, lr policy, stages. Globbed, so a new
    phase_11_*.yaml can't drift without failing here."""
    reference = load_config("experiments/phase_11_kernel_head_bn.yaml")
    for key in ("name", "models", "seed"):
        reference.pop(key, None)
    # AlexNet's optimizer (Krizhevsky et al. 2012), cosine to 0, 500 ep; QAT per Wu et al. 2020 App. A.2, BN intact
    # (never frozen; Wu 2020, Nagel et al. 2021 Sec. 4.2), EMA ranges throughout (Jacob et al. 2018)
    assert reference["training"] == {"epochs": 500, "early_stopping_patience": None, "optimizer": "sgd", "momentum": 0.9,
                                     "lr": 0.01, "weight_decay": 5e-4}
    assert reference["data"] == {"batch_size": 128, "train_aug": "crop_flip_autoaug"}
    assert reference["qat"] == {"epochs": 50, "lr": 1e-4, "eta_min": 1e-6, "weight_decay": 5e-4, "freeze_bn_epoch": None,
                                "disable_observer_epoch": None}
    assert reference["uniform_hparams"] is True
    assert reference["stages"] == ["fp32", "qat", "int8"]

    # Phase 13 (the hybrids), Phase 17 (width scaling) and Phase 18 (kernel order), extra studies outside Phase 11, train on exactly this protocol too
    names = [n for n in _experiment_names() if n.startswith(("phase_11_", "phase_13_", "phase_17_", "phase_18_"))]
    assert len(names) >= 8, names  # the 8 files of the minimal design (2026-10-04)
    for name in names:
        cfg = load_config(f"experiments/{name}.yaml")
        seed = cfg.pop("seed")
        assert seed == (int(name.rsplit("_seed", 1)[1]) if "_seed" in name else 42), name  # replicates: <exp>_seed<N>
        cfg.pop("name"), cfg.pop("models")
        if name == "phase_11_input224":  # the input-size block's one deliberate difference: the images enlarged to 224
            assert cfg["data"].pop("upscale_to") == 224
        assert cfg == reference, f"{name} differs from the Phase 11 protocol: {cfg} vs {reference}"


def test_phase_14_runs_the_phase_11_recipe_on_the_winograd_numerics():
    """Phase 14 (the Winograd-FPGA numerics on the one recipe, 2026-11-05) differs from the Phase 11 protocol only where
    it says so: the FP32 file trains the fp32 stage alone; each arm runs only qat_wino -- the recipe's QAT against its
    own accelerator line -- on the FP32 file's nets plus two Phase 11 cells whose FP32 it reuses."""
    reference = load_config("experiments/phase_11_kernel_head_bn.yaml")
    for key in ("name", "models", "seed", "stages"):
        reference.pop(key)
    fp32 = load_config("experiments/phase_14_winograd_fp32.yaml")
    assert (fp32.pop("name"), fp32.pop("seed"), fp32.pop("stages")) == ("phase_14_winograd_fp32", 42, ["fp32"])
    nets = fp32.pop("models")
    assert fp32 == reference
    phase_11_nets = {m for n in _experiment_names() if n.startswith("phase_11_") and "_seed" not in n
                     for m in load_config(f"experiments/{n}.yaml")["models"]}
    names = [n for n in _experiment_names() if n.startswith("phase_14_")]
    # seed replicates (2026-11-30, PHASE14_LOG): their base file with another seed (it also moves the 90/10 split) on some
    # of its nets, nothing else changed; an arm's nets have their FP32 at the same seed
    for name in [n for n in names if "_seed" in n]:
        base_name, seed = name.rsplit("_seed", 1)
        base, rep = (load_config(f"experiments/{x}.yaml") for x in (base_name, name))
        assert (rep.pop("name"), rep.pop("seed")) == (name, int(seed))
        models = rep.pop("models")
        assert set(models) <= set(base.pop("models")), name
        if base_name != "phase_14_winograd_fp32":  # Phase 14's own FP32 or, wave 4 (2026-12-16), the Phase 11 / 13 cell's
            fp32_nets = {m for x in ("phase_14_winograd_fp32", "phase_11_kernel_head_bn", "phase_13_hybrids")
                         for m in load_config(f"experiments/{x}_seed{seed}.yaml")["models"]}
            assert set(models) <= fp32_nets, name
        base.pop("name"), base.pop("seed")
        assert rep == base, name
        names.remove(name)
    arms = [n for n in names if n != "phase_14_winograd_fp32"]
    # the INT8 baseline (2026-12-13): the f23 arm without packing, nothing else changed
    base, nopack = (load_config(f"experiments/phase_14_winograd_{x}.yaml") for x in ("f23_pack", "f23_nopack"))
    assert nopack.pop("name") == "phase_14_winograd_f23_nopack" and nopack["qat_wino"].pop("pack") is False
    assert {k: x for k, x in base.items() if k != "name"} == nopack | {"qat_wino": {**nopack["qat_wino"], "pack": True}}
    arms.remove("phase_14_winograd_f23_nopack")
    # wave 3 (2026-12-14, PHASE14_LOG): BN folded into the convs (fold_bn) on the base arm's nets that have BN; F(3,2), the
    # F(2,3) engine's 2x2 mode, on four 2x2 nets (FP32 from Phase 11 / 13), packed as f23_pack and not
    no_bn = {"alexnet_3x3_fc_fpga", "alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn"}
    for b, a in (("f23_pack", "f23_bnfold_pack"), ("f43c_pack", "f43c_bnfold_pack"), ("f63c_pack", "f63c_bnfold_pack"),
                 ("f23_nopack", "f23_nopack_bnfold")):
        base, arm = (load_config(f"experiments/phase_14_winograd_{x}.yaml") for x in (b, a))
        assert arm.pop("name") == f"phase_14_winograd_{a}" and arm["qat_wino"].pop("fold_bn") is True
        assert arm.pop("models") == [m for m in base.pop("models") if m not in no_bn], a
        base.pop("name")
        assert base == arm, a
        arms.remove(f"phase_14_winograd_{a}")
    two = ["alexnet_k2x2_stride2_2pool2x2_map8_fcdrop_bn", "alexnet_k2x2_stride2_2pool2x2_map8_gap_bn",
           "alexnet_k2x2stacked_stride1_2pool2x2_map16_gap_bn", "alexnet_k2x2residual_stride1_2pool2x2_map16_gap_bn"]
    assert set(two[:2]) <= set(load_config("experiments/phase_11_kernel_head_bn.yaml")["models"])
    assert set(two[2:]) <= set(load_config("experiments/phase_13_hybrids.yaml")["models"])
    base = {k: x for k, x in load_config("experiments/phase_14_winograd_f23_pack.yaml").items() if k not in ("name", "models")}
    for pack in (True, False):
        a = f"phase_14_winograd_f32_{'pack' if pack else 'nopack'}"
        arm = load_config(f"experiments/{a}.yaml")
        assert arm.pop("name") == a and arm.pop("models") == two
        assert arm["qat_wino"].pop("variant") == "f32" and arm["qat_wino"].pop("pack") is pack
        assert base == arm | {"qat_wino": {**arm["qat_wino"], "variant": "f23", "pack": True}}, a
        arms.remove(a)
    # 2026-12-16 (PHASE14_LOG): F(2,3) on the 3x3 convs and F(3,2) on the 2x2 ones of the alternating 3-2 AlexNets, and their
    # all-3x3 twins; FP32 phase_11_kernel_head_bn
    arm = load_config("experiments/phase_14_winograd_f23f32_pack.yaml")
    assert arm.pop("name") == "phase_14_winograd_f23f32_pack" and arm["qat_wino"].pop("rest_variant") == "f32"
    assert set(arm.pop("models")) <= set(load_config("experiments/phase_11_kernel_head_bn.yaml")["models"])
    assert base == arm
    arms.remove("phase_14_winograd_f23f32_pack")
    # wave 4 (2026-12-16, PHASE14_LOG): the calibrated arms with the tile only where the engine runs it at 64 px (wino_on
    # cover), on base-arm nets that have a map under the tile (tests/test_phase14_winograd.py checks which convs)
    for v in ("f43c", "f63c"):
        base, arm = (load_config(f"experiments/phase_14_winograd_{x}_pack.yaml") for x in (v, f"{v}_cover"))
        assert arm.pop("name") == f"phase_14_winograd_{v}_cover_pack" and arm["qat_wino"].pop("wino_on") == "cover"
        assert set(arm.pop("models")) < set(base.pop("models")), v
        base.pop("name")
        assert base == arm, v
        arms.remove(f"phase_14_winograd_{v}_cover_pack")
    assert arms == [f"phase_14_winograd_f{v}_pack" for v in (
        "23_k3x3stacked", 23, "43_firsthalf", "43_lasthalf", 43, "43c_k3x3stacked", "43c", "63_every2", "63_every3", "63_firsthalf_f23rest", "63_firsthalf",
        "63_lasthalf", "63_laststage", "63_notlaststage", 63, "63_ranked_f23rest", "63_ranked", "63_sucal", "63_sulearned",
        "63_sushared", "63c_firsthalf", "63c_k3x3stacked", "63c_lasthalf", "63c")]
    # the placement arms (2026-11-24 on, PHASE14_LOG): their base arm with Winograd on some eligible convs only (wino_on),
    # the others exact (or F(2,3): rest_variant), on the two nets that collapse
    from scripts.phase14.winograd_numerics import RANKED

    last = "layer4,features.28,features.31"
    placement = {"f63_every2": ("f63", "every2", {}), "f63_every3": ("f63", "every3", {}),
                 "f63_firsthalf": ("f63", "firsthalf", {}), "f63_lasthalf": ("f63", "lasthalf", {}),
                 "f63_laststage": ("f63", f"only:{last}", {}), "f63_notlaststage": ("f63", f"except:{last}", {}),
                 "f63_firsthalf_f23rest": ("f63", "firsthalf", {"rest_variant": "f23"}),
                 "f43_firsthalf": ("f43", "firsthalf", {}), "f43_lasthalf": ("f43", "lasthalf", {}),
                 # 2026-12-01: the half with the least F(6,3) error alone (tests/test_phase14_winograd.py checks the list)
                 "f63_ranked": ("f63", f"only:{RANKED}", {}),
                 "f63_ranked_f23rest": ("f63", f"only:{RANKED}", {"rest_variant": "f23"}),
                 # 2026-12-13: the halves with the netlist's calibrated scales (base f63c)
                 "f63c_firsthalf": ("f63c", "firsthalf", {}), "f63c_lasthalf": ("f63c", "lasthalf", {})}
    for a, (b, mode, extra) in placement.items():
        base, arm = (load_config(f"experiments/phase_14_winograd_{x}_pack.yaml") for x in (b, a))
        assert arm.pop("name") == f"phase_14_winograd_{a}_pack"
        assert arm["qat_wino"].pop("wino_on") == mode
        assert {k: arm["qat_wino"].pop(k) for k in extra} == extra
        assert arm.pop("models") == ["resnet18_fpga", "vgg13_fpga"]
        assert {k: x for k, x in base.items() if k not in ("name", "models")} == arm
        arms.remove(f"phase_14_winograd_{a}_pack")
    # the calibrated arms (f63c 2026-11-11, f43c 2026-11-16): their base arm with the netlist's calibrated scales on the
    # same nets, nothing else changed
    for v, hw in (("f43", "f43v3"), ("f63", "f63c")):
        base, calibrated = (load_config(f"experiments/phase_14_winograd_{a}_pack.yaml") for a in (v, f"{v}c"))
        assert calibrated.pop("name") == f"phase_14_winograd_{v}c_pack"
        assert calibrated["qat_wino"].pop("hw_params") == hw
        assert {k: x for k, x in base.items() if k != "name"} == calibrated
        arms.remove(f"phase_14_winograd_{v}c_pack")
    # Phase 13's best plain 3x3 net (2026-12-11, PHASE14_LOG): its base arm on that one net, whose FP32 is phase_13_hybrids'
    hybrid = "alexnet_k3x3stacked_stride1_2pool2x2_map16_gap_bn"
    assert hybrid in load_config("experiments/phase_13_hybrids.yaml")["models"]
    for v in ("f23", "f43c", "f63c"):
        base, arm = (load_config(f"experiments/phase_14_winograd_{x}_pack.yaml") for x in (v, f"{v}_k3x3stacked"))
        assert arm.pop("name") == f"phase_14_winograd_{v}_k3x3stacked_pack"
        assert arm.pop("models") == [hybrid]
        assert {k: x for k, x in base.items() if k not in ("name", "models")} == arm
        arms.remove(f"phase_14_winograd_{v}_k3x3stacked_pack")
    # the su arms (2026-12-01): f63 (per-layer su) or f63c (one su over the netlist's sv) with su_mode, on the two nets
    for slug, (b, mode) in {"sucal": ("f63", "layer_cal"), "sulearned": ("f63", "layer_learned"),
                            "sushared": ("f63c", "shared_learned")}.items():
        base, arm = (load_config(f"experiments/phase_14_winograd_{x}_pack.yaml") for x in (b, f"f63_{slug}"))
        assert arm.pop("name") == f"phase_14_winograd_f63_{slug}_pack"
        assert arm["qat_wino"].pop("su_mode") == mode
        assert arm.pop("models") == ["resnet18_fpga", "vgg13_fpga"]
        assert {k: x for k, x in base.items() if k not in ("name", "models")} == arm
        arms.remove(f"phase_14_winograd_f63_{slug}_pack")
    recipe_qat = {k: reference["qat"][k] for k in ("epochs", "lr", "eta_min", "weight_decay")}
    for name in arms:
        cfg = load_config(f"experiments/{name}.yaml")
        assert (cfg.pop("name"), cfg.pop("seed"), cfg.pop("stages")) == (name, 42, ["qat_wino"])
        wino = cfg.pop("qat_wino")
        assert {k: wino.pop(k) for k in recipe_qat} == recipe_qat, name
        assert wino == {"variant": name.split("_")[3], "pack": True, "u_w": 9, "v_w": 8, "k_dsp": 2}, name
        models = cfg.pop("models")
        assert models[:len(nets)] == nets and len(models) == len(nets) + 2, name
        assert set(models[len(nets):]) <= phase_11_nets, name  # their FP32 run exists at seed 42
        assert cfg == reference, name


def test_phase_15_distills_on_the_phase_11_recipe():
    """Phase 15 (distillation, 2026-12-01, PHASE15_LOG): the Phase 11 recipe plus training.distill_* only. Both students
    learn from the 3x3 cell with their own classifier (FC + BN, or GAP + BN for soft_gap) and seed (the seed also sets the 90/10 split it trained on), a Phase 11 run."""
    reference = load_config("experiments/phase_11_kernel_head_bn.yaml")
    for key in ("name", "models", "seed"):
        reference.pop(key)
    kinds = {"soft": {"distill_alpha": 0.9, "distill_temperature": 4.0}, "hard": {"distill_alpha": 0.5},
             # 2026-12-11 (PHASE15_LOG): soft at another temperature, seed 42 only until the log's rule promotes one
             "soft_t2": {"distill_alpha": 0.9, "distill_temperature": 2.0},
             "soft_t8": {"distill_alpha": 0.9, "distill_temperature": 8.0},
             # 2026-12-13 (PHASE15_LOG): soft on the GAP + BN cells, from the 3x3 GAP + BN cell of the same seed
             "soft_gap": {"distill_alpha": 0.9, "distill_temperature": 4.0},
             # 2026-12-14 (wave 3, PHASE15_LOG): soft at alpha 0.5; soft from a teacher trained without label smoothing
             "soft_a05": {"distill_alpha": 0.5, "distill_temperature": 4.0},
             "soft_nolsteacher": {"distill_alpha": 0.9, "distill_temperature": 4.0}}
    one_seed = ("soft_a05", "soft_nolsteacher")  # T = 2 / 8 got seeds 43 / 44 on 2026-12-16 (PHASE15_LOG)
    names = [n for n in _experiment_names() if n.startswith("phase_15_")]
    # the teacher without label smoothing: the Phase 11 3x3 FC + BN cell with label smoothing 0, nothing else changed
    teacher_nols = load_config("experiments/phase_15_teacher_nols.yaml")
    assert teacher_nols.pop("name") == names.pop(names.index("phase_15_teacher_nols"))
    assert teacher_nols.pop("models") == ["alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_bn"]
    assert teacher_nols.pop("seed") == 42 and teacher_nols["training"].pop("label_smoothing") == 0.0
    assert {**teacher_nols, "training": {**reference["training"], **teacher_nols["training"]}} == reference
    assert reference["training"].get("label_smoothing", 0.1) == 0.1  # the recipe's, from training.yaml
    assert names == sorted(f"phase_15_kd_{k}{s}" for k in kinds for s in (("",) if k in one_seed else ("", "_seed43", "_seed44")))
    for name in names:
        head = "gap" if "_gap" in name else "fcdrop"
        teacher = f"alexnet_k3x3_stride2_2pool2x2_map8_{head}_bn"
        cfg = load_config(f"experiments/{name}.yaml")
        sfx = name.rsplit("_seed", 1)[1] if "_seed" in name else ""
        assert (cfg.pop("name"), cfg.pop("seed")) == (name, int(sfx) if sfx else 42)
        assert cfg.pop("models") == [f"alexnet_k2x2_stride2_2pool2x2_map8_{head}_bn", teacher]
        t_exp = ("phase_15_teacher_nols" if "nolsteacher" in name else "phase_11_kernel_head_bn") + (f"_seed{sfx}" if sfx else "")
        assert cfg["training"].pop("distill_teacher") == f"{t_exp}/{teacher}", name
        assert teacher in load_config(f"experiments/{t_exp}.yaml")["models"]
        kind = kinds[re.sub(r"^phase_15_kd_|_seed4[34]$", "", name)]
        assert {k: cfg["training"].pop(k) for k in kind} == kind, name
        assert cfg == reference, name


def test_phase_16_changes_only_the_image_size():
    """Phase 16 (resolution, 2026-12-11, PHASE16_LOG): the Phase 11 recipe on Tiny ImageNet's 200 classes rebuilt at 64 and 128
    px. The 64 px arm runs RESOLUTION_NETS as they are; the 128 px arm their _in128 twins (same ctor), with data.img_size its
    one difference. Seed replicates: another seed, nothing else."""
    from ml.model_registrations import CELL_FACTORS, MODEL_REGISTRY, RESOLUTION_NETS

    reference = load_config("experiments/phase_11_kernel_head_bn.yaml")
    for key in ("name", "models", "seed"):
        reference.pop(key)
    names = [n for n in _experiment_names() if n.startswith("phase_16_")]
    assert {n.split("_seed")[0] for n in names} == {"phase_16_resolution_in64", "phase_16_resolution_in128"}, names
    for name in names:
        cfg = load_config(f"experiments/{name}.yaml")
        assert (cfg.pop("name"), cfg.pop("seed")) == (name, int(name.rsplit("_seed", 1)[1]) if "_seed" in name else 42)
        side = int(name.split("_seed")[0].rsplit("_in", 1)[1])
        models = cfg.pop("models")
        assert len(models) == len(RESOLUTION_NETS) and all(CELL_FACTORS[m]["input_size"] == side for m in models), name
        assert [MODEL_REGISTRY[m]["ctor"] for m in models] == [MODEL_REGISTRY[b]["ctor"] for b in RESOLUTION_NETS], name
        expected = {**reference, "data": {**reference["data"], **({"img_size": side} if side != 64 else {})}}
        assert cfg == expected, f"{name}: {cfg} vs {expected}"


def test_unset_distillation_keys_keep_every_saved_run_protocol():
    """TrainerConfig's distill_* fields default to None and _protocol drops None, so a run saved before them still
    matches its own protocol (refuse_foreign_run_dir would otherwise refuse every old run dir)."""
    from dataclasses import asdict

    from ml.config import TrainerConfig
    from scripts.train import _protocol

    new = asdict(TrainerConfig())
    old = {k: v for k, v in new.items() if not k.startswith("distill_")}
    assert len(new) - len(old) == 3
    assert _protocol({"training": old}) == _protocol({"training": new})


def test_every_pretrained_phase_11_net_has_a_scratch_twin():
    """Pretraining is a contrast, never a silent default: every Phase 11 net whose ctor loads ImageNet weights (an
    explicit pretrained=True, or a class that defaults to it) runs next to its from-scratch twin -- the same name
    without "_pretrained", or <name>_scratch."""
    import inspect

    from ml import model_registrations  # noqa: F401 -- populates the registry
    from ml.registry import MODEL_REGISTRY

    def pretrained(ctor):
        p = inspect.signature(getattr(ctor, "func", ctor)).parameters.get("pretrained")
        return getattr(ctor, "keywords", {}).get("pretrained", p.default if p else False)

    models = {m for n in _experiment_names() if n.startswith("phase_11_") for m in load_config(f"experiments/{n}.yaml")["models"]}
    for m in models:
        if pretrained(MODEL_REGISTRY[m]["ctor"]):
            twin = m.removesuffix("_pretrained") if m.endswith("_pretrained") else f"{m}_scratch"
            assert twin in models and not pretrained(MODEL_REGISTRY[twin]["ctor"]), (m, twin)


def test_no_model_overrides_the_uniform_protocol():
    """uniform_hparams drops the registry's lr/weight_decay, and scripts/train.py reads no other per-model training
    key: every model trains and quantizes with the same recipe. The VGG family's QAT observer exception (live
    observers, until 2026-10-03) is gone; a registry key like it would quietly give one net different training."""
    from ml import model_registrations  # noqa: F401 -- populates the registry
    from ml.registry import MODEL_REGISTRY

    allowed = {"ctor", "fuse_map", "fuse_root_attr", "lr", "weight_decay"}
    for name, spec in MODEL_REGISTRY.items():
        assert set(spec) <= allowed, (name, set(spec) - allowed)


def test_submit_guard_checks_the_same_paths_as_run_provenance():
    """scripts/cluster.py keeps its own copy (importing ml pulls in torch on the login node) -- it must not drift
    from what capture_provenance calls code, or a submit could pass the guard and still record git_dirty."""
    from ml.runtime import CODE_PATHS
    from scripts.cluster import CODE_PATHS as SUBMIT_CODE_PATHS

    assert SUBMIT_CODE_PATHS == CODE_PATHS


def test_protocol_fragments_are_not_treated_as_experiments():
    """configs/experiments/_protocols/*.yaml are merge fragments, not runnable experiments --
    _experiment_names()'s non-recursive glob must not pick them up.
    """
    assert not any(name.startswith("_protocols") for name in _experiment_names())


def test_every_classification_experiment_extends_a_protocol_fragment():
    """The extends:/_protocols mechanism is what keeps every train.py-style run on a declared,
    shared protocol instead of a hand-copied one. Read the raw YAML -- load_config pops `extends`.
    """
    for name in _experiment_names():
        raw = yaml.safe_load((CONFIGS_DIR / "experiments" / f"{name}.yaml").read_text())
        if "models" not in raw:
            continue  # Phase 7 configs (scripts/train_det_seg.py) use a per-model schema, not this one
        parent = raw.get("extends")
        assert parent, f"{name}.yaml has no `extends:` -- inline protocol, see configs/experiments/_protocols/"
        parent_path = (CONFIGS_DIR / "experiments" / parent).with_suffix(".yaml")
        assert parent_path.is_file(), f"{name}.yaml extends {parent!r}, which does not exist"
        assert parent_path.parent.name == "_protocols", f"{name}.yaml extends {parent!r}, not a _protocols/ fragment"


def test_every_runtime_config_is_a_dict_with_a_root():
    for name in _runtime_names():
        runtime_cfg = yaml.safe_load((CONFIGS_DIR / "runtime" / f"{name}.yaml").read_text())
        assert isinstance(runtime_cfg, dict), name
        assert runtime_cfg.get("root"), name


def test_every_slurm_config_has_a_partition_and_gres():
    for name in _slurm_names():
        slurm_cfg = load_config(f"slurm/{name}.yaml")  # as scripts/cluster.py reads it: extends resolved
        assert isinstance(slurm_cfg, dict), name
        assert slurm_cfg.get("partition"), name
        assert slurm_cfg.get("gres"), name


def test_tupi_4090_slurm_config_has_requeue_and_signal():
    slurm_cfg = yaml.safe_load((CONFIGS_DIR / "slurm" / "tupi_4090.yaml").read_text())
    assert slurm_cfg["requeue"] is True
    assert slurm_cfg["signal"] == "B:USR1@900"
    assert slurm_cfg["open_mode"] == "append"
    assert slurm_cfg["time"] == "24:00:00"


# Phase 12 (robustness of the Phase 11 conclusions): the Phase 11 recipe with ONE declared difference per experiment, so a
# yaml edit cannot drift the protocol silently (lr, fine-tuning, dataset). (training/qat/data keys merge into the reference's.)
PHASE_12_OVERRIDES = {
    "phase_12_lr_half": {"training": {"lr": 0.005}},
    "phase_12_lr_double": {"training": {"lr": 0.02}},
    "phase_12_finetune_pretrained_lr1e3": {"training": {"epochs": 100, "lr": 1e-3}, "qat": {"epochs": 10, "lr": 1e-5, "eta_min": 1e-7}},
    "phase_12_finetune_pretrained_lr1e4": {"training": {"epochs": 100, "lr": 1e-4}, "qat": {"epochs": 10, "lr": 1e-6, "eta_min": 1e-8}},
    "phase_12_finetune_pretrained_in224_lr1e3": {"training": {"epochs": 100, "lr": 1e-3}, "data": {"upscale_to": 224},
                                                  "qat": {"epochs": 10, "lr": 1e-5, "eta_min": 1e-7}},
    "phase_12_finetune_pretrained_in224_lr1e4": {"training": {"epochs": 100, "lr": 1e-4}, "data": {"upscale_to": 224},
                                                  "qat": {"epochs": 10, "lr": 1e-6, "eta_min": 1e-8}},
    "phase_12_cifar100": {"data": {"img_size": 32, "num_classes": 100}},
}
# the QAT redone on a source run's FP32 with clipped activation ranges (configs/experiments/phase_12_qat_clip_*.yaml): the
# source's own overrides plus qat.act_clip_percentile, nothing else
for _pct in (99.9, 99.99):
    for _src, _base in (("families", {}), ("finetune_lr1e3", PHASE_12_OVERRIDES["phase_12_finetune_pretrained_lr1e3"]),
                        ("finetune_lr1e4", PHASE_12_OVERRIDES["phase_12_finetune_pretrained_lr1e4"])):
        PHASE_12_OVERRIDES[f"phase_12_qat_clip_p{str(_pct).replace('.', '')}_{_src}"] = {
            **_base, "qat": {**_base.get("qat", {}), "act_clip_percentile": _pct}}


def test_every_phase_12_experiment_differs_from_phase_11_only_in_its_declared_overrides():
    reference = load_config("experiments/phase_11_kernel_head_bn.yaml")
    for key in ("name", "models", "seed"):
        reference.pop(key, None)
    names = [n for n in _experiment_names() if n.startswith("phase_12_")]
    assert {n.split("_seed")[0] for n in names} == set(PHASE_12_OVERRIDES), names
    for name in names:
        cfg = load_config(f"experiments/{name}.yaml")
        assert cfg.pop("seed") == (int(name.rsplit("_seed", 1)[1]) if "_seed" in name else 42), name
        cfg.pop("name"), cfg.pop("models")
        declared = PHASE_12_OVERRIDES[name.split("_seed")[0]]
        expected = {k: ({**v, **declared.get(k, {})} if isinstance(v, dict) else v) for k, v in reference.items()}
        expected.update({k: v for k, v in declared.items() if k not in expected})
        assert cfg == expected, f"{name}: {cfg} vs {expected}"
