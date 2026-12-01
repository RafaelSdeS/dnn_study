"""Knowledge distillation: Phase 8 H4's hard labels (DeiT-Tiny) and Phase 15's soft targets (2x2 / 3x3 FC students).

Subclasses only the training step, keeping Trainer's fit()/evaluate()/benchmark()
loop, checkpointing, and AMP/grad-clip/logging scaffolding untouched -- same
"subclass only the step" precedent as ml/det_seg_trainer.py's DetectionTrainer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from .trainer import Trainer


class DistillationTrainer(Trainer):
    """loss = (1 - alpha) * CE(student, label) + alpha * distillation term.

    temperature=None: hard-label distillation (Touvron et al. 2021, DeiT): the student's cross-entropy against the
    teacher's argmax -- the DeiT paper's finding that hard distillation beats soft KL for that setup (Table 4).
    temperature=T: soft targets (Hinton et al. 2015): T^2 * KL(teacher_T || student_T) on the logits divided by T.
    """

    def __init__(self, *args, teacher: nn.Module, alpha: float = 0.5, temperature: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher.eval().to(self.device)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.alpha = alpha
        self.temperature = temperature

    def _loss(self, out, target, teacher_out, criterion):
        if self.temperature is None:
            kd = criterion(out, teacher_out.argmax(dim=1))
        else:
            t = self.temperature
            kd = F.kl_div(F.log_softmax(out.float() / t, dim=1), F.log_softmax(teacher_out.float() / t, dim=1),
                          reduction="batchmean", log_target=True) * t * t
        return (1 - self.alpha) * criterion(out, target) + self.alpha * kd

    def _train_one_epoch(self, model, optimizer, scaler, criterion) -> dict:
        model.train()
        cfg = self.cfg
        total_loss = correct = total = 0
        total_norm = 0.0

        for data, target in (bar := tqdm(self.train_loader, desc="Training")):
            data, target = data.to(self.device), target.to(self.device)
            optimizer.zero_grad()

            with torch.no_grad():
                teacher_out = self.teacher(data)

            if cfg.use_amp and scaler:
                with torch.amp.autocast("cuda"):
                    out = model(data)
                    loss = self._loss(out, target, teacher_out, criterion)
                scaler.scale(loss).backward()
                if cfg.grad_clip_norm:
                    scaler.unscale_(optimizer)
                    total_norm += nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm).item()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(data)
                loss = self._loss(out, target, teacher_out, criterion)
                loss.backward()
                if cfg.grad_clip_norm:
                    total_norm += nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm).item()
                optimizer.step()

            total_loss += loss.item() * target.size(0)
            correct += out.argmax(1).eq(target).sum().item()
            total += target.size(0)
            bar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{100*correct/total:.2f}%")

        result = {"train_loss": total_loss / total, "train_acc": 100 * correct / total}
        if cfg.grad_clip_norm:
            result["grad_norm"] = total_norm / len(self.train_loader)
        return result


def demo() -> None:
    """Assert-based self-check (Task 4 validation): distillation loss is non-zero and
    the teacher's parameters never receive gradients. Not run automatically -- invoke
    directly (`python -m ml.distillation_trainer`)."""
    import tempfile

    from .config import TrainerConfig

    torch.manual_seed(0)

    class _Tiny(nn.Module):
        def __init__(self, n=4):
            super().__init__()
            self.fc = nn.Linear(8, n)

        def forward(self, x):
            return self.fc(x.flatten(1))

    student, teacher = _Tiny(), _Tiny()
    x = torch.randn(6, 8)
    y = torch.randint(0, 4, (6,))
    loader = [(x, y)]

    with tempfile.TemporaryDirectory() as tmp:
        trainer = DistillationTrainer(
            student, loader, loader,
            cfg=TrainerConfig(epochs=1, use_amp=False),
            device=torch.device("cpu"),
            save_dir=tmp, run_name="distill_demo",
            teacher=teacher, alpha=0.5,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        teacher_params_before = [p.clone() for p in teacher.parameters()]
        result = trainer._train_one_epoch(student, optimizer, None, criterion)
        loss, acc = result["train_loss"], result["train_acc"]

        assert loss > 0, "distillation loss should be non-zero on a random init"
        for p in teacher.parameters():
            assert p.grad is None, "teacher must never receive gradients"
        for before, after in zip(teacher_params_before, teacher.parameters()):
            assert torch.equal(before, after), "teacher weights must not change"
        print(f"DistillationTrainer: OK, loss={loss:.4f} acc={acc:.1f}% teacher frozen")

        twin = _Tiny()
        twin.load_state_dict(teacher.state_dict())
        soft = DistillationTrainer(
            twin, loader, loader,
            cfg=TrainerConfig(epochs=1, use_amp=False),
            device=torch.device("cpu"),
            save_dir=tmp, run_name="distill_demo_soft",
            teacher=teacher, alpha=1.0, temperature=4.0,
        )
        assert soft._loss(twin(x), y, teacher(x), criterion).item() < 1e-6, "soft KD of a student equal to its teacher must be 0"
        assert soft._loss(student(x), y, teacher(x), criterion).item() > 0, "soft KD of a different student must be > 0"
        print("DistillationTrainer: soft targets OK (zero against itself)")


if __name__ == "__main__":
    demo()
