import math
import torch
import torch.nn as nn

from training.optimizer import create_optimizer
from training.scheduler import create_scheduler
from training.loss import GPTLoss
from training.checkpoint import save_checkpoint


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # Validate required training config values
        accumulation_steps = int(config["gradient_accumulation_steps"])
        if accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be at least 1."
            )

        epochs = int(config["epochs"])
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")

        max_grad_norm = float(config["max_grad_norm"])
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        precision = config["precision"]
        if precision not in ("fp16", "fp32"):
            raise ValueError(
                f"precision must be 'fp16' or 'fp32', got {precision!r}."
            )

        if len(self.train_loader) == 0:
            raise ValueError("Training loader is empty.")

        if len(self.val_loader) == 0:
            raise ValueError("Validation loader is empty.")

        self.accumulation_steps = accumulation_steps
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.precision = precision
        self.checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
        self.log_interval = int(config.get("log_interval", 0) or 0)
        self.save_interval = int(config.get("save_interval", 0) or 0)
        self.global_step = 0
        self.current_epoch = 0
        self.history = {"train_loss": [], "val_loss": []}

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # Loss
        self.criterion = GPTLoss()

        # Mixed precision
        self.use_amp = (
            self.device.type == "cuda"
            and self.precision == "fp16"
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.use_amp,
        )

        # Optimizer
        betas = tuple(config.get("betas", (0.9, 0.95)))
        eps = float(config.get("eps", 1e-8))
        self.optimizer = create_optimizer(
            self.model,
            learning_rate=float(config["learning_rate"]),
            betas=betas,
            eps=eps,
            weight_decay=float(config["weight_decay"]),
        )

        # Scheduler — exact match to total optimizer update steps
        self.steps_per_epoch = math.ceil(
            len(self.train_loader) / self.accumulation_steps
        )
        self.total_steps = self.steps_per_epoch * self.epochs

        self.scheduler = create_scheduler(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_ratio=float(config["warmup_ratio"]),
            max_lr=float(config["learning_rate"]),
            min_lr=float(config["min_learning_rate"]),
        )

    def _run_accumulation_group(self, group):
        """
        Compute exact token-weighted gradients for one accumulation group
        without multiplying loss by large token counts (avoids fp16 overflow).
        Returns (group_loss_sum, group_tokens, step_applied).
        """
        group_tokens = sum(targets.numel() for _, targets in group)
        if group_tokens == 0:
            raise ValueError("Accumulation group contains no tokens.")

        group_loss_sum = 0.0

        for input_ids, targets in group:
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)
            num_tokens = targets.numel()

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                logits = self.model(input_ids)
                loss = self.criterion(logits, targets)

            group_loss_sum += loss.item() * num_tokens

            # Exact token-weighted contribution in (0, 1] -> safe for fp16 GradScaler
            weighted_loss = loss * (num_tokens / group_tokens)
            self.scaler.scale(weighted_loss).backward()

        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.max_grad_norm,
        )

        old_scale = self.scaler.get_scale() if self.use_amp else 1.0
        self.scaler.step(self.optimizer)
        self.scaler.update()
        new_scale = self.scaler.get_scale() if self.use_amp else 1.0

        step_applied = (not self.use_amp) or (new_scale >= old_scale)
        if step_applied:
            self.scheduler.step()
            self.global_step += 1

        self.optimizer.zero_grad(set_to_none=True)
        return group_loss_sum, group_tokens, step_applied

    def train_epoch(self):
        self.model.train()

        total_loss = 0.0
        total_tokens = 0
        self.optimizer.zero_grad(set_to_none=True)

        group = []

        for batch in self.train_loader:
            group.append(batch)
            if len(group) == self.accumulation_steps:
                g_loss, g_tokens, step_applied = self._run_accumulation_group(group)
                total_loss += g_loss
                total_tokens += g_tokens
                self._maybe_log_and_save(g_loss / g_tokens, step_applied)
                group = []

        # Final incomplete accumulation group (if any)
        if group:
            g_loss, g_tokens, step_applied = self._run_accumulation_group(group)
            total_loss += g_loss
            total_tokens += g_tokens
            self._maybe_log_and_save(g_loss / g_tokens, step_applied)

        if total_tokens == 0:
            raise ValueError("Training loader contains no tokens.")

        return total_loss / total_tokens

    def _maybe_log_and_save(self, step_loss, step_applied):
        if not step_applied:
            return

        if self.log_interval > 0 and self.global_step % self.log_interval == 0:
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Step [{self.global_step}/{self.total_steps}] "
                f"Loss: {step_loss:.4f} "
                f"LR: {current_lr:.6f}"
            )

        if self.save_interval > 0 and self.global_step % self.save_interval == 0:
            save_checkpoint(
                path=f"{self.checkpoint_dir}/step_{self.global_step}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=self.current_epoch,
                history=self.history,
                global_step=self.global_step,
            )

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        for input_ids, targets in self.val_loader:
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp,
            ):
                logits = self.model(input_ids)
                loss = self.criterion(logits, targets)

            num_tokens = targets.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

        if total_tokens == 0:
            raise ValueError("Validation loader is empty.")

        return total_loss / total_tokens

    def fit(self, start_epoch=0, history=None, global_step=None):
        if history is None:
            history = {"train_loss": [], "val_loss": []}
        self.history = history
        if global_step is not None:
            self.global_step = global_step

        for epoch in range(start_epoch, self.epochs):
            self.current_epoch = epoch
            train_loss = self.train_epoch()
            val_loss = self.validate()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            save_checkpoint(
                path=f"{self.checkpoint_dir}/epoch_{epoch + 1}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                history=self.history,
                global_step=self.global_step,
            )

            print(
                f"Epoch [{epoch + 1}/{self.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Validation Loss: {val_loss:.4f} "
                f"Step: {self.global_step}/{self.total_steps}"
            )

        return self.history