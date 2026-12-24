import math
import time
import torch
import torch.nn as nn

from training.optimizer import create_optimizer
from training.scheduler import create_scheduler
from training.loss import GPTLoss
from training.checkpoint import save_checkpoint


def _unpack_batch(batch):
    """Support both legacy (input_ids, targets) and packed (input_ids, targets, doc_ids)."""
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        return batch[0], batch[1], None
    raise ValueError(f"Expected batch tuple of length 2 or 3, got {len(batch)}.")


def compute_perplexity(loss_value: float) -> float:
    return math.exp(min(loss_value, 50.0))


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config,
        train_generator=None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = dict(config)
        self.train_generator = train_generator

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
        if precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(
                f"precision must be 'bf16', 'fp16', or 'fp32', got {precision!r}."
            )

        if len(self.train_loader) == 0:
            raise ValueError("Training loader is empty.")

        if len(self.val_loader) == 0:
            raise ValueError("Validation loader is empty.")

        self.accumulation_steps = accumulation_steps
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.precision = precision
        self.ignore_index = int(config.get("ignore_index", -100))
        self.checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
        self.log_interval = int(config.get("log_interval", 0) or 0)
        self.save_interval = int(config.get("save_interval", 0) or 0)
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.history = {"train_loss": [], "val_loss": [], "val_ppl": []}

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # Loss
        self.criterion = GPTLoss(ignore_index=self.ignore_index)

        # Mixed precision selection (BF16 preferred on Ampere+; no GradScaler needed for BF16)
        self.amp_dtype = torch.float32
        self.use_amp = False
        self.use_scaler = False

        if self.device.type == "cuda":
            if self.precision == "bf16":
                if torch.cuda.is_bf16_supported():
                    self.use_amp = True
                    self.amp_dtype = torch.bfloat16
                    self.use_scaler = False
                else:
                    raise ValueError(
                        "Requested precision='bf16', but this GPU does not support BF16. "
                        "Use 'fp16' or 'fp32'."
                    )
            elif self.precision == "fp16":
                self.use_amp = True
                self.amp_dtype = torch.float16
                self.use_scaler = True

        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self.use_scaler,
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

        self._run_start_time = None
        self._tokens_since_start = 0
        self._steps_since_start = 0
        self._epoch_start_gen_state = None
        self._current_batch_idx = 0
        self._resume_sampler_state = None

    def get_compatibility_config(self) -> dict:
        """Return canonical config dictionary saved into checkpoints and
        checked before resuming training.
        """
        cfg = dict(self.config)
        cfg["steps_per_epoch"] = self.steps_per_epoch
        cfg["total_steps"] = self.total_steps
        cfg["epochs"] = self.epochs
        cfg["gradient_accumulation_steps"] = self.accumulation_steps
        cfg["precision"] = self.precision
        cfg["max_grad_norm"] = self.max_grad_norm
        if "batch_size" not in cfg and getattr(self.train_loader, "batch_size", None) is not None:
            cfg["batch_size"] = self.train_loader.batch_size
        return cfg

    def _run_accumulation_group(self, group):
        """
        Compute exact token-weighted gradients for one accumulation group
        counting only non-ignored target tokens (ignore_index=-100).
        Returns (group_loss_sum, group_tokens, step_applied).
        """
        batch_token_counts = [
            int((_unpack_batch(batch)[1] != self.ignore_index).sum().item())
            for batch in group
        ]
        group_tokens = sum(batch_token_counts)
        if group_tokens == 0:
            self.optimizer.zero_grad(set_to_none=True)
            return 0.0, 0, False

        group_loss_sum = 0.0

        for batch, num_tokens in zip(group, batch_token_counts):
            if num_tokens == 0:
                continue
            input_ids, targets, doc_ids = _unpack_batch(batch)
            input_ids = input_ids.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            if doc_ids is not None:
                doc_ids = doc_ids.to(self.device, non_blocking=True)

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits = self.model(input_ids, doc_ids=doc_ids)
                loss = self.criterion(logits, targets)

            group_loss_sum += float(loss.item()) * num_tokens

            # Exact token-weighted contribution in (0, 1] -> safe for fp16 GradScaler
            weighted_loss = loss * (num_tokens / group_tokens)
            self.scaler.scale(weighted_loss).backward()

        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.max_grad_norm,
        )

        old_scale = self.scaler.get_scale() if self.use_scaler else 1.0
        self.scaler.step(self.optimizer)
        self.scaler.update()
        new_scale = self.scaler.get_scale() if self.use_scaler else 1.0

        step_applied = (not self.use_scaler) or (new_scale >= old_scale)
        if step_applied:
            self.scheduler.step()
            self.global_step += 1

        self.optimizer.zero_grad(set_to_none=True)
        return group_loss_sum, group_tokens, step_applied

    def _restore_generator_state(self, state):
        if self.train_generator is None or state is None:
            return
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.uint8)
        self.train_generator.set_state(state.cpu())

    def _capture_generator_state(self):
        if self.train_generator is None:
            return None
        return self.train_generator.get_state().cpu().clone()

    def train_epoch(self, start_batch_idx: int = 0):
        self.model.train()

        total_loss = 0.0
        total_tokens = 0
        self.optimizer.zero_grad(set_to_none=True)

        if self._run_start_time is None:
            self._run_start_time = time.perf_counter()

        # If resuming mid-epoch, restore the generator state from the start of
        # this epoch so iter(self.train_loader) yields the exact same batch order.
        if start_batch_idx > 0 and self._resume_sampler_state is not None:
            epoch_gen = self._resume_sampler_state.get("epoch_start_generator_state")
            self._restore_generator_state(epoch_gen)
            self._epoch_start_gen_state = epoch_gen
            self._resume_sampler_state = None
        else:
            if self._resume_sampler_state is not None:
                next_gen = self._resume_sampler_state.get("next_generator_state")
                self._restore_generator_state(next_gen)
                self._resume_sampler_state = None
            self._epoch_start_gen_state = self._capture_generator_state()

        self._current_batch_idx = 0
        group = []

        for batch_idx, batch in enumerate(self.train_loader):
            if batch_idx < start_batch_idx:
                self._current_batch_idx = batch_idx + 1
                continue

            self._current_batch_idx = batch_idx + 1
            group.append(batch)
            if len(group) == self.accumulation_steps:
                g_loss, g_tokens, step_applied = self._run_accumulation_group(group)
                total_loss += g_loss
                total_tokens += g_tokens
                self._tokens_since_start += g_tokens
                if step_applied:
                    self._steps_since_start += 1
                    self._maybe_log_and_save(g_loss / g_tokens, step_applied)
                group = []

        # Final incomplete accumulation group (if any)
        if group:
            g_loss, g_tokens, step_applied = self._run_accumulation_group(group)
            total_loss += g_loss
            total_tokens += g_tokens
            self._tokens_since_start += g_tokens
            if step_applied:
                self._steps_since_start += 1
                self._maybe_log_and_save(g_loss / g_tokens, step_applied)

        if total_tokens == 0:
            if start_batch_idx > 0:
                return 0.0
            raise ValueError("Training loader contains no valid (non-ignored) tokens.")

        return total_loss / total_tokens

    def _save_state(self, filename: str, epoch_completed: bool = True):
        if epoch_completed:
            sampler_state = {
                "next_generator_state": self._capture_generator_state(),
            }
            saved_batch_idx = 0
        else:
            sampler_state = {
                "epoch_start_generator_state": self._epoch_start_gen_state,
            }
            saved_batch_idx = self._current_batch_idx

        save_checkpoint(
            path=f"{self.checkpoint_dir}/{filename}",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=self.current_epoch,
            history=self.history,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            config=self.get_compatibility_config(),
            batch_idx=saved_batch_idx,
            epoch_completed=epoch_completed,
            sampler_state=sampler_state,
        )

    def _maybe_log_and_save(self, step_loss, step_applied):
        if not step_applied:
            return

        if self.log_interval > 0 and self.global_step % self.log_interval == 0:
            current_lr = self.optimizer.param_groups[0]["lr"]
            elapsed = max(time.perf_counter() - self._run_start_time, 1e-6)
            tok_per_s = self._tokens_since_start / elapsed
            step_per_s = self._steps_since_start / elapsed
            remaining_steps = max(self.total_steps - self.global_step, 0)
            eta_s = remaining_steps / step_per_s if step_per_s > 0 else 0.0
            mem_str = ""
            if self.device.type == "cuda":
                alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
                mem_str = f" VRAM: {alloc_mb:.0f}MB"
            print(
                f"Step [{self.global_step}/{self.total_steps}] "
                f"Loss: {step_loss:.4f} "
                f"LR: {current_lr:.6f} "
                f"Tok/s: {tok_per_s:,.0f} "
                f"Step/s: {step_per_s:.2f} "
                f"ETA: {eta_s/60:.1f}m{mem_str}"
            )

        if self.save_interval > 0 and self.global_step % self.save_interval == 0:
            is_epoch_end = self._current_batch_idx >= len(self.train_loader)
            self._save_state(f"step_{self.global_step}.pt", epoch_completed=is_epoch_end)
            self._save_state("latest.pt", epoch_completed=is_epoch_end)

    @torch.no_grad()
    def validate(self):
        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        try:
            for batch in self.val_loader:
                input_ids, targets, doc_ids = _unpack_batch(batch)
                num_tokens = int((targets != self.ignore_index).sum().item())
                if num_tokens == 0:
                    continue

                input_ids = input_ids.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                if doc_ids is not None:
                    doc_ids = doc_ids.to(self.device, non_blocking=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    logits = self.model(input_ids, doc_ids=doc_ids)
                    loss = self.criterion(logits, targets)

                total_loss += float(loss.item()) * num_tokens
                total_tokens += num_tokens
        finally:
            if was_training:
                self.model.train()

        if total_tokens == 0:
            raise ValueError("Validation loader contains no valid (non-ignored) tokens.")

        return total_loss / total_tokens

    def fit(
        self,
        start_epoch=0,
        history=None,
        global_step=None,
        best_val_loss=None,
        start_batch_idx=0,
        sampler_state=None,
    ):
        if history is None:
            history = {"train_loss": [], "val_loss": [], "val_ppl": []}
        history.setdefault("val_ppl", [])
        self.history = history
        if global_step is not None:
            self.global_step = global_step
        if best_val_loss is not None:
            self.best_val_loss = best_val_loss
        if sampler_state is not None:
            self._resume_sampler_state = sampler_state

        self._run_start_time = time.perf_counter()
        self._tokens_since_start = 0
        self._steps_since_start = 0

        for epoch in range(start_epoch, self.epochs):
            self.current_epoch = epoch
            batch_offset = start_batch_idx if epoch == start_epoch else 0
            train_loss = self.train_epoch(start_batch_idx=batch_offset)
            val_loss = self.validate()
            val_ppl = compute_perplexity(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_ppl"].append(val_ppl)

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            self._save_state(f"epoch_{epoch + 1}.pt", epoch_completed=True)
            self._save_state("latest.pt", epoch_completed=True)

            if is_best:
                self._save_state("best.pt", epoch_completed=True)

            print(
                f"Epoch [{epoch + 1}/{self.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Val Loss: {val_loss:.4f} "
                f"Val PPL: {val_ppl:.2f} "
                f"Best Val: {self.best_val_loss:.4f} "
                f"Step: {self.global_step}/{self.total_steps}"
            )

        return self.history