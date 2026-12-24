import torch
import torch.nn as nn
import math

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
        config
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.checkpoint_dir = config.get(
            "checkpoint_dir",
            "checkpoints"
        )

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)

        # Loss
        self.criterion = GPTLoss()

        # Training settings
        self.epochs = config["epochs"]
        self.max_grad_norm = config["max_grad_norm"]

        self.precision = config["precision"]

        # Mixed precision
        self.use_amp = (
            self.device.type == "cuda"
            and self.precision == "fp16"
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp
        )

        # Optimizer
        self.optimizer = create_optimizer(
            self.model,
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"]
        )

        # Scheduler
        steps_per_epoch = math.ceil(
            len(self.train_loader)
            / config["gradient_accumulation_steps"]
        )

        total_steps = steps_per_epoch * self.epochs

        self.scheduler = create_scheduler(
            self.optimizer,
            total_steps=total_steps,
            warmup_ratio=config["warmup_ratio"],
            max_lr=config["learning_rate"],
            min_lr=config["min_learning_rate"]
        )


    def train_epoch(self):

        self.model.train()

        total_loss = 0.0

        self.optimizer.zero_grad(set_to_none=True)

        accumulation_steps = self.config[
            "gradient_accumulation_steps"
        ]

        num_batches = len(self.train_loader)

        for step, (input_ids, targets) in enumerate(
            self.train_loader
        ):

            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.use_amp
            ):

                logits = self.model(input_ids)
                loss = self.criterion(logits, targets)
                current_accumulation_steps = min(
                    accumulation_steps,
                    num_batches - (step // accumulation_steps) * accumulation_steps
                )

                loss = loss / current_accumulation_steps

            self.scaler.scale(loss).backward()

            # total_loss += loss.item() * accumulation_steps
            total_loss += loss.item() * current_accumulation_steps

            is_update_step = (
                (step + 1) % accumulation_steps == 0
                or (step + 1) == num_batches
            )

            if is_update_step:

                self.scaler.unscale_(self.optimizer)

                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

                old_scale = self.scaler.get_scale()

                self.scaler.step(self.optimizer)
                self.scaler.update()

                new_scale = self.scaler.get_scale()

                if new_scale >= old_scale:
                    self.scheduler.step()

                self.optimizer.zero_grad(set_to_none=True)

        average_loss = total_loss / num_batches

        return average_loss
    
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
                enabled=self.use_amp
            ):
                logits = self.model(input_ids)
                loss = self.criterion(logits, targets)

            num_tokens = targets.numel()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

        if total_tokens == 0:
            raise ValueError("Validation loader is empty.")

        return total_loss / total_tokens


    def fit(self, start_epoch=0, history=None):
        if history is None:
            history = {"train_loss": [], "val_loss": []}

        #for epoch in range(self.epochs):
        for epoch in range(start_epoch, self.epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            save_checkpoint(
                path=f"{self.checkpoint_dir}/epoch_{epoch + 1}.pt",
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                epoch=epoch,
                history=history
            )

            print(
                f"Epoch [{epoch + 1}/{self.epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Validation Loss: {val_loss:.4f}"
            )

        return history