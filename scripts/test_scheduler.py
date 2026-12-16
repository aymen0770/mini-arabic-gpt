
import torch

from training.scheduler import create_scheduler


def test_scheduler():

    print("Testing Learning Rate Scheduler...\n")

    # Configuration
    total_steps = 1000
    max_lr = 3e-4
    min_lr = 3e-5
    warmup_ratio = 0.05

    # Dummy parameter and optimizer
    parameter = torch.nn.Parameter(torch.randn(10))

    optimizer = torch.optim.AdamW(
        [parameter],
        lr=max_lr
    )

    # Create scheduler
    scheduler = create_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_ratio=warmup_ratio,
        max_lr=max_lr,
        min_lr=min_lr
    )

    warmup_steps = int(total_steps * warmup_ratio)

    learning_rates = []

    # Simulate training updates
    for step in range(total_steps):

        learning_rates.append(
            optimizer.param_groups[0]["lr"]
        )

        # Dummy optimizer update
        optimizer.zero_grad()
        loss = parameter.square().mean()
        loss.backward()
        optimizer.step()

        scheduler.step()

    # Results
    print("Scheduler Test Results")
    print("----------------------")

    print(f"Total steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Initial LR: {learning_rates[0]:.8f}")
    print(f"Peak LR: {max(learning_rates):.8f}")
    print(f"Final LR: {learning_rates[-1]:.8f}")

    # Assertions
    assert len(learning_rates) == total_steps

    assert abs(
        learning_rates[0] - max_lr / warmup_steps
    ) < 1e-10

    assert abs(
        learning_rates[warmup_steps - 1] - max_lr
    ) < 1e-10

    assert abs(
        learning_rates[-1] - min_lr
    ) < 1e-10

    # Warmup must increase
    assert learning_rates[0] < learning_rates[1]

    assert learning_rates[warmup_steps - 1] == max_lr

    # Cosine decay must decrease
    assert learning_rates[warmup_steps] == max_lr

    assert learning_rates[warmup_steps + 1] < max_lr

    assert learning_rates[-1] < learning_rates[-2]

    print("\nAll scheduler tests passed successfully!")


if __name__ == "__main__":
    test_scheduler()
