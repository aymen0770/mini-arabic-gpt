
import time
import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    # Reset GPU memory statistics
    torch.cuda.reset_peak_memory_stats()

    # Create matrices on GPU
    a = torch.randn(2048, 2048, device=device)
    b = torch.randn(2048, 2048, device=device)

    # Warm-up
    for _ in range(3):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()

    # Measure execution time
    start = time.perf_counter()

    for _ in range(10):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print("Device:", c.device)
    print("Result shape:", c.shape)
    print("Average time:", round(elapsed / 10 * 1000, 2), "ms")

    peak_memory = torch.cuda.max_memory_allocated() / 1024**3
    print("Peak GPU memory:", round(peak_memory, 3), "GB")

    print("\nGPU test completed successfully!")


if __name__ == "__main__":
    main()
