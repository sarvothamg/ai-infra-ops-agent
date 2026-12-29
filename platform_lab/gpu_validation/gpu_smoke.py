"""Personal CUDA lab; run with a compatible NVIDIA-enabled PyTorch install."""
import time
import torch

def main():
    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.device_count() >= 2, "Expected two GPUs"
    for i in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{i}")
        a = torch.randn(4096, 4096, device=device)
        b = torch.randn(4096, 4096, device=device)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = torch.matmul(a, b)
        torch.cuda.synchronize(device)
        assert torch.isfinite(result).all().item()
        print(torch.cuda.get_device_name(i), round(time.perf_counter()-start,4), "seconds: PASSED")
    print("ALL GPU TESTS PASSED")

if __name__ == "__main__":
    main()
