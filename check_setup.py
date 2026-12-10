import time
import torch, numpy, pandas, scipy, matplotlib

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("cpu threads:", torch.get_num_threads())

torch.manual_seed(0)
W = torch.randn(128, 128) * 0.1
h = torch.zeros(32, 128)
t0 = time.time()
for _ in range(2000):
    h = torch.tanh(h @ W + 0.1)
print(f"2000 recurrent steps (batch 32, 128 units): {time.time() - t0:.2f}s")
