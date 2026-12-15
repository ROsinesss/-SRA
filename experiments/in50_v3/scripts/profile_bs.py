"""GPU Profiling: 测试不同 batch size 的吞吐量和显存使用"""
import torch, time, gc, sys
sys.path.insert(0, '/path/to/mcr2diff_project')

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True

from models import DiT_S_2
from torch.amp import autocast

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Total memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
print()

model = DiT_S_2(input_size=32, in_channels=4, num_classes=50, learn_sigma=False).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), fused=True)
model_c = torch.compile(model, mode='max-autotune')

# Warmup with torch.compile
print("Warming up torch.compile (this takes a minute)...")
for i in range(5):
    x = torch.randn(256, 4, 32, 32, device='cuda')
    t = torch.randint(0, 1000, (256,), device='cuda')
    y = torch.randint(0, 50, (256,), device='cuda')
    with autocast('cuda', dtype=torch.bfloat16):
        pred, feat = model_c(x, t, y, return_features=True, feature_layer_idx=7)
        loss = torch.nn.functional.mse_loss(pred, torch.randn_like(pred))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
del x, t, y, pred, feat, loss

print("Warmup done. Testing batch sizes...\n")
print(f"{'BS':>6} | {'ms/step':>10} | {'samp/s':>10} | {'s/epoch':>10} | {'GPU MB':>10} | {'Status'}")
print("-" * 75)

TOTAL_SAMPLES = 63510

for bs in [256, 512, 768, 1024, 1280, 1536, 1792, 2048]:
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    
    try:
        x = torch.randn(bs, 4, 32, 32, device='cuda')
        t = torch.randint(0, 1000, (bs,), device='cuda')
        y = torch.randint(0, 50, (bs,), device='cuda')
        noise = torch.randn_like(x)
        
        # warmup for this BS
        with autocast('cuda', dtype=torch.bfloat16):
            pred, feat = model_c(x, t, y, return_features=True, feature_layer_idx=7)
            loss = torch.nn.functional.mse_loss(pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        torch.cuda.reset_peak_memory_stats()
        
        times = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            with autocast('cuda', dtype=torch.bfloat16):
                pred, feat = model_c(x, t, y, return_features=True, feature_layer_idx=7)
                loss = torch.nn.functional.mse_loss(pred, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            times.append(time.time() - start)
        
        avg_t = sum(times) / len(times)
        peak_mem = torch.cuda.max_memory_allocated() / 1e6
        samples_per_sec = bs / avg_t
        steps_per_epoch = (TOTAL_SAMPLES + bs - 1) // bs
        epoch_time = steps_per_epoch * avg_t
        
        print(f"{bs:6d} | {avg_t*1000:8.1f}ms | {samples_per_sec:8.0f} | {epoch_time:8.1f}s | {peak_mem:8.0f} | OK")
        del x, t, y, noise, pred, feat, loss
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            peak_mem = torch.cuda.max_memory_allocated() / 1e6
            print(f"{bs:6d} | {'':>10} | {'':>10} | {'':>10} | {peak_mem:8.0f} | OOM")
            torch.cuda.empty_cache()
        else:
            raise

print("\nDone!")
