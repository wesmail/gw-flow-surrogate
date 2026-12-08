import runpy, sys, torch
torch.set_float32_matmul_precision("medium")           # as in main.py
script, sys.argv = sys.argv[1], sys.argv[1:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
with torch.autocast(dev, dtype=torch.bfloat16):        # as in bf16-mixed training
    runpy.run_path(script, run_name="__main__")
