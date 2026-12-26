import platform, os, subprocess, psutil, torch
print(platform.processor(),os.cpu_count(),'threads')
print('RAM GiB available/total',*[round(x/2**30,2) for x in (psutil.virtual_memory().available,psutil.virtual_memory().total)])
print('torch',torch.__version__,'CUDA',torch.cuda.is_available())
try:
    subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,memory.total','--format=csv'])
except FileNotFoundError:
    pass
