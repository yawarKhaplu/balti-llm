import hashlib
from pathlib import Path
from urllib.request import urlretrieve

revision = 'c1899de289a04d12100db370d81485cdf75e47ca'
checksum = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
folder = Path('models/base')
folder.mkdir(parents=True,exist_ok=True)
marker = folder/'revision.txt'
for name in ['config.json','tokenizer.json','tokenizer_config.json','generation_config.json','model.safetensors']:
    path = folder/name
    cached = marker.exists() and marker.read_text()==revision and path.exists()
    if not cached:
        print('Downloading',name,flush=True)
        tmp = folder/(name+'.part')
        urlretrieve(f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{revision}/{name}?download=true',tmp)
        tmp.replace(path)
    if name.endswith('.safetensors'):
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=checksum:
                raise ValueError('Unexpected checkpoint checksum. Check the downloaded file.')
marker.write_text(revision)
print('Qwen3-0.6B',revision)
