from pathlib import Path
import zipfile, hashlib, json, sys

folder = Path(sys.argv[1] if len(sys.argv)>1 else 'models/baltiai-0.0.1')
required = ['adapter_model.safetensors','adapter_config.json','base_config.json','tokenizer.json',
            'tokenizer_config.json','manifest.json','training.json','revision.txt','metrics.jsonl',
            'chat_template.jinja','special_tokens_map.json','merges.txt','vocab.json','added_tokens.json']
files = [folder/name for name in required]
files.extend([Path('scripts/download_base.py'),Path('scripts/chat.py'),Path('scripts/local_model.py'),
              Path('scripts/chat_store.py'),
              Path('requirements-v001.txt'),Path('docs/local-training.md')])
if (folder/'evaluation-summary.json').exists():
    files.append(folder/'evaluation-summary.json')
hashes = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
dest = folder.parent/(folder.name+'.zip')
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path,('models/baltiai-0.0.1/'+path.name) if path.parent==folder else path)
    archive.writestr('checksums.json',json.dumps(hashes,indent=2))
with zipfile.ZipFile(dest) as archive:
    assert archive.testzip() is None
print(dest,dest.stat().st_size)
