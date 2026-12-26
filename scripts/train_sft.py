import argparse, json, random, shutil, time
from pathlib import Path
import psutil
from local_model import BASE, MODEL, load, prompt, torch
from peft import get_peft_model, LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

parser = argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('--config',type=Path,default=Path('configs/baltiai-0.0.1.json'))
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--steps',type=int)
parser.add_argument('--output',type=Path)
parser.add_argument('--resume',action='store_true')
parser.add_argument('--include-unverified',action='store_true')
args = parser.parse_args()
cfg = json.loads(args.config.read_text())
dest = args.output or (Path('runs/smoke') if args.smoke else MODEL)
dest.mkdir(parents=True,exist_ok=True)
random.seed(cfg['seed'])
torch.manual_seed(cfg['seed'])
tok,base = load()
layers = base.config.num_hidden_layers
model = get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',target_modules=['q_proj','v_proj'],
    layers_to_transform=list(range(layers-cfg['last_layers'],layers)),r=cfg['rank'],lora_alpha=2*cfg['rank']))
params = [p for p in model.parameters() if p.requires_grad]
assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
model.print_trainable_parameters()
optimizer = torch.optim.AdamW(params,lr=cfg['learning_rate'])

def read(split):
    result = []
    for line in (args.data/(split+'.jsonl')).read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        if not args.include_unverified and not any(s['status']=='reviewed' for s in row['sources']):
            continue
        prefix = [] if row['task']=='mono' else prompt(tok,row['task'],row['prompt'])
        answer = tok.encode(row['answer'],add_special_tokens=False)+[tok.eos_token_id]
        if len(prefix)+len(answer)<=cfg['max_length']:
            result.append((prefix+answer,[-100]*len(prefix)+answer))
        if (args.smoke and len(result)>=8) or (args.steps and len(result)>=(args.steps*cfg['batch_size'] if split=='train' else 16)):
            break
    print(split,len(result),flush=True)
    if not result:
        raise ValueError('No eligible examples for '+split)
    return result

def loss(batch):
    width = max(len(x) for x,y in batch)
    ids = torch.tensor([x+[tok.pad_token_id]*(width-len(x)) for x,y in batch])
    labels = torch.tensor([y+[-100]*(width-len(y)) for x,y in batch])
    # Project only supervised positions to the full vocabulary on low-memory CPUs.
    states = model.get_base_model().model(input_ids=ids,attention_mask=ids.ne(tok.pad_token_id),
                                          use_cache=False).last_hidden_state
    mask = labels[:,1:]!=-100
    logits = model.get_base_model().lm_head(states[:,:-1][mask])
    value = torch.nn.functional.cross_entropy(logits,labels[:,1:][mask])
    if not value.isfinite():
        raise ValueError('Nonfinite loss')
    return value

train,valid = read('train'),read('validation')
valid = valid[:cfg.get('validation_limit',len(valid))]
size = cfg['batch_size']
limit = 2 if args.smoke else args.steps
step = 0
best = float('inf')
start = time.monotonic()
initial = [p.detach().clone() for p in params]
cfg.update(include_unverified=args.include_unverified,step_limit=limit,train_examples=len(train),
           validation_examples=len(valid),name='BaltiAI v0.0.1')
cfg['dataset'] = json.loads((args.data/'manifest.json').read_text())['sha256']
checkpoint = dest/'resume.pt'
skip = 0
if args.resume:
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['cfg']!=cfg:
        raise ValueError('Configuration or dataset changed')
    set_peft_model_state_dict(model,state['adapter'])
    optimizer.load_state_dict(state['optimizer'])
    skip = state['step']
    best = state['best']
    print('Resuming after step',skip,flush=True)
elif checkpoint.exists():
    raise FileExistsError('Use --resume or specify a fresh --output directory')
log = (dest/'metrics.jsonl').open('a' if args.resume else 'w',buffering=1)
for epoch in range(cfg['epochs']):
    random.shuffle(train)
    for i in range(0,len(train),size):
        if step<skip:
            step += 1
            continue
        model.train()
        optimizer.zero_grad()
        value = loss(train[i:i+size])
        value.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        optimizer.step()
        step += 1
        if step==1:
            assert any(not torch.equal(a,b) for a,b in zip(initial,params))
        entry = dict(step=step,epoch=epoch+1,loss=value.item(),seconds=round(time.monotonic()-start,2),
                     rss_mb=psutil.Process().memory_info().rss//1000000)
        if step%cfg['eval_steps']==0 or i+size>=len(train) or step==limit:
            model.eval()
            with torch.no_grad():
                total = tokens = 0
                for j in range(0,len(valid),size):
                    batch = valid[j:j+size]
                    count = sum(t!=-100 for _,labels in batch for t in labels[1:])
                    total += loss(batch).item()*count
                    tokens += count
            score = total/tokens
            entry['validation_loss'] = score
            if score<best:
                best = score
                model.save_pretrained(dest,save_embedding_layers=False)
                tok.save_pretrained(dest)
                base.config.to_json_file(dest/'base_config.json')
                shutil.copy(BASE/'revision.txt',dest)
                shutil.copy(args.data/'manifest.json',dest)
                (dest/'training.json').write_text(json.dumps(dict(cfg,best_step=step),indent=2))
        print(json.dumps(entry),file=log)
        if not args.smoke and not args.steps and (step%25==0 or 'validation_loss' in entry):
            torch.save(dict(adapter=get_peft_model_state_dict(model,save_embedding_layers=False),
                            optimizer=optimizer.state_dict(),step=step,best=best,cfg=cfg),dest/'resume.tmp')
            (dest/'resume.tmp').replace(checkpoint)
        if step==1 or step%10==0 or 'validation_loss' in entry:
            print(entry,flush=True)
        if step==limit:
            break
    if step==limit:
        break
log.close()
