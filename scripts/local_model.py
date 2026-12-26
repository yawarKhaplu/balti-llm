from pathlib import Path
import os
import unicodedata
os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = Path('models/base')
FULL_MODEL = Path('runs/full/baltiai-0.0.1')
DEFAULT_MODEL = FULL_MODEL if (FULL_MODEL/'adapter_model.safetensors').is_file() else Path('models/baltiai-0.0.1')
MODEL = Path(os.environ.get('BALTI_MODEL', DEFAULT_MODEL))
names = {'english':'English','urdu':'Urdu','balti_roman':'Roman Balti','balti_urdu':'Balti in Urdu script'}
tasks = ['chat','chat_urdu','english-balti_roman','english-balti_urdu','urdu-balti_urdu',
         'balti_roman-balti_urdu','balti_roman-english','balti_urdu-urdu']
torch.set_num_threads(min(4,os.cpu_count() or 1))

def load(adapter=None):
    tok = AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BASE),dtype=torch.float32,local_files_only=True)
    if adapter:
        if (Path(adapter)/'revision.txt').read_text() != (BASE/'revision.txt').read_text():
            raise ValueError('Base revision mismatch')
        model = PeftModel.from_pretrained(model,str(adapter),local_files_only=True)
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.top_k = 50
    return tok,model.eval()

def prompt(tok,task,text,history=()):
    if task == 'qwen':
        messages = [*history,dict(role='user',content=text)]
        return tok.apply_chat_template(messages,add_generation_prompt=True,enable_thinking=False)
    if task.startswith('chat'):
        instruction = 'Reply in '+names['balti_urdu' if task=='chat_urdu' else 'balti_roman']+'.'
    else:
        a,b = task.split('-')
        instruction = f'Translate from {names[a]} to {names[b]}. Return only the translation.'
    messages = [dict(role='system',content=instruction),*history,dict(role='user',content=text)]
    return tok.apply_chat_template(messages,add_generation_prompt=True,enable_thinking=False)

@torch.inference_mode()
def reply(tok,model,task,text,history=(),limit=96,stats=None,enforce_script=True):
    ids = prompt(tok,task,text,history)
    while len(ids)>1024 and history:
        history = history[2:]
        ids = prompt(tok,task,text,history)
    if len(ids)>1024:
        raise ValueError('Message exceeds 1024 tokens')
    x = torch.tensor([ids])
    y = model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=limit,
                       do_sample=False,pad_token_id=tok.pad_token_id)
    if stats is not None:
        stats.update(prompt_tokens=len(ids), completion_tokens=y.shape[-1]-len(ids))
    answer = tok.decode(y[0,len(ids):],skip_special_tokens=True).strip()
    if enforce_script and task in ('chat', 'english-balti_roman') and any(
        unicodedata.category(char).startswith('L')
        and not unicodedata.name(char, '').startswith('LATIN ')
        for char in answer
    ):
        raise ValueError('The model replied in the wrong script for Roman Balti. Try rephrasing your message.')
    return answer
