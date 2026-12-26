'use client'
import {useState} from 'react'

const modes = {
  chat:'Chat · Roman Balti',chat_urdu:'Chat · بلتی',
  'english-balti_roman':'English → Roman Balti','english-balti_urdu':'English → بلتی',
  'urdu-balti_urdu':'Urdu → بلتی','balti_roman-balti_urdu':'Roman Balti → بلتی',
  'balti_roman-english':'Roman Balti → English','balti_urdu-urdu':'بلتی → Urdu'
}
async function post(path,data){
  const res=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
  if(!res.ok) throw Error('Request failed. Check the local server and message length.')
  return res.json()
}
export default function Chat(){
  const [task,mode]=useState('chat'), [history,set]=useState([]), [text,edit]=useState('')
  const [busy,wait]=useState(false), [status,note]=useState('')
  async function send(e){
    e.preventDefault()
    if(!text.trim()||busy)return
    wait(true);note('')
    try{
      const {answer}=await post('chat',{task,text,history:history.slice(-20)})
      if(!answer)throw Error('No reply generated.')
      set([...history,{role:'user',content:text},{role:'assistant',content:answer}])
      edit('')
    }catch(e){note(e.message)}finally{wait(false)}
  }
  async function correct(i){
    const correction=prompt('Enter a correction to save locally for review')
    if(!correction?.trim())return
    try{
      await post('feedback',{task,question:history[i-1].content,answer:history[i].content,correction})
      note('Correction saved locally.')
    }catch(e){note(e.message)}
  }
  return <main>
    <header><strong>BaltiAI</strong><small>0.0.1 · LOCAL</small>
      <button disabled={busy} onClick={()=>{set([]);note('')}}>New chat</button></header>
    <select aria-label="Language and task" value={task} disabled={busy} onChange={e=>{mode(e.target.value);set([]);note('')}}>
      {Object.entries(modes).map(([k,v])=><option key={k} value={k}>{v}</option>)}
    </select>
    {!history.length&&<section><h1>{task.startsWith('chat')?'Start a conversation':'Translate a phrase'}</h1>
      Experimental model · Please check translations with a native speaker.</section>}
    {history.map(({role,content},i)=><article key={i} className={role}>
      <small>{role==='user'?'YOU':'BALTIAI'}</small><p dir="auto">{content}</p>
      {role==='assistant'&&<button onClick={()=>correct(i)}>Suggest correction</button>}</article>)}
    <footer><div role="status">{busy?'Generating locally…':status}</div>
      <form onSubmit={send}><input dir="auto" aria-label="Message" placeholder="Type a message…" value={text}
      disabled={busy} maxLength={4000} onChange={e=>edit(e.target.value)}/><button disabled={busy}>Send ↑</button></form></footer>
  </main>
}
