'use client'
import {useState} from 'react'

const modes = {
  qwen:'Qwen Base · General chat',
  chat:'Chat · Roman Balti',chat_urdu:'Chat · بلتی',
  'english-balti_roman':'English → Roman Balti','english-balti_urdu':'English → بلتی',
  'urdu-balti_urdu':'Urdu → بلتی','balti_roman-balti_urdu':'Roman Balti → بلتی',
  'balti_roman-english':'Roman Balti → English','balti_urdu-urdu':'بلتی → Urdu'
}
async function post(path,payload){
  const res=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
  const data = await res.json().catch(() => null)
  if (!res.ok) {
    const detail = data?.detail
    const validation = Array.isArray(detail) ? detail.map(item => item.msg).join(' ') : ''
    throw Error((typeof detail === 'string' ? detail : validation) || `Local request failed (HTTP ${res.status}).`)
  }
  return data
}
export default function Chat(){
  const [task,mode]=useState('chat'), [history,set]=useState([]), [text,edit]=useState('')
  const [busy,wait]=useState(false), [status,note]=useState('')
  const [sessionId,setSessionId]=useState(null)
  function reset() {
    setSessionId(null)
    set([])
    note('')
  }
  async function send(e){
    e.preventDefault()
    if(!text.trim()||busy)return
    wait(true);note('')
    try{
      const id = sessionId || crypto.randomUUID()
      setSessionId(id)
      const context = history.slice(-20).map(({role,content}) => ({role,content}))
      const {answer,turn_id}=await post('chat',{task,text,session_id:id,history:context})
      if(!answer)throw Error('No reply generated.')
      set([...history,{role:'user',content:text},{role:'assistant',content:answer,turnId:turn_id}])
      edit('')
    }catch(e){note(e.message)}finally{wait(false)}
  }
  async function correct(i){
    const correction=prompt('Enter a correction to save locally for review')
    if(!correction?.trim())return
    try{
      const trainingConsent = confirm('Allow this question and your correction to be used for future BaltiAI training? Cancel saves feedback without training permission.')
      await post('feedback',{session_id:sessionId,turn_id:history[i].turnId,correction,training_consent:trainingConsent})
      note('Correction saved locally.')
    }catch(e){note(e.message)}
  }
  return <main>
    <header><strong>BaltiAI</strong><small>0.0.1 · LOCAL</small>
      <a href="/review">Review replies</a>
      <button disabled={busy} onClick={reset}>New chat</button></header>
    <select aria-label="Language and task" value={task} disabled={busy} onChange={e=>{mode(e.target.value);reset()}}>
      {Object.entries(modes).map(([k,v])=><option key={k} value={k}>{v}</option>)}
    </select>
    {!history.length&&<section><h1>{task==='qwen'||task.startsWith('chat')?'Start a conversation':'Translate a phrase'}</h1>
      {task==='qwen'?'Qwen3-0.6B runs locally.':'Experimental model · Please check translations with a native speaker.'}</section>}
    {history.map(({role,content},i)=><article key={i} className={role}>
      <small>{role==='user'?'YOU':task==='qwen'?'QWEN BASE':'BALTIAI'}</small><p dir="auto">{content}</p>
      {role==='assistant'&&<button onClick={()=>correct(i)}>Suggest correction</button>}</article>)}
    <footer><div role="status">{busy?'Generating locally…':status}</div>
      <small>Chat messages and replies are saved in the local database.</small>
      <form onSubmit={send}><input dir="auto" aria-label="Message" placeholder="Type a message…" value={text}
      disabled={busy} maxLength={4000} onChange={e=>edit(e.target.value)}/><button disabled={busy}>Send ↑</button></form></footer>
  </main>
}
