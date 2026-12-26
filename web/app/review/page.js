'use client'

import {useEffect, useState} from 'react'
import './review.css'

const decisions = [['A','A is better'], ['B','B is better'], ['tie','Tie'], ['both wrong','Both wrong']]

async function request(path, options) {
  const response = await fetch('/api/review' + path, options)
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Review request failed. Check the local backend.')
  }
  return data
}

export default function ReviewPage() {
  const [cases, setCases] = useState([])
  const [index, setIndex] = useState(0)
  const [winner, setWinner] = useState('')
  const [notes, setNotes] = useState('')
  const [status, setStatus] = useState('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)

  function selectCase(rows, next) {
    setIndex(next)
    setWinner(rows[next]?.winner || '')
    setNotes(rows[next]?.notes || '')
  }

  useEffect(() => {
    request('').then(rows => {
      setCases(rows)
      selectCase(rows, Math.max(0, rows.findIndex(row => !row.winner)))
    }).catch(error => setStatus(error.message)).finally(() => setLoading(false))
  }, [])

  const current = cases[index]
  const reviewed = cases.filter(row => row.winner).length
  const dirty = current && (winner !== current.winner || notes !== current.notes)

  function navigate(next) {
    if (dirty && !window.confirm('Discard the unsaved vote and notes?')) return
    selectCase(cases, next)
    setStatus('')
  }

  async function save(event) {
    event.preventDefault()
    if (!winner || saving) return
    setSaving(true)
    setStatus('')
    try {
      const saved = await request('/' + current.id, {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({winner, notes}),
      })
      const nextCases = cases.map(row => row.id === saved.id ? saved : row)
      setCases(nextCases)
      const next = nextCases.findIndex((row, i) => i > index && !row.winner)
      const remaining = nextCases.findIndex(row => !row.winner)
      selectCase(nextCases, next >= 0 ? next : remaining >= 0 ? remaining : index)
      setStatus(remaining < 0 ? 'All cases reviewed.' : 'Vote and notes saved.')
    } catch (error) {
      setStatus(error.message)
    } finally {
      setSaving(false)
    }
  }

  return <main className="review">
    <header><strong>BaltiAI</strong><a href="/">Back to chat</a></header>
    <h1>Review Balti replies</h1>
    {loading && <p>Loading review cases…</p>}
    <p role="status">{status}</p>
    {!loading && !current && !status && <p>No review cases available.</p>}
    {current && <>
      <div className="review-progress">
        <span>{reviewed} of {cases.length} reviewed</span>
        <progress aria-label="Review progress" value={reviewed} max={cases.length}/>
      </div>
      <nav aria-label="Review cases">
        <button type="button" disabled={saving || index === 0} onClick={() => navigate(index - 1)}>Previous</button>
        <select aria-label="Review case" value={index} disabled={saving} onChange={event => navigate(Number(event.target.value))}>
          {cases.map((row, i) => <option key={row.id} value={i}>Case {i + 1} · {row.task}{row.winner ? ' · reviewed' : ''}</option>)}
        </select>
        <button type="button" disabled={saving || index === cases.length - 1} onClick={() => navigate(index + 1)}>Next</button>
      </nav>
      <div className="review-prompt">
        <h2>Prompt</h2><p dir="auto">{current.prompt}</p>
        {current.reference && <><h2>Dataset reference</h2><p dir="auto">{current.reference}</p></>}
      </div>
      <div className="review-answers">
        {['A', 'B'].map(label => <article key={label}><h2>Reply {label}</h2><p dir="auto">{current[label] || '(Empty reply)'}</p></article>)}
      </div>
      <form onSubmit={save}>
        <fieldset disabled={saving}>
          <legend>Which reply is better?</legend>
          <div className="review-votes">
            {decisions.map(([value, label]) => <label key={value}>
              <input type="radio" name="winner" value={value} checked={winner === value}
                onChange={() => setWinner(value)} required/>{label}
            </label>)}
          </div>
        </fieldset>
        <label htmlFor="review-notes">Notes or corrected reply</label>
        <textarea id="review-notes" dir="auto" maxLength={4000} rows={4} value={notes}
          disabled={saving} onChange={event => setNotes(event.target.value)}/>
        <button disabled={!winner || saving}>{saving ? 'Saving…' : 'Save review'}</button>
      </form>
    </>}
  </main>
}
