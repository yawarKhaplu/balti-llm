export async function POST(request) {
  const body = await request.text()
  try {
    const response = await fetch('http://127.0.0.1:8000/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body,
      signal: AbortSignal.timeout(300_000),
    })
    if (response.status >= 500) {
      console.error('Local chat backend returned', response.status)
      return Response.json({detail: 'The local model server failed during generation.'}, {status: 502})
    }
    return new Response(await response.text(), {
      status: response.status,
      headers: {'Content-Type': 'application/json'},
    })
  } catch (error) {
    console.error('Local chat request failed', error)
    const timedOut = error.name === 'TimeoutError'
    const detail = timedOut
      ? 'The local model took longer than five minutes to reply.'
      : 'The connection to the local model server was interrupted. Try sending your message again.'
    return Response.json({detail}, {status: timedOut ? 504 : 502})
  }
}
