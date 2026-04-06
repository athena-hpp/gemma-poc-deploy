import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'

type ModelId = 'gemma-4-e2b' | 'gemma-4-e4b'

type WorkerMessage =
  | { type: 'load-progress'; progress: number }
  | { type: 'load-ready'; modelId: ModelId }
  | { type: 'load-error'; error: string }
  | { type: 'rewrite-start' }
  | { type: 'rewrite-chunk'; text: string }
  | { type: 'rewrite-complete' }
  | { type: 'rewrite-error'; error: string }

const DEFAULT_TEXT = `The rain hit the motel sign like it had a grudge. Mara stood in the parking lot with her duffel bag hanging from one hand, staring at room 12 and trying not to think about the note in her pocket. She had promised herself she was done with this town, done with him, done with all the versions of the story she kept telling to make it hurt less.`

const DEFAULT_GUIDANCE = 'Make this more vivid and emotionally immediate, but keep the noir tone and tight third-person POV.'

function App() {
  const workerRef = useRef<Worker | null>(null)
  const [modelId, setModelId] = useState<ModelId>('gemma-4-e2b')
  const [inputText, setInputText] = useState(DEFAULT_TEXT)
  const [guidance, setGuidance] = useState(DEFAULT_GUIDANCE)
  const [outputText, setOutputText] = useState('')
  const [status, setStatus] = useState('Idle')
  const [loadProgress, setLoadProgress] = useState<number | null>(null)
  const [isLoaded, setIsLoaded] = useState(false)
  const [isGenerating, setIsGenerating] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const supportsWebGpu = useMemo(() => typeof navigator !== 'undefined' && 'gpu' in navigator, [])

  useEffect(() => {
    const worker = new Worker(new URL('./gemma.worker.ts', import.meta.url), {
      type: 'module',
    })

    worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const message = event.data

      switch (message.type) {
        case 'load-progress':
          setLoadProgress(message.progress)
          setStatus(`Loading Gemma… ${message.progress}%`)
          setError(null)
          break
        case 'load-ready':
          setIsLoaded(true)
          setLoadProgress(100)
          setStatus(`Ready (${message.modelId === 'gemma-4-e2b' ? 'Gemma 4 E2B' : 'Gemma 4 E4B'})`)
          setError(null)
          break
        case 'load-error':
          setIsLoaded(false)
          setIsGenerating(false)
          setStatus('Load failed')
          setError(message.error)
          break
        case 'rewrite-start':
          setOutputText('')
          setIsGenerating(true)
          setStatus('Rewriting…')
          setError(null)
          break
        case 'rewrite-chunk':
          setOutputText((current) => current + message.text)
          break
        case 'rewrite-complete':
          setIsGenerating(false)
          setStatus('Rewrite complete')
          break
        case 'rewrite-error':
          setIsGenerating(false)
          setStatus('Rewrite failed')
          setError(message.error)
          break
      }
    }

    workerRef.current = worker
    return () => {
      worker.terminate()
      workerRef.current = null
    }
  }, [])

  const handleLoadModel = () => {
    setStatus('Starting model load…')
    setLoadProgress(0)
    setError(null)
    workerRef.current?.postMessage({ type: 'load', modelId })
  }

  const handleRewrite = () => {
    if (!inputText.trim()) {
      setError('Add some text to rewrite first.')
      return
    }

    setError(null)
    workerRef.current?.postMessage({
      type: 'rewrite',
      modelId,
      text: inputText,
      guidance,
    })
  }

  const handleStop = () => {
    workerRef.current?.postMessage({ type: 'abort' })
    setIsGenerating(false)
    setStatus('Stopped')
  }

  return (
    <main className="app-shell">
      <section className="hero-card">
        <div>
          <p className="eyebrow">Sudowrite × Gemma POC</p>
          <h1>Streaming rewrite, fully in the browser</h1>
          <p className="lede">
            This prototype runs Gemma 4 on-device via WebGPU, takes rewrite guidance,
            and streams revised copy into a second editor—mirroring the core feel of
            Sudowrite&apos;s rewrite flow.
          </p>
        </div>

        <div className="control-bar">
          <label>
            Model
            <select value={modelId} onChange={(event) => setModelId(event.target.value as ModelId)}>
              <option value="gemma-4-e2b">Gemma 4 E2B (~500MB)</option>
              <option value="gemma-4-e4b">Gemma 4 E4B (~1.5GB)</option>
            </select>
          </label>

          <button className="secondary" onClick={handleLoadModel} disabled={isGenerating}>
            {isLoaded ? 'Reload model' : 'Load Gemma'}
          </button>
          <button onClick={handleRewrite} disabled={isGenerating || !supportsWebGpu}>
            Rewrite
          </button>
          <button className="ghost" onClick={handleStop} disabled={!isGenerating}>
            Stop
          </button>
        </div>

        <div className="status-row">
          <span className="status-pill">{status}</span>
          {loadProgress !== null && !isLoaded && (
            <div className="progress-track" aria-label="Model loading progress">
              <div className="progress-fill" style={{ width: `${loadProgress}%` }} />
            </div>
          )}
        </div>

        {!supportsWebGpu && (
          <div className="notice error">
            This demo needs a Chromium browser with WebGPU enabled.
          </div>
        )}
        {error && <div className="notice error">{error}</div>}
        <div className="notice">
          First load can take a while because the model downloads into the browser cache.
        </div>
      </section>

      <section className="guidance-card">
        <label htmlFor="guidance">Rewrite guidance</label>
        <textarea
          id="guidance"
          value={guidance}
          onChange={(event) => setGuidance(event.target.value)}
          rows={3}
          placeholder="Tell Gemma how to rewrite the text…"
        />
      </section>

      <section className="editor-grid">
        <article className="editor-card">
          <div className="editor-header">
            <h2>Original</h2>
            <button className="ghost small" onClick={() => setInputText(DEFAULT_TEXT)}>
              Reset sample
            </button>
          </div>
          <textarea
            value={inputText}
            onChange={(event) => setInputText(event.target.value)}
            placeholder="Paste or type source text here…"
            rows={18}
          />
        </article>

        <article className="editor-card output-card">
          <div className="editor-header">
            <h2>Rewrite</h2>
            <button
              className="ghost small"
              onClick={() => navigator.clipboard.writeText(outputText)}
              disabled={!outputText}
            >
              Copy
            </button>
          </div>
          <textarea
            value={outputText}
            readOnly
            placeholder="Gemma will stream the rewrite here…"
            rows={18}
          />
        </article>
      </section>
    </main>
  )
}

export default App
