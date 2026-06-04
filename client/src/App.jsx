import { useCallback, useEffect, useRef, useState } from 'react'

// ── icon primitives ───────────────────────────────────────────────────────────

const Icon = ({ d, size = 16, ...props }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75"
    strokeLinecap="round" strokeLinejoin="round"
    width={size} height={size} aria-hidden="true" {...props}>
    <path d={d} />
  </svg>
)

const Icons = {
  cube:         "M21 7.5l-9-5.25L3 7.5m18 0l-9 5.25m9-5.25v9l-9 5.25M3 7.5l9 5.25M3 7.5v9l9 5.25m0-9v9",
  image:        "M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.409a2.25 2.25 0 013.182 0l2.909 2.909M3 21h18M3.75 3h16.5A.75.75 0 0121 3.75v13.5a.75.75 0 01-.75.75H3.75A.75.75 0 013 17.25V3.75A.75.75 0 013.75 3z",
  x:            "M6 18L18 6M6 6l12 12",
  check:        "M4.5 12.75l6 6 9-13.5",
  warning:      "M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z",
  externalLink: "M13.5 6H5.25A2.25 2.25 0 003 8.25v10.5A2.25 2.25 0 005.25 21h10.5A2.25 2.25 0 0018 18.75V10.5m-10.5 6L21 3m0 0h-5.25M21 3v5.25",
  sparkles:     "M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z",
  ruler:        "M12 3v17.25m0 0c-1.472 0-2.882.265-4.185.75M12 20.25c1.472 0 2.882.265 4.185.75M18.75 4.97A48.416 48.416 0 0012 4.5c-2.291 0-4.545.16-6.75.47m13.5 0c1.01.143 2.01.317 3 .52m-3-.52l2.62 10.726c.122.499-.106 1.028-.589 1.202a5.988 5.988 0 01-2.031.352 5.988 5.988 0 01-2.031-.352c-.483-.174-.711-.703-.59-1.202L18.75 4.97zm-16.5.52c.99-.203 1.99-.377 3-.52m0 0l2.62 10.726c.122.499-.106 1.028-.589 1.202a5.989 5.989 0 01-2.031.352 5.989 5.989 0 01-2.031-.352c-.483-.174-.711-.703-.59-1.202L5.25 4.97z",
  triangle:     "M3.75 6A2.25 2.25 0 016 3.75h2.25A2.25 2.25 0 0110.5 6v2.25a2.25 2.25 0 01-2.25 2.25H6a2.25 2.25 0 01-2.25-2.25V6zM3.75 15.75A2.25 2.25 0 016 13.5h2.25a2.25 2.25 0 012.25 2.25V18a2.25 2.25 0 01-2.25 2.25H6A2.25 2.25 0 013.75 18v-2.25zM13.5 6a2.25 2.25 0 012.25-2.25H18A2.25 2.25 0 0120.25 6v2.25A2.25 2.25 0 0118 10.5h-2.25a2.25 2.25 0 01-2.25-2.25V6zM13.5 15.75a2.25 2.25 0 012.25-2.25H18a2.25 2.25 0 012.25 2.25V18A2.25 2.25 0 0118 20.25h-2.25A2.25 2.25 0 0113.5 18v-2.25z",
}

// ── constants ─────────────────────────────────────────────────────────────────

const STEPS = [
  { label: 'Uploading image',                  until: 5  },
  { label: 'Estimating depth (Marigold)',       until: 45 },
  { label: 'Detecting shapes (SAM)',            until: 82 },
  { label: 'Building mesh & exporting STL',    until: 98 },
]

// ── sub-components ────────────────────────────────────────────────────────────

function DropZone({ onFile }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const accept = useCallback((f) => {
    if (f?.type.startsWith('image/')) onFile(f)
  }, [onFile])

  return (
    <div
      className={`dropzone${dragging ? ' dropzone--over' : ''}`}
      onClick={() => inputRef.current.click()}
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={e => { e.preventDefault(); setDragging(false); accept(e.dataTransfer.files[0]) }}
    >
      <input ref={inputRef} type="file" accept="image/*"
        onChange={e => accept(e.target.files[0])} />
      <div className="dropzone__bg" />
      <div className="dropzone__icon-wrap">
        <Icon d={Icons.image} size={28} />
      </div>
      <p className="dropzone__title">Drop an image to get started</p>
      <p className="dropzone__hint">
        or <span className="dropzone__browse">click to browse</span>
        <span className="dropzone__types">JPEG · PNG · WEBP · BMP</span>
      </p>
    </div>
  )
}

function ImagePreview({ src, filename, onClear }) {
  return (
    <div className="preview">
      <img src={src} alt="Uploaded preview" />
      <div className="preview__footer">
        <Icon d={Icons.image} size={13} />
        <span className="preview__name">{filename}</span>
        <button className="preview__clear" onClick={onClear} aria-label="Remove">
          <Icon d={Icons.x} size={13} strokeWidth={2.5} />
        </button>
      </div>
    </div>
  )
}

function HeightSlider({ value, onChange }) {
  const pct = ((value - 5) / 45) * 100
  return (
    <div className="slider-group">
      <div className="slider-group__header">
        <span className="slider-group__label">
          <Icon d={Icons.ruler} size={14} />
          Max print height
        </span>
        <span className="slider-group__value">{value}<small> mm</small></span>
      </div>
      <input
        id="height-slider"
        type="range" min={5} max={50} step={1} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ '--pct': `${pct}%` }}
      />
      <div className="slider-group__ticks">
        {[5, 20, 35, 50].map(v => <span key={v}>{v}</span>)}
      </div>
    </div>
  )
}

function ProgressSection({ progress, phase }) {
  const stepIndex = STEPS.findIndex(s => progress < s.until)
  const activeStep = stepIndex === -1 ? STEPS.length - 1 : stepIndex

  return (
    <div className="progress-section">
      <div className="progress-bar">
        <div
          className={`progress-bar__fill${progress >= 100 ? ' progress-bar__fill--done' : ''}`}
          style={{ width: `${progress}%` }}
        />
      </div>
      <div className="progress-meta">
        <span className="progress-meta__label">
          {phase === 'done' ? 'Complete' : STEPS[Math.min(activeStep, STEPS.length - 1)].label}
        </span>
        <span className="progress-meta__pct">{Math.round(progress)}%</span>
      </div>

      <div className="steps">
        {STEPS.map((s, i) => {
          const done   = progress >= s.until || phase === 'done'
          const active = !done && i === activeStep
          return (
            <div key={i} className={`step${done ? ' step--done' : active ? ' step--active' : ''}`}>
              <span className="step__icon">
                {done
                  ? <Icon d={Icons.check} size={12} strokeWidth={2.5} />
                  : active
                    ? <span className="step__pulse" />
                    : <span className="step__dot" />
                }
              </span>
              {s.label}
            </div>
          )
        })}
      </div>
    </div>
  )
}

const SHAPE_LABEL = {
  sphere:   'Sphere detected',
  cylinder: 'Cylinder detected',
  unknown:  'General depth',
}

function StatsCard({ stats }) {
  const shapeLabel = SHAPE_LABEL[stats.shape] ?? 'General depth'
  const shapePrior = stats.shape !== 'unknown'

  const items = [
    { label: 'Footprint',  value: `${stats.width} × ${stats.depth}`, unit: 'mm', icon: Icons.ruler },
    { label: 'Height',     value: stats.height,                       unit: 'mm', icon: Icons.cube },
    { label: 'Triangles',  value: Number(stats.triangles).toLocaleString(), unit: '', icon: Icons.triangle },
  ]

  return (
    <div className="stats">
      <div className="stats__heading">
        <Icon d={Icons.check} size={14} strokeWidth={2.5} />
        STL ready — downloading automatically
      </div>

      {/* shape-prior badge */}
      <div className={`shape-badge${shapePrior ? ' shape-badge--active' : ''}`}>
        <Icon d={shapePrior ? Icons.sparkles : Icons.image} size={13} />
        {shapePrior
          ? <><strong>{shapeLabel}</strong> — geometric depth prior applied</>
          : <>No shape prior — using raw Marigold depth</>
        }
      </div>

      <div className="stats__grid">
        {items.map(({ label, value, unit, icon }) => (
          <div key={label} className="stats__card">
            <Icon d={icon} size={15} className="stats__card-icon" />
            <span className="stats__val">{value}{unit && <small>{unit}</small>}</span>
            <span className="stats__label">{label}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

// ── main app ──────────────────────────────────────────────────────────────────

export default function App() {
  const [file,      setFile]      = useState(null)
  const [preview,   setPreview]   = useState(null)
  const [maxHeight, setMaxHeight] = useState(20)
  const [phase,     setPhase]     = useState('idle')
  const [progress,  setProgress]  = useState(0)
  const [stats,     setStats]     = useState(null)
  const [errorMsg,  setErrorMsg]  = useState('')

  const busy = phase === 'generating'

  useEffect(() => {
    if (!busy) return
    const id = setInterval(() => {
      setProgress(p => {
        if (p < 5)  return p + 3.0   // upload: instant
        if (p < 45) return p + 0.28  // Marigold depth: ~25s CPU
        if (p < 82) return p + 0.20  // SAM mask+classify: ~20s CPU
        if (p < 96) return p + 0.08  // mesh build: fast
        return p
      })
    }, 200)
    return () => clearInterval(id)
  }, [busy])

  const handleFile = useCallback((f) => {
    setFile(f); setPhase('idle'); setProgress(0); setStats(null); setErrorMsg('')
    const r = new FileReader()
    r.onload = e => setPreview(e.target.result)
    r.readAsDataURL(f)
  }, [])

  const handleClear = () => {
    setFile(null); setPreview(null)
    setPhase('idle'); setProgress(0); setStats(null); setErrorMsg('')
  }

  const generate = async () => {
    if (!file || busy) return
    setPhase('generating'); setProgress(0); setStats(null); setErrorMsg('')

    const body = new FormData()
    body.append('image', file)
    body.append('max_height', maxHeight)

    let response
    try {
      response = await fetch('/generate-stl', { method: 'POST', body })
    } catch (err) {
      setPhase('error'); setErrorMsg(`Network error: ${err.message}`); return
    }

    if (!response.ok) {
      let detail = 'Server error'
      try { detail = (await response.json()).detail } catch (_) {}
      setPhase('error'); setErrorMsg(`Error: ${detail}`); return
    }

    const meshStats = {
      width:     response.headers.get('X-Mesh-Width')     ?? '—',
      depth:     response.headers.get('X-Mesh-Depth')     ?? '—',
      height:    response.headers.get('X-Mesh-Height')    ?? '—',
      triangles: response.headers.get('X-Mesh-Triangles') ?? '—',
      shape:     response.headers.get('X-Shape-Detected') ?? 'unknown',
    }

    setProgress(100)

    const blob = await response.blob()
    const url  = URL.createObjectURL(blob)
    const a    = document.createElement('a')
    a.href = url
    a.download = file.name.replace(/\.[^.]+$/, '') + '.stl'
    a.click()
    URL.revokeObjectURL(url)

    setStats(meshStats)
    setPhase('done')
  }

  return (
    <div className="shell">

      {/* ── site header ── */}
      <header className="site-header">
        <div className="site-header__inner">
          <div className="brand">
            <div className="brand__logo">
              <Icon d={Icons.cube} size={18} strokeWidth={1.5} />
            </div>
            <div className="brand__text">
              <span className="brand__name">Image <span>→</span> STL</span>
              <span className="brand__sub">3D STL File Generator</span>
            </div>
          </div>
          <a
            className="brand__badge"
            href="https://jithin06.github.io/projects/"
            target="_blank" rel="noopener noreferrer"
          >
            <Icon d={Icons.sparkles} size={13} />
            More projects
          </a>
        </div>
      </header>

      {/* ── main content ── */}
      <main className="content">
        <p className="page-desc">
          Upload any photo — AI estimates scene depth and converts it into a printable STL file.
        </p>

        <div className="card">
          {/* upload / preview */}
          {!file
            ? <DropZone onFile={handleFile} />
            : <ImagePreview src={preview} filename={file.name} onClear={handleClear} />
          }

          {/* height control */}
          {phase !== 'generating' && (
            <HeightSlider value={maxHeight} onChange={setMaxHeight} />
          )}

          {/* progress */}
          {(phase === 'generating' || phase === 'done') && (
            <ProgressSection progress={progress} phase={phase} />
          )}

          {/* output stats */}
          {phase === 'done' && stats && <StatsCard stats={stats} />}

          {/* error */}
          {phase === 'error' && (
            <div className="error-banner">
              <Icon d={Icons.warning} size={15} />
              {errorMsg}
            </div>
          )}

          {/* action */}
          <button className="btn-generate" disabled={!file || busy} onClick={generate}>
            {busy ? (
              <><span className="spinner" /> Processing…</>
            ) : phase === 'done' ? (
              <><Icon d={Icons.sparkles} size={15} /> Generate Again</>
            ) : (
              <><Icon d={Icons.cube} size={15} /> Generate STL</>
            )}
          </button>
        </div>
      </main>

      {/* ── site footer ── */}
      <footer className="site-footer">
        <p>
          Check out my other projects at{' '}
          <a href="https://jithin06.github.io/projects/" target="_blank" rel="noopener noreferrer">
            jithin06.github.io/projects
            <Icon d={Icons.externalLink} size={12} />
          </a>
        </p>
      </footer>

    </div>
  )
}
