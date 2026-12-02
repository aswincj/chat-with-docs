import { useState, useRef, useEffect } from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"

const API = import.meta.env.VITE_API_URL || "http://localhost:8000"

function loadState() {
  try {
    const s = JSON.parse(localStorage.getItem("docchat_state") || "null")
    if (s?.sessions?.length) return s
  } catch {}
  const id = crypto.randomUUID()
  return { sessions: [{ id, name: "New chat", files: [], messages: [], createdAt: Date.now() }], activeId: id }
}

const FILE_ICON = { pdf: "📄", docx: "📝", txt: "📃", md: "📋" }
const fileIcon = (name) => FILE_ICON[name.split(".").pop()?.toLowerCase()] ?? "📁"

const PencilIcon = () => (
  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M15.232 5.232l3.536 3.536m-2.036-5.036a2.5 2.5 0 113.536 3.536L6.5 21.036H3v-3.572L16.732 3.732z"/>
  </svg>
)

const TrashIcon = () => (
  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
      d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/>
  </svg>
)

export default function App() {
  const [state, setState] = useState(loadState)
  const activeSession = state.sessions.find(s => s.id === state.activeId) || state.sessions[0]
  const files = activeSession?.files || []
  const sessionId = activeSession?.id

  const [messages, setMessages] = useState(() => activeSession?.messages || [])
  const [editingId, setEditingId] = useState(null)
  const [editName, setEditName]   = useState("")
  const [input, setInput]         = useState("")
  const [isAsking, setIsAsking]   = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [error, setError]         = useState("")
  const bottomRef   = useRef(null)
  const fileRef     = useRef(null)
  const textareaRef = useRef(null)

  // Persist to localStorage whenever state changes
  useEffect(() => {
    try { localStorage.setItem("docchat_state", JSON.stringify(state)) } catch {}
  }, [state])

  // Load messages when switching sessions
  useEffect(() => {
    setMessages(activeSession?.messages || [])
    setInput("")
    setError("")
  }, [state.activeId]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }) }, [messages])

  useEffect(() => {
    if (!textareaRef.current) return
    textareaRef.current.style.height = "auto"
    textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 180) + "px"
  }, [input])

  function newChat() {
    const id = crypto.randomUUID()
    setState(prev => ({
      sessions: [{ id, name: "New chat", files: [], messages: [], createdAt: Date.now() }, ...prev.sessions],
      activeId: id
    }))
  }

  function switchSession(id) {
    if (id === state.activeId) return
    setState(prev => ({ ...prev, activeId: id }))
  }

  function renameSession(id, name) {
    setState(prev => ({
      ...prev,
      sessions: prev.sessions.map(s => s.id === id ? { ...s, name: name || s.name } : s)
    }))
  }

  function deleteSession(id) {
    setState(prev => {
      const remaining = prev.sessions.filter(s => s.id !== id)
      if (!remaining.length) {
        const newId = crypto.randomUUID()
        return { sessions: [{ id: newId, name: "New chat", files: [], messages: [], createdAt: Date.now() }], activeId: newId }
      }
      return { sessions: remaining, activeId: prev.activeId === id ? remaining[0].id : prev.activeId }
    })
  }

  async function handleUpload(e) {
    const fileList = [...e.target.files]; if (!fileList.length) return
    setIsUploading(true); setError("")
    let currentMessages = messages
    for (const file of fileList) {
      try {
        const form = new FormData(); form.append("file", file)
        const r = await fetch(`${API}/upload`, {
          method: "POST", headers: { "x-session-id": sessionId }, body: form
        })
        const d = await r.json()
        if (!r.ok) throw new Error(d.detail || `Failed: ${file.name}`)
        const uploadMsg = { role: "system", content: `${fileIcon(file.name)} **${file.name}** uploaded — ${d.chunks} chunks.` }
        currentMessages = [...currentMessages, uploadMsg]
        setMessages(currentMessages)
        setState(prev => ({
          ...prev,
          sessions: prev.sessions.map(s => s.id === prev.activeId ? { ...s, files: d.files, messages: currentMessages } : s)
        }))
      } catch (err) { setError(err.message) }
    }
    setIsUploading(false); e.target.value = ""
  }

  async function handleSend() {
    if (!input.trim() || isAsking || !files.length) return
    const question = input.trim()
    setInput(""); setError("")

    // Auto-name session from first question
    if (messages.filter(m => m.role === "user").length === 0) {
      const name = question.length > 36 ? question.slice(0, 36) + "…" : question
      setState(prev => ({
        ...prev,
        sessions: prev.sessions.map(s => s.id === prev.activeId ? { ...s, name } : s)
      }))
    }

    const history = messages.filter(m => m.role !== "system")
      .map(m => ({ role: m.role, content: m.content })).slice(-16)
    const withUser = [...messages,
      { role: "user", content: question },
      { role: "assistant", content: "", sources: [], streaming: true }
    ]
    setMessages(withUser)
    setIsAsking(true)

    let streamed = "", sources = [], confidence = null

    try {
      const resp = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-session-id": sessionId },
        body: JSON.stringify({ question, history })
      })
      if (!resp.ok) { const e = await resp.json(); throw new Error(e.detail || "Chat failed") }

      const reader = resp.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ""

      while (true) {
        const { done, value } = await reader.read(); if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split("\n"); buffer = lines.pop()
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue
          try {
            const ev = JSON.parse(line.slice(6))
            if (ev.type === "token") {
              streamed += ev.text
              setMessages(prev => { const u=[...prev]; u[u.length-1]={...u[u.length-1], content: streamed}; return u })
            } else if (ev.type === "done") {
              sources = ev.sources || []
              confidence = ev.confidence ?? null
            } else if (ev.type === "error") {
              throw new Error(ev.message)
            }
          } catch {}
        }
      }

      const final = [...withUser.slice(0,-1), { role: "assistant", content: streamed, sources, confidence, streaming: false }]
      setMessages(final)
      setState(prev => ({
        ...prev,
        sessions: prev.sessions.map(s => s.id === prev.activeId ? { ...s, messages: final } : s)
      }))
    } catch (err) {
      setError(err.message)
      const errMsgs = [...withUser.slice(0,-1), { role: "assistant", content: "Sorry, something went wrong. Please try again.", streaming: false, isError: true, confidence: null }]
      setMessages(errMsgs)
      setState(prev => ({
        ...prev,
        sessions: prev.sessions.map(s => s.id === prev.activeId ? { ...s, messages: errMsgs } : s)
      }))
    } finally { setIsAsking(false) }
  }

  return (
    <div className="flex h-screen bg-[#212121] text-white overflow-hidden font-sans">

      {/* ── Sidebar ── */}
      <aside className="w-64 flex-shrink-0 bg-[#171717] flex flex-col border-r border-white/[0.06]">
        {/* Logo */}
        <div className="px-4 py-4 flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-emerald-500 flex items-center justify-center font-bold text-sm">D</div>
          <div className="leading-tight">
            <p className="text-sm font-semibold tracking-tight">DocChat</p>
            <p className="text-[10px] text-white/40">Gemini 3.8 · LlamaIndex</p>
          </div>
        </div>

        {/* New Chat */}
        <div className="px-3 pb-2">
          <button onClick={newChat}
            className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm text-white/60 hover:bg-white/[0.06] hover:text-white transition-colors">
            <svg className="w-4 h-4 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4"/>
            </svg>
            New chat
          </button>
        </div>

        {/* Session list + documents */}
        <div className="flex-1 overflow-y-auto px-3">
          {state.sessions.length > 0 && (
            <>
              <p className="text-[10px] text-white/30 uppercase tracking-widest px-2 pb-1.5">Chats</p>
              <div className="space-y-0.5">
                {state.sessions.map(sess => (
                  <div key={sess.id}
                    onClick={() => { if (editingId !== sess.id) switchSession(sess.id) }}
                    className={`group flex items-center gap-1 px-2 py-2 rounded-lg cursor-pointer transition-colors
                      ${sess.id === state.activeId
                        ? "bg-white/[0.08] text-white"
                        : "text-white/50 hover:bg-white/[0.04] hover:text-white/70"}`}>
                    <svg className="w-3.5 h-3.5 flex-shrink-0 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                        d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z"/>
                    </svg>
                    {editingId === sess.id ? (
                      <input
                        value={editName}
                        onChange={e => setEditName(e.target.value)}
                        onKeyDown={e => {
                          if (e.key === "Enter" || e.key === "Escape") {
                            renameSession(sess.id, editName.trim())
                            setEditingId(null)
                          }
                        }}
                        onBlur={() => { renameSession(sess.id, editName.trim()); setEditingId(null) }}
                        autoFocus
                        onClick={e => e.stopPropagation()}
                        className="flex-1 bg-transparent outline-none border-b border-white/30 text-xs text-white py-0.5 min-w-0"
                      />
                    ) : (
                      <span className="flex-1 text-xs truncate min-w-0">{sess.name}</span>
                    )}
                    {editingId !== sess.id && (
                      <div className="opacity-0 group-hover:opacity-100 flex items-center gap-0.5 flex-shrink-0 transition-all">
                        <button
                          onClick={e => { e.stopPropagation(); setEditingId(sess.id); setEditName(sess.name) }}
                          className="text-white/40 hover:text-white/70 p-0.5 rounded"
                          title="Rename"
                        >
                          <PencilIcon />
                        </button>
                        <button
                          onClick={e => { e.stopPropagation(); deleteSession(sess.id) }}
                          className="text-white/40 hover:text-red-400 p-0.5 rounded"
                          title="Delete chat"
                        >
                          <TrashIcon />
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}

          {/* Documents for active session */}
          {files.length > 0 && (
            <>
              <p className="text-[10px] text-white/30 uppercase tracking-widest px-2 pt-4 pb-1.5">Documents</p>
              <div className="space-y-0.5">
                {files.map(f => (
                  <div key={f} className="flex items-center gap-2 px-2 py-1.5 rounded-md hover:bg-white/[0.04] group cursor-default">
                    <span className="text-sm">{fileIcon(f)}</span>
                    <span className="text-xs text-white/50 truncate group-hover:text-white/70 transition-colors">{f}</span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {/* Upload */}
        <div className="p-3 border-t border-white/[0.06]">
          <button onClick={() => fileRef.current?.click()} disabled={isUploading}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-sm bg-white/[0.06] hover:bg-white/[0.1] disabled:opacity-40 disabled:cursor-not-allowed transition-colors">
            {isUploading
              ? <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z"/></svg>
              : <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/></svg>
            }
            <span className="text-white/70">{isUploading ? "Uploading…" : "Upload document"}</span>
          </button>
          <p className="text-center text-[10px] text-white/20 mt-1.5">PDF · DOCX · TXT · MD</p>
          <input ref={fileRef} type="file" accept=".pdf,.docx,.txt,.md" multiple className="hidden" onChange={handleUpload}/>
        </div>
      </aside>

      {/* ── Main ── */}
      <div className="flex-1 flex flex-col h-full overflow-hidden">

        {/* Messages */}
        <div className="flex-1 overflow-y-auto">
          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full gap-5 text-center px-6">
              <div className="w-16 h-16 rounded-2xl bg-emerald-500/15 border border-emerald-500/25 flex items-center justify-center text-3xl">📚</div>
              <div>
                <h2 className="text-2xl font-semibold text-white/90">What can I help you find?</h2>
                <p className="text-white/40 text-sm mt-2 max-w-xs">Upload a document from the sidebar and ask anything about it</p>
              </div>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto w-full px-4 py-8 space-y-8">
              {messages.map((msg, i) => {
                if (msg.role === "system") return (
                  <div key={i} className="flex justify-center">
                    <span className="text-[11px] text-white/30 bg-white/[0.04] px-3 py-1 rounded-full">
                      {msg.content.replace(/\*\*/g, "")}
                    </span>
                  </div>
                )

                if (msg.role === "user") return (
                  <div key={i} className="flex justify-end">
                    <div className="max-w-[80%] bg-[#2f2f2f] text-white/90 rounded-2xl rounded-tr-sm px-4 py-3 text-sm leading-relaxed">
                      {msg.content}
                    </div>
                  </div>
                )

                // assistant
                const isStreaming = msg.streaming && i === messages.length - 1
                return (
                  <div key={i} className="flex gap-3 items-start">
                    <div className="w-7 h-7 rounded-full bg-emerald-500 flex-shrink-0 flex items-center justify-center text-xs font-bold">G</div>
                    <div className="flex-1 min-w-0 pt-0.5">
                      {(!msg.content && isStreaming) ? (
                        <div className="flex gap-1 items-center h-5">
                          {[0,1,2].map(j => (
                            <span key={j} className="w-1.5 h-1.5 bg-white/30 rounded-full animate-bounce"
                              style={{ animationDelay: `${j * 0.15}s` }}/>
                          ))}
                        </div>
                      ) : (
                        <div className={`text-sm leading-relaxed text-white/85 ${msg.isError ? "text-red-400" : ""}`}>
                          <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
                            p: ({children}) => <p className="mb-3 last:mb-0">{children}</p>,
                            ul: ({children}) => <ul className="list-disc ml-4 mb-3 space-y-1">{children}</ul>,
                            ol: ({children}) => <ol className="list-decimal ml-4 mb-3 space-y-1">{children}</ol>,
                            li: ({children}) => <li className="text-white/80">{children}</li>,
                            h1: ({children}) => <h1 className="text-lg font-semibold mb-2 mt-4 first:mt-0">{children}</h1>,
                            h2: ({children}) => <h2 className="text-base font-semibold mb-2 mt-4 first:mt-0">{children}</h2>,
                            h3: ({children}) => <h3 className="text-sm font-semibold mb-1 mt-3 first:mt-0">{children}</h3>,
                            strong: ({children}) => <strong className="font-semibold text-white">{children}</strong>,
                            code: ({inline, children}) =>
                              inline
                                ? <code className="bg-black/40 text-emerald-300 px-1.5 py-0.5 rounded text-xs font-mono">{children}</code>
                                : <pre className="bg-black/40 border border-white/10 rounded-xl p-4 overflow-x-auto my-3 text-xs font-mono text-white/70 leading-relaxed"><code>{children}</code></pre>,
                            blockquote: ({children}) => <blockquote className="border-l-2 border-emerald-500/50 pl-3 my-2 text-white/60 italic">{children}</blockquote>,
                            table: ({children}) => <div className="overflow-x-auto my-3"><table className="text-xs border-collapse w-full">{children}</table></div>,
                            th: ({children}) => <th className="border border-white/10 px-3 py-1.5 bg-white/5 font-semibold text-left">{children}</th>,
                            td: ({children}) => <td className="border border-white/10 px-3 py-1.5">{children}</td>,
                          }}>
                            {msg.content}
                          </ReactMarkdown>
                        </div>
                      )}
                      {(msg.confidence != null || msg.sources?.length > 0) && (
                        <div className="flex flex-wrap items-center gap-2 mt-3">
                          {msg.confidence != null && (
                            <span className={`text-[10px] px-2 py-0.5 rounded-full border font-medium ${
                              msg.confidence >= 0.6
                                ? "text-emerald-400 border-emerald-500/30 bg-emerald-500/10"
                                : msg.confidence >= 0.4
                                ? "text-yellow-400 border-yellow-500/30 bg-yellow-500/10"
                                : "text-orange-400 border-orange-500/30 bg-orange-500/10"
                            }`}>
                              ● {msg.confidence >= 0.6 ? "High" : msg.confidence >= 0.4 ? "Medium" : "Low"} confidence
                            </span>
                          )}
                          {msg.sources?.map(s => (
                            <span key={s} className="flex items-center gap-1 text-[11px] text-white/35 hover:text-white/50 transition-colors">
                              <span>📎</span>{s}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )
              })}
              <div ref={bottomRef}/>
            </div>
          )}
        </div>

        {/* Input bar */}
        <div className="px-4 pb-5 pt-2">
          <div className="max-w-3xl mx-auto">
            {error && <p className="text-xs text-red-400 mb-2 px-1">{error}</p>}
            <div className="flex items-end gap-2 bg-[#2f2f2f] rounded-2xl px-4 py-3 border border-white/[0.06] focus-within:border-white/20 transition-colors">
              {/* attach */}
              <button onClick={() => fileRef.current?.click()} title="Upload document"
                className="text-white/30 hover:text-white/60 transition-colors mb-0.5 flex-shrink-0">
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15.172 7l-6.586 6.586a2 2 0 102.828 2.828l6.414-6.586a4 4 0 00-5.656-5.656l-6.415 6.585a6 6 0 108.486 8.486L20.5 13"/>
                </svg>
              </button>
              <textarea ref={textareaRef} value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend() }}}
                placeholder={files.length ? "Ask anything about your documents…" : "Upload a document to get started…"}
                disabled={!files.length || isAsking} rows={1}
                className="flex-1 bg-transparent resize-none outline-none text-sm text-white/90 placeholder-white/25 disabled:opacity-40 max-h-[180px] leading-relaxed"
              />
              {/* send */}
              <button onClick={handleSend}
                disabled={!input.trim() || !files.length || isAsking}
                className="w-8 h-8 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-25 disabled:cursor-not-allowed flex items-center justify-center transition-colors flex-shrink-0 mb-0.5">
                {isAsking
                  ? <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z"/></svg>
                  : <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
                }
              </button>
            </div>
            <p className="text-center text-[11px] text-white/15 mt-2">DocChat answers from your documents only · Shift+Enter for new line</p>
          </div>
        </div>

      </div>
    </div>
  )
}
