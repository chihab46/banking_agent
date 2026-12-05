import React, { useEffect, useRef, useState } from 'react';
import Icon from './Icon.jsx';

function formatElapsed(seconds) {
  return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

function PendingReply({ startedAt }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    function update() { setElapsed(Math.max(0, Math.floor((Date.now() - Date.parse(startedAt)) / 1000))); }
    update();
    const interval = setInterval(update, 1000);
    return () => clearInterval(interval);
  }, [startedAt]);
  return <div className="pending-reply" role="status">
    <span className="thinking-dots" aria-hidden="true"><i /><i /><i /></span>
    <span>{elapsed > 45 ? 'Your agent is still working' : 'Your agent is working'}<span className="elapsed">{formatElapsed(elapsed)}</span></span>
  </div>;
}

export default function ChatPane({ messages, draft, setDraft, onSend, busy, startedAt, error, resultError, onRetry, ready }) {
  const bottom = useRef(null);
  const textarea = useRef(null);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block: 'nearest' }); }, [messages.length, busy, resultError]);

  async function submit(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || busy || !ready) return;
    if (await onSend(text)) setDraft('');
    textarea.current?.focus();
  }

  return <section className="chat-pane" aria-labelledby="conversation-heading">
    <header className="pane-heading"><h1 id="conversation-heading">Conversation</h1><span>Darija · العربية · Français</span></header>
    <div className={`chat-scroll ${messages.length ? '' : 'is-empty'}`} role="log" aria-label="Conversation messages" aria-live="polite" aria-relevant="additions">
      {messages.length === 0 ? <div className="welcome">
        <Icon name="shield" size={132} />
        <h2>A little clarity. A lot of reassurance.</h2>
        <p>Describe what happened. Your banking agent will take it from here.</p>
        <div className="starters">
          {["I lost my card", "My transfer failed", "عملية ما درتهاش"].map((text) => <button key={text} disabled={busy || !ready} onClick={() => { setDraft(text); textarea.current?.focus(); }} dir="auto">{text}</button>)}
        </div>
      </div> : <div className="message-list">
        {messages.map((message) => <article key={message.id} className={`message ${message.role}`}>
          <div className="message-meta"><span>{message.role === 'assistant' ? 'Darija Bank' : 'You'}</span><time dateTime={message.at}>{new Date(message.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</time></div>
          <p dir="auto">{message.content}</p>
        </article>)}
        {busy && startedAt ? <PendingReply startedAt={startedAt} /> : null}
        {resultError ? <div className="message-error" role="alert"><strong>The agent could not finish this message.</strong><p>{resultError.message}</p><button onClick={() => { setDraft(resultError.text); textarea.current?.focus(); }}>Edit and retry <Icon name="arrow" size={16} /></button></div> : null}
        <div ref={bottom} />
      </div>}
    </div>
    {error ? <div className="connection-error" role="alert"><span>{error}</span><button type="button" onClick={onRetry}><Icon name="refresh" size={16} />Reconnect</button></div> : null}
    <form className="composer-form" onSubmit={submit}>
      <div className="composer">
        <textarea ref={textarea} value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); e.currentTarget.form.requestSubmit(); }
        }} placeholder={ready ? 'Tell us what happened…' : 'Connecting to your agent…'} aria-label="Message to your banking agent" dir="auto" maxLength={8000} rows={2} disabled={!ready || busy} />
        <button className="send-button" type="submit" disabled={!ready || busy || !draft.trim()} aria-label="Send message"><Icon name="send" size={26} /></button>
      </div>
      <p className="composer-hint"><span>Enter to send · Shift + Enter for a new line</span><span>{draft.length > 7000 ? `${draft.length}/8000` : ''}</span></p>
    </form>
  </section>;
}
