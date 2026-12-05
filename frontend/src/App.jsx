import React, { useState } from 'react';
import useConversation from './useConversation.js';
import ScenarioRail from './components/ScenarioRail.jsx';
import ChatPane from './components/ChatPane.jsx';
import IncidentPanel from './components/IncidentPanel.jsx';

export default function App() {
  const { info, session, error, send, reset, retry, busy } = useConversation();
  const [draft, setDraft] = useState('');
  const [selected, setSelected] = useState(null);

  async function newConversation() {
    if (await reset()) { setDraft(''); setSelected(null); }
  }

  async function selectScenario(scenario) {
    if (session?.messages.length && !await reset()) return;
    setSelected(scenario.id);
    setDraft(scenario.text);
    document.querySelector('textarea')?.focus();
  }

  return <div className="app-shell">
    <header className="app-header">
      <a className="wordmark" href="/" aria-label="Darija Bank workspace"><span className="brand-diamond" aria-hidden="true" />Darija Bank</a>
      <span className="workspace-label">Agent workspace</span>
      <div className="header-actions"><span className="model-status" title={info?.model?.name || 'Connecting to the agent'}><span className={`connection-dot ${info ? 'connected' : ''}`} />{info?.model?.label || 'Connecting'}</span><button className="new-conversation" onClick={newConversation} disabled={busy || !session}>New conversation</button></div>
    </header>
    <main className="workspace">
      <ScenarioRail scenarios={info?.scenarios || []} selected={selected} onSelect={selectScenario} disabled={busy || !session} />
      <ChatPane messages={session?.messages || []} draft={draft} setDraft={setDraft} onSend={send} busy={busy} startedAt={session?.started_at} error={error} resultError={session?.error} onRetry={retry} ready={!!session} />
      <IncidentPanel result={session?.result} actions={session?.actions || []} busy={busy} />
    </main>
    <footer className="app-footer">Bank actions are simulated for this demo.</footer>
  </div>;
}
