import React from 'react';
import Icon from './Icon.jsx';

const fields = [['full_name', 'Full name'], ['cin', 'CIN'], ['phone', 'Phone'], ['incident_type', 'Incident'], ['incident_date', 'Date'], ['card_last4', 'Card'], ['amount_mad', 'Amount'], ['city', 'City']];
const incidentNames = { lost_card: 'Lost card', stolen_card: 'Stolen card', card_swallowed_atm: 'ATM retained card', unrecognized_transaction: 'Unrecognized transaction', failed_transfer: 'Failed transfer' };

function fieldValue(key, value) {
  if (value === null || value === undefined) return '–';
  if (key === 'incident_type') return incidentNames[value] || value;
  if (key === 'amount_mad') return `${new Intl.NumberFormat('fr-MA', { maximumFractionDigits: 2 }).format(value)} MAD`;
  if (key === 'card_last4') return `•••• ${value}`;
  return String(value);
}

function describeAction({ tool, result }) {
  if (tool === 'find_customer') return { title: result.found ? 'Customer found' : 'Customer not found', detail: 'Bank customer lookup', ok: !!result.found, icon: 'bank' };
  if (tool === 'block_card') return { title: result.ok ? (result.already_blocked ? 'Card already blocked' : 'Card blocked') : 'Card blocking failed', detail: result.blocked ? `Card ending ${result.blocked}` : 'Card protection', ok: !!result.ok, icon: 'lock' };
  if (tool === 'create_ticket') return { title: result.ok ? 'Incident registered' : 'Ticket creation failed', detail: result.ticket_id || 'Incident ticket', ok: !!result.ok, icon: 'check' };
  if (tool === 'escalate_to_human') return { title: result.ok ? 'Sent to an advisor' : 'Handoff failed', detail: result.escalation_id || 'Human handoff', ok: !!result.ok, icon: 'arrow' };
  return { title: tool, detail: '', ok: false, icon: 'info' };
}

export default function IncidentPanel({ result, actions, busy }) {
  const declaration = result?.declaration;
  const collected = fields.filter(([key]) => declaration?.fields?.[key] != null).length;
  const status = result?.handed_off ? 'Sent to an advisor' : result?.ticket_id ? 'Incident registered' : declaration?.status === 'out_of_scope' ? 'Banking incidents only' : declaration ? 'Collecting details' : 'Waiting for a message';
  const verification = result?.verification || 'pending';
  return <aside className="incident-panel" aria-labelledby="incident-heading">
    <div className="incident-body">
    <div>
      <h2 id="incident-heading">Incident details</h2>
      <div className={`incident-status ${result?.ticket_id ? 'success' : ''}`} role="status"><span className={`status-dot ${busy ? 'pulsing' : ''}`} />{busy ? 'Processing your message' : status}</div>
      <dl className="field-list">{fields.map(([key, label]) => <div key={key} className={declaration?.fields?.[key] != null ? 'has-value' : ''}><dt>{label}:</dt><dd dir="auto">{fieldValue(key, declaration?.fields?.[key])}</dd></div>)}</dl>
      <div className="collection-progress"><span>{collected} {collected === 1 ? 'field' : 'fields'} collected</span><div className="progress-track" role="progressbar" aria-label="Collected fields" aria-valuemin={0} aria-valuemax={8} aria-valuenow={collected}><span style={{ width: `${collected / 8 * 100}%` }} /></div></div>
    </div>
    <section className="activity-section" aria-labelledby="activity-heading">
      <h2 id="activity-heading">Bank activity</h2>
      {actions.length ? <ol className="activity-list">{actions.map((action) => {
        const description = describeAction(action);
        return <li key={action.id} className={description.ok ? 'action-success' : 'action-failure'}><span className="action-icon"><Icon name={description.icon} size={19} /></span><div><strong>{description.title}</strong><span>{description.detail}</span></div></li>;
      })}</ol> : <div className="activity-empty"><Icon name="bank" size={46} /><p>Verified actions will appear here.</p></div>}
      {declaration ? <details className="raw-state"><summary>View declaration JSON</summary><pre dir="ltr">{JSON.stringify({ ...declaration, verification, ticket_id: result.ticket_id }, null, 2)}</pre></details> : null}
    </section>
    </div>
    <p className={`identity-note ${verification}`}><Icon name={verification === 'verified' ? 'check' : 'info'} size={19} /><span>{verification === 'verified' ? 'Identity verified' : verification === 'failed' ? 'Identity needs verification' : 'Identity not checked'}</span></p>
  </aside>;
}
