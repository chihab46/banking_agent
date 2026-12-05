import React from 'react';
import Icon from './Icon.jsx';

export default function ScenarioRail({ scenarios, selected, onSelect, disabled }) {
  return <aside className="scenario-rail" aria-labelledby="scenarios-heading">
    <div>
      <h2 id="scenarios-heading">Demo scenarios</h2>
      <p className="rail-intro">Start with a verified synthetic customer.</p>
      <div className="scenario-list">
        {scenarios.map((scenario) => <button key={scenario.id} className={`scenario ${selected === scenario.id ? 'selected' : ''}`} onClick={() => onSelect(scenario)} disabled={disabled} aria-pressed={selected === scenario.id}>
          <Icon name={scenario.icon} size={32} />
          <span><strong>{scenario.title}</strong><span>{scenario.customer} · {scenario.language}</span></span>
        </button>)}
      </div>
    </div>
    <p className="rail-note"><Icon name="info" size={18} /><span>Simulated bank · No real accounts</span></p>
  </aside>;
}
