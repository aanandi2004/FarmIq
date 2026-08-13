import React from 'react'

const Section = ({ title, items, tone }) => {
  if (!items || !items.length) return null
  return (
    <div className="treat-section">
      <div className={`treat-title ${tone || ''}`}>{title}</div>
      <ul>
        {items.map((t, i) => (
          <li key={i} dangerouslySetInnerHTML={{ __html: t }} />
        ))}
      </ul>
    </div>
  )
}

export default function TreatmentPanel({ treatment }) {
  if (!treatment) {
    return (
      <div className="section-card">
        <h3>Treatment information</h3>
        <p className="muted">No treatment information available for this result.</p>
      </div>
    )
  }
  return (
    <div className="section-card">
      <h3>Treatment & management <span className="tag info">Informational</span></h3>
      <Section title="🌱 Organic / low-input management" items={treatment.organic_treatment} tone="organic" />
      <Section title="🧪 Chemical / registered products" items={treatment.chemical_control} tone="chemical" />
      <Section title="🛡️ Prevention and cultural practices" items={treatment.prevention} tone="prevention" />
      <Section title="💧 Environmental management" items={treatment.environmental_management} tone="env" />
      <div className="disclaimer-box">
        <strong>Disclaimer.</strong> {treatment.disclaimer}
      </div>
    </div>
  )
}
