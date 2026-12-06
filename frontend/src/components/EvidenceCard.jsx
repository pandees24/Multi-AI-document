import React, { useState } from 'react';

export default function EvidenceCard({ sources, evidenceStatus, isGrounded, validationNotes }) {
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (!sources || sources.length === 0) {
    return (
      <div className="evidence-section">
        <div style={{ fontSize: '0.75rem', color: '#f59e0b', fontWeight: 600 }}>
          ⚠️ No document passages met the relevance threshold.
        </div>
      </div>
    );
  }

  const isInsufficient = evidenceStatus === 'INSUFFICIENT' || evidenceStatus === 'LOW';

  const toggleExpand = (idx) => {
    setExpandedIndex(expandedIndex === idx ? null : idx);
  };

  return (
    <div className="evidence-section">
      <div className="evidence-header">
        <span>CITED EVIDENCE PASSAGES ({sources.length})</span>
        <span
          style={{
            fontSize: '0.675rem',
            padding: '0.1rem 0.45rem',
            borderRadius: '4px',
            background: isInsufficient ? '#fef3c7' : '#ecfdf5',
            color: isInsufficient ? '#92400e' : '#065f46',
            border: `1px solid ${isInsufficient ? '#fde68a' : '#a7f3d0'}`,
          }}
        >
          {evidenceStatus} QUALITY
        </span>
        {isGrounded ? (
          <span
            style={{
              fontSize: '0.675rem',
              padding: '0.1rem 0.45rem',
              borderRadius: '4px',
              background: '#ecfdf5',
              color: '#065f46',
            }}
          >
            ✓ Grounded
          </span>
        ) : (
          <span
            style={{
              fontSize: '0.675rem',
              padding: '0.1rem 0.45rem',
              borderRadius: '4px',
              background: '#fef2f2',
              color: '#991b1b',
            }}
          >
            ⚠️ Review Claims
          </span>
        )}
      </div>

      {sources.map((src, idx) => {
        const isExpanded = expandedIndex === idx;

        return (
          <div key={idx} className="evidence-card">
            <div className="evidence-card-header" onClick={() => toggleExpand(idx)}>
              <span>
                📄 <span className="evidence-filename">{src.filename}</span> • Page {src.page}
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                <span className="evidence-score" title="Relevance Score">
                  sim: {(src.relevance_score || 0).toFixed(3)}
                </span>
                <span style={{ fontSize: '0.7rem', color: '#64748b' }}>
                  {isExpanded ? '▲ Hide' : '▼ Show'}
                </span>
              </div>
            </div>

            {isExpanded && (
              <div className="evidence-passage">
                {src.passage}
              </div>
            )}
          </div>
        );
      })}

      {validationNotes && validationNotes.length > 0 && (
        <div style={{ marginTop: '0.4rem', fontSize: '0.725rem', color: '#64748b' }}>
          {validationNotes.map((note, nIdx) => (
            <div key={nIdx}>ℹ️ {note}</div>
          ))}
        </div>
      )}
    </div>
  );
}

