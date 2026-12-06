import React from 'react';

export default function ExtractedInfoPanel({ activeDoc, extraction }) {
  if (!activeDoc) {
    return (
      <aside className="info-panel">
        <div className="info-panel-header">
          <div className="info-panel-title">Financial Details</div>
          <div className="info-panel-subtitle">Select a document from sidebar to inspect</div>
        </div>
        <div style={{ padding: '2rem 1rem', textAlign: 'center', color: '#94a3b8', fontSize: '0.85rem' }}>
          👈 Click on any uploaded document in the sidebar to review its extracted financial fields and line items.
        </div>
      </aside>
    );
  }

  const formatCurrency = (val, currency) => {
    if (val === null || val === undefined) return null;
    const curr = currency || '$';
    return `${curr} ${Number(val).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  };

  const renderValue = (val, isCurrency = false) => {
    if (val === null || val === undefined || val === '') {
      return <span className="field-value null-value">Not found</span>;
    }
    if (isCurrency) {
      return <span className="field-value">{formatCurrency(val, extraction?.currency)}</span>;
    }
    return <span className="field-value">{String(val)}</span>;
  };

  return (
    <aside className="info-panel">
      <div className="info-panel-header">
        <div className="info-panel-title">Extracted Details</div>
        <div className="info-panel-subtitle" title={activeDoc.filename}>
          {activeDoc.filename}
        </div>
      </div>

      {!extraction ? (
        <div style={{ padding: '2rem 1rem', textAlign: 'center', color: '#94a3b8', fontSize: '0.825rem' }}>
          No structured extraction available for this document.
        </div>
      ) : (
        <>
          <div className="fields-grid">
            <div className="field-row">
              <span className="field-label">Vendor</span>
              {renderValue(extraction.vendor)}
            </div>
            <div className="field-row">
              <span className="field-label">Invoice / Receipt #</span>
              {renderValue(extraction.invoice_number)}
            </div>
            <div className="field-row">
              <span className="field-label">Date</span>
              {renderValue(extraction.date)}
            </div>
            <div className="field-row">
              <span className="field-label">Currency</span>
              {renderValue(extraction.currency)}
            </div>
            <div className="field-row">
              <span className="field-label">Subtotal</span>
              {renderValue(extraction.subtotal, true)}
            </div>
            <div className="field-row">
              <span className="field-label">Tax</span>
              {renderValue(extraction.tax, true)}
            </div>
            <div className="field-row" style={{ borderBottom: '2px solid #cbd5e1', paddingTop: '0.2rem' }}>
              <span className="field-label" style={{ fontWeight: 700, color: '#0f172a' }}>Total Amount</span>
              {renderValue(extraction.total, true)}
            </div>
          </div>

          {/* Line Items Table */}
          <div className="items-table-container">
            <div className="items-table-title">Line Items ({extraction.line_items?.length || 0})</div>
            {(!extraction.line_items || extraction.line_items.length === 0) ? (
              <div style={{ color: '#94a3b8', fontSize: '0.8rem', fontStyle: 'italic' }}>
                No itemized rows found.
              </div>
            ) : (
              <table className="items-table">
                <thead>
                  <tr>
                    <th>Description</th>
                    <th style={{ textAlign: 'right' }}>Qty</th>
                    <th style={{ textAlign: 'right' }}>Rate</th>
                    <th style={{ textAlign: 'right' }}>Total</th>
                  </tr>
                </thead>
                <tbody>
                  {extraction.line_items.map((item, idx) => (
                    <tr key={idx}>
                      <td>{item.description || '—'}</td>
                      <td className="num">{item.quantity !== null && item.quantity !== undefined ? item.quantity : '—'}</td>
                      <td className="num">{item.unit_price !== null && item.unit_price !== undefined ? `$${item.unit_price.toFixed(2)}` : '—'}</td>
                      <td className="num">{item.total_price !== null && item.total_price !== undefined ? `$${item.total_price.toFixed(2)}` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {/* Source Snippets View */}
          {extraction.source_snippets && Object.keys(extraction.source_snippets).length > 0 && (
            <div style={{ padding: '0 1rem 1.5rem 1rem' }}>
              <div className="items-table-title">Verbatim Source Snippets</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                {Object.entries(extraction.source_snippets).map(([key, snippet]) => {
                  if (!snippet) return null;
                  return (
                    <div
                      key={key}
                      style={{
                        background: '#f8fafc',
                        border: '1px solid #e2e8f0',
                        borderRadius: '4px',
                        padding: '0.4rem 0.5rem',
                        fontSize: '0.725rem',
                      }}
                    >
                      <span style={{ fontWeight: 600, color: '#475569', textTransform: 'capitalize' }}>
                        {key.replace('_', ' ')}:
                      </span>{' '}
                      <span style={{ fontStyle: 'italic', color: '#1e293b' }}>"{snippet}"</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}
    </aside>
  );
}

