import React from 'react';

export default function ErrorBanner({ error, onRetry, onDismiss }) {
  if (!error) return null;

  const is503 = error.status === 503 || (error.message && error.message.includes('busy'));

  return (
    <div className="error-banner">
      <div className="error-banner-content">
        <span>⚠️</span>
        <div>
          <strong>{is503 ? 'AI Service Busy' : 'Error'}</strong>: {error.message || error.detail || 'An unexpected error occurred.'}
        </div>
      </div>

      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
        {onRetry && (
          <button className="error-retry-btn" onClick={onRetry}>
            🔄 Retry
          </button>
        )}
        {onDismiss && (
          <button
            onClick={onDismiss}
            style={{
              background: 'none',
              border: 'none',
              color: '#991b1b',
              cursor: 'pointer',
              fontSize: '1rem',
              fontWeight: 700,
              padding: '0 0.25rem',
            }}
          >
            ✕
          </button>
        )}
      </div>
    </div>
  );
}

