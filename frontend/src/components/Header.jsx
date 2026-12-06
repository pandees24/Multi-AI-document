import React from 'react';

export default function Header({ systemHealth }) {
  const isHealthy = systemHealth && systemHealth.status === 'healthy';

  return (
    <header className="app-header">
      <div className="header-title-group">
        <h1>
          <span>💼</span> Multimodal Financial Document Assistant
        </h1>
        <p>Grounded financial extraction, selective OCR & audit-traceable RAG</p>
      </div>

      <div className="header-badge-group">
        {systemHealth && (
          <>
            <span className={`status-pill ${isHealthy ? 'online' : 'offline'}`}>
              <span style={{ fontSize: '0.65rem' }}>●</span>
              {isHealthy ? 'Service Online' : 'Service Offline'}
            </span>
            <span className="model-badge" title="Active Gemini Model">
              🤖 {systemHealth.gemini_model || 'gemini-3.5-flash'}
            </span>
            <span className="model-badge" title="Local CPU Embedding Model">
              ⚡ {systemHealth.embedding_model || 'all-MiniLM-L6-v2'}
            </span>
          </>
        )}
      </div>
    </header>
  );
}

