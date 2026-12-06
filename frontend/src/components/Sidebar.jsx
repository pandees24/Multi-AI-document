import React, { useRef, useState } from 'react';

export default function Sidebar({
  documents,
  selectedDocIds,
  onToggleDocSelection,
  onSelectAllDocs,
  activeDocId,
  onSetActiveDoc,
  onUploadFiles,
  onDeleteDocument,
  isUploading,
}) {
  const fileInputRef = useRef(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onUploadFiles(e.dataTransfer.files);
    }
  };

  const handleFileInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      onUploadFiles(e.target.files);
      e.target.value = '';
    }
  };

  const formatFileSize = (bytes) => {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`;
  };

  const allSelected = documents.length > 0 && selectedDocIds.length === documents.length;

  return (
    <aside className="sidebar">
      {/* Upload Section */}
      <div className="sidebar-section">
        <div className="sidebar-title">Upload Documents</div>
        <div
          className={`dropzone ${isDragOver ? 'active' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <div className="dropzone-icon">📁</div>
          <p>
            {isUploading ? (
              <span>Uploading & Processing...</span>
            ) : (
              <>
                Drag & drop PDFs or receipts, or <span>browse</span>
              </>
            )}
          </p>
          <p style={{ fontSize: '0.7rem', color: '#94a3b8', marginTop: '0.2rem' }}>
            Supported: .pdf, .png, .jpg (Max 10 MB)
          </p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.png,.jpg,.jpeg"
            style={{ display: 'none' }}
            onChange={handleFileInputChange}
            disabled={isUploading}
          />
        </div>
      </div>

      {/* Document Library Section */}
      <div className="sidebar-section" style={{ paddingBottom: '0.5rem' }}>
        <div className="sidebar-title">
          <span>Documents ({documents.length})</span>
          {documents.length > 0 && (
            <button
              onClick={() => onSelectAllDocs(!allSelected)}
              style={{
                background: 'none',
                border: 'none',
                color: '#2563eb',
                cursor: 'pointer',
                fontSize: '0.725rem',
                fontWeight: 600,
              }}
            >
              {allSelected ? 'Deselect All' : 'Select All'}
            </button>
          )}
        </div>
      </div>

      {/* Document List */}
      <ul className="doc-list">
        {documents.length === 0 ? (
          <li style={{ padding: '1.5rem', textAlign: 'center', color: '#94a3b8', fontSize: '0.8rem' }}>
            No documents uploaded yet. Upload sample invoices to get started.
          </li>
        ) : (
          documents.map((doc) => {
            const isChecked = selectedDocIds.includes(doc.id);
            const isActive = activeDocId === doc.id;

            return (
              <li
                key={doc.id}
                className={`doc-item ${isActive ? 'selected' : ''}`}
                onClick={() => onSetActiveDoc(doc.id)}
              >
                <input
                  type="checkbox"
                  className="doc-checkbox"
                  checked={isChecked}
                  onChange={(e) => {
                    e.stopPropagation();
                    onToggleDocSelection(doc.id);
                  }}
                  title="Include in Chat RAG Search"
                />
                <div className="doc-info">
                  <div className="doc-name" title={doc.filename}>
                    {doc.filename}
                  </div>
                  <div className="doc-meta">
                    {formatFileSize(doc.size_bytes)} • {doc.page_count} p • {doc.chunk_count} chunks
                  </div>
                  <div>
                    <span className={`doc-status-badge ${doc.status === 'processed' ? 'processed' : 'error'}`}>
                      {doc.status === 'processed' ? 'Indexed & Extracted' : doc.status}
                    </span>
                  </div>
                </div>
                <button
                  className="doc-delete-btn"
                  title="Remove Document"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteDocument(doc.id);
                  }}
                >
                  ✕
                </button>
              </li>
            );
          })
        )}
      </ul>
    </aside>
  );
}

