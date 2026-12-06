import React, { useEffect, useState } from 'react';
import Header from './components/Header';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import ExtractedInfoPanel from './components/ExtractedInfoPanel';
import ErrorBanner from './components/ErrorBanner';
import {
  fetchHealth,
  fetchDocuments,
  uploadFiles,
  deleteDocument,
  fetchDocumentExtraction,
  sendChatMessage,
  clearChatHistory,
} from './api';

export default function App() {
  const [systemHealth, setSystemHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [activeDocId, setActiveDocId] = useState(null);
  const [activeExtraction, setActiveExtraction] = useState(null);
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState(null);

  // 1. Initial Load: Health & Documents
  const loadInitialData = async () => {
    try {
      const health = await fetchHealth();
      setSystemHealth(health);
    } catch (err) {
      console.warn('Backend offline or health check failed:', err);
    }

    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
      if (docs.length > 0 && !activeDocId) {
        setActiveDocId(docs[0].id);
      }
    } catch (err) {
      console.warn('Failed to fetch initial documents:', err);
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  // 2. Load extraction whenever activeDocId changes
  useEffect(() => {
    if (!activeDocId) {
      setActiveExtraction(null);
      return;
    }
    const loadExtraction = async () => {
      try {
        const ext = await fetchDocumentExtraction(activeDocId);
        setActiveExtraction(ext);
      } catch (err) {
        console.error('Failed to load extraction:', err);
        setActiveExtraction(null);
      }
    };
    loadExtraction();
  }, [activeDocId]);

  // 3. Upload handler
  const handleUploadFiles = async (files) => {
    setIsUploading(true);
    setError(null);
    try {
      const result = await uploadFiles(files);
      const docs = await fetchDocuments();
      setDocuments(docs);

      // Select newly uploaded document
      if (result.uploaded && result.uploaded.length > 0) {
        const firstSuccess = result.uploaded.find((u) => u.id !== 'error');
        if (firstSuccess) {
          setActiveDocId(firstSuccess.id);
        }
      }
    } catch (err) {
      setError({
        status: err.status,
        message: err.message || 'File upload failed. Please verify file format and size.',
        retryAction: () => handleUploadFiles(files),
      });
    } finally {
      setIsUploading(false);
    }
  };

  // 4. Delete document handler
  const handleDeleteDocument = async (docId) => {
    setError(null);
    try {
      await deleteDocument(docId);
      const updated = documents.filter((d) => d.id !== docId);
      setDocuments(updated);
      setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
      if (activeDocId === docId) {
        setActiveDocId(updated.length > 0 ? updated[0].id : null);
      }
    } catch (err) {
      setError({
        status: err.status,
        message: err.message || 'Failed to delete document.',
      });
    }
  };

  // 5. Toggle Document Selection for Chat RAG filter
  const handleToggleDocSelection = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSelectAllDocs = (select) => {
    if (select) {
      setSelectedDocIds(documents.map((d) => d.id));
    } else {
      setSelectedDocIds([]);
    }
  };

  // 6. Send Chat Message
  const handleSendMessage = async (questionText) => {
    setError(null);
    const userMessage = { role: 'user', content: questionText };
    const newHistory = [...messages, userMessage];
    setMessages(newHistory);
    setIsLoading(true);

    // Format short history for API (last 4 turns)
    const apiHistory = newHistory.slice(-4).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    try {
      const response = await sendChatMessage(
        questionText,
        selectedDocIds.length > 0 ? selectedDocIds : null,
        apiHistory
      );

      const assistantMessage = {
        role: 'assistant',
        content: response.answer,
        sources: response.sources,
        evidenceStatus: response.evidence_status,
        isGrounded: response.is_grounded,
        citationsValid: response.citations_valid,
        hasUnconfirmedClaims: response.has_unconfirmed_claims,
        validationNotes: response.validation_notes,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      setError({
        status: err.status,
        message: err.message || 'AI service error while generating answer.',
        retryAction: () => handleSendMessage(questionText),
      });
    } finally {
      setIsLoading(false);
    }
  };

  // 7. Clear Conversation
  const handleClearChat = async () => {
    try {
      await clearChatHistory();
    } catch (err) {
      console.warn('Server clear notice error:', err);
    }
    setMessages([]);
    setError(null);
  };

  const activeDoc = documents.find((d) => d.id === activeDocId) || null;

  return (
    <div className="app-container">
      <Header systemHealth={systemHealth} />

      {error && (
        <ErrorBanner
          error={error}
          onRetry={error.retryAction}
          onDismiss={() => setError(null)}
        />
      )}

      <main className="main-layout">
        <Sidebar
          documents={documents}
          selectedDocIds={selectedDocIds}
          onToggleDocSelection={handleToggleDocSelection}
          onSelectAllDocs={handleSelectAllDocs}
          activeDocId={activeDocId}
          onSetActiveDoc={setActiveDocId}
          onUploadFiles={handleUploadFiles}
          onDeleteDocument={handleDeleteDocument}
          isUploading={isUploading}
        />

        <ChatArea
          messages={messages}
          isLoading={isLoading}
          onSendMessage={handleSendMessage}
          onClearChat={handleClearChat}
          selectedDocCount={selectedDocIds.length}
          totalDocCount={documents.length}
        />

        <ExtractedInfoPanel
          activeDoc={activeDoc}
          extraction={activeExtraction}
        />
      </main>
    </div>
  );
}

