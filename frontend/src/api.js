/**
 * API client for Multimodal Financial Document Assistant backend.
 */

const API_BASE_URL = 'http://127.0.0.1:8000';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE_URL}/documents`);
  if (!res.ok) throw new Error('Failed to load documents');
  return res.json();
}

export async function uploadFiles(files) {
  const formData = new FormData();
  for (let i = 0; i < files.length; i++) {
    formData.append('files', files[i]);
  }

  const res = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: 'POST',
    body: formData,
  });

  const data = await res.json().catch(() => ({}));

  if (!res.ok) {
    const errorMsg = data.detail || `Upload failed with status ${res.status}`;
    const err = new Error(errorMsg);
    err.status = res.status;
    err.detail = errorMsg;
    throw err;
  }

  return data;
}

export async function deleteDocument(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || 'Failed to delete document');
  }
  return res.json();
}

export async function fetchDocumentExtraction(docId) {
  const res = await fetch(`${API_BASE_URL}/documents/${docId}/extraction`);
  if (!res.ok) throw new Error('Failed to load extraction details');
  return res.json();
}

export async function sendChatMessage(question, documentIds = null, history = []) {
  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      document_ids: documentIds && documentIds.length > 0 ? documentIds : null,
      history,
    }),
  });

  const data = await res.json().catch(() => ({}));

  if (!res.ok) {
    const err = new Error(data.detail || `Chat request failed with status ${res.status}`);
    err.status = res.status;
    err.detail = data.detail || 'AI service error';
    throw err;
  }

  return data;
}

export async function clearChatHistory() {
  const res = await fetch(`${API_BASE_URL}/chat/clear`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error('Failed to clear conversation');
  return res.json();
}

