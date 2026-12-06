import React, { useEffect, useRef, useState } from 'react';
import EvidenceCard from './EvidenceCard';

const SAMPLE_SUGGESTIONS = [
  'What is the total amount due on the Apex Cloud Solutions invoice?',
  'What did Northwest Architectural charge for consulting?',
  'What was the taxi fare for Metro Taxi cab?',
  'Is there any tax charged on invoice_missing_tax.pdf?',
  'List all line items and their unit rates',
];

export default function ChatArea({
  messages,
  isLoading,
  onSendMessage,
  onClearChat,
  selectedDocCount,
  totalDocCount,
}) {
  const [inputValue, setInputValue] = useState('');
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!inputValue.trim() || isLoading) return;
    onSendMessage(inputValue.trim());
    setInputValue('');
  };

  const handleSuggestionClick = (text) => {
    if (isLoading) return;
    onSendMessage(text);
  };

  return (
    <section className="chat-container">
      {/* Top Bar with Clear button and context status */}
      <div
        style={{
          padding: '0.65rem 1.25rem',
          borderBottom: '1px solid #e2e8f0',
          background: '#ffffff',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontSize: '0.8rem',
        }}
      >
        <div style={{ color: '#64748b' }}>
          🔍 Querying:{' '}
          <strong style={{ color: '#0f172a' }}>
            {selectedDocCount === 0 || selectedDocCount === totalDocCount
              ? `All uploaded documents (${totalDocCount})`
              : `${selectedDocCount} of ${totalDocCount} selected document(s)`}
          </strong>
        </div>

        {messages.length > 0 && (
          <button
            className="btn btn-secondary"
            style={{ padding: '0.35rem 0.75rem', fontSize: '0.775rem' }}
            onClick={onClearChat}
            disabled={isLoading}
          >
            🗑️ Clear Chat
          </button>
        )}
      </div>

      {/* Message List */}
      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-chat-state">
            <div style={{ fontSize: '2.5rem', marginBottom: '0.75rem' }}>💬</div>
            <h3>Financial Document Assistant</h3>
            <p>
              Ask questions about invoice totals, tax calculations, item descriptions,
              or payment terms across your uploaded documents. Answers are strictly grounded in document evidence.
            </p>
            <div className="suggestion-chips">
              {SAMPLE_SUGGESTIONS.map((sug, idx) => (
                <button
                  key={idx}
                  className="chip"
                  onClick={() => handleSuggestionClick(sug)}
                  disabled={isLoading}
                >
                  {sug}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, idx) => {
            const isUser = msg.role === 'user';
            const isInsufficient =
              msg.evidenceStatus === 'INSUFFICIENT' || msg.evidenceStatus === 'LOW';

            return (
              <div
                key={idx}
                className={`message-row ${isUser ? 'user' : 'assistant'} ${
                  !isUser && isInsufficient ? 'insufficient' : ''
                }`}
              >
                <div className="message-bubble">
                  {msg.content}

                  {!isUser && msg.sources && (
                    <EvidenceCard
                      sources={msg.sources}
                      evidenceStatus={msg.evidenceStatus}
                      isGrounded={msg.isGrounded}
                      validationNotes={msg.validationNotes}
                    />
                  )}
                </div>
              </div>
            );
          })
        )}

        {isLoading && (
          <div className="message-row assistant">
            <div className="message-bubble" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span className="spinner" style={{ animation: 'spin 1s linear infinite' }}>
                ⏳
              </span>
              <span>Retrieving passages and verifying financial grounding...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Bar */}
      <form className="chat-input-bar" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask a question (e.g. 'What is the total amount due on Apex invoice?')..."
          value={inputValue}
          onChange={(e) => setInputValue(e.target.value)}
          disabled={isLoading}
        />
        <button type="submit" className="btn btn-primary" disabled={isLoading || !inputValue.trim()}>
          {isLoading ? 'Thinking...' : 'Send'}
        </button>
      </form>
    </section>
  );
}

