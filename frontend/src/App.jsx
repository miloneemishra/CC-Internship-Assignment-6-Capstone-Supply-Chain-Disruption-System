import { useState, useEffect } from 'react';
import Tab1 from './Tab1';
import Tab2 from './Tab2';
import { checkHealth } from './api';
import './App.css';

function App() {
  const [activeTab, setActiveTab] = useState('tab1');
  const [backendStatus, setBackendStatus] = useState('checking'); // 'checking' | 'ok' | 'down'

  useEffect(() => {
    checkHealth()
      .then(() => setBackendStatus('ok'))
      .catch(() => setBackendStatus('down'));
  }, []);

  return (
    <>
      <header className="app-header">
        <div className="app-title">
          <h1>Supply Chain Disruption Response System</h1>
          <span className="eyebrow">Internal Ops Console</span>
        </div>

        <div className={`status-pill status-${backendStatus}`}>
          <span className="status-dot" />
          {backendStatus === 'checking' && 'Connecting to backend...'}
          {backendStatus === 'ok' && 'Backend connected'}
          {backendStatus === 'down' && 'Backend not reachable — is uvicorn running?'}
        </div>
      </header>

      <nav className="tab-switcher">
        <button
          className={activeTab === 'tab1' ? 'tab-btn active' : 'tab-btn'}
          onClick={() => setActiveTab('tab1')}
        >
          Logistics Disruption Hub
        </button>
        <button
          className={activeTab === 'tab2' ? 'tab-btn active' : 'tab-btn'}
          onClick={() => setActiveTab('tab2')}
        >
          Incident Knowledge Base
        </button>
      </nav>

      <main>
        {activeTab === 'tab1' && <Tab1 />}
        {activeTab === 'tab2' && <Tab2 />}
      </main>
    </>
  );
}

export default App;
