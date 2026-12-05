import { useEffect, useRef, useState } from 'react';
import { api } from './api.js';

function requestId() {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  // getRandomValues also supports plain HTTP on a VM's network address.
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (value) => value.toString(16).padStart(2, '0')).join('');
}

export default function useConversation() {
  const [info, setInfo] = useState(null);
  const [session, setSession] = useState(null);
  const [error, setError] = useState('');
  const [working, setWorking] = useState(false);
  const [reload, setReload] = useState(0);
  const pendingRequest = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      api('info', { signal: controller.signal }),
      api('session', { method: 'POST', body: '{}', signal: controller.signal }),
    ]).then(([metadata, snapshot]) => {
      setInfo(metadata);
      setSession(snapshot);
      setError('');
    }).catch((err) => {
      if (err.name !== 'AbortError') setError(err.message || 'Could not reach the demo server.');
    });
    return () => controller.abort();
  }, [reload]);

  useEffect(() => {
    if (!session?.busy) return;
    const controller = new AbortController();
    let timeout;
    async function poll() {
      try {
        const snapshot = await api('session', { signal: controller.signal });
        setSession(snapshot);
        setError('');
        if (snapshot.busy) timeout = setTimeout(poll, 1200);
      } catch (err) {
        if (err.name === 'AbortError') return;
        setError(err.message || 'Connection interrupted. Reconnecting to your conversation…');
        if (err.status !== 401) timeout = setTimeout(poll, 2500);
      }
    }
    timeout = setTimeout(poll, 500);
    return () => { controller.abort(); clearTimeout(timeout); };
  }, [session?.busy]);

  async function send(text) {
    setWorking(true);
    setError('');
    const request = pendingRequest.current?.text === text ? pendingRequest.current : { text, request_id: requestId() };
    pendingRequest.current = request;
    try {
      const snapshot = await api('messages', { method: 'POST', body: JSON.stringify(request) });
      setSession(snapshot);
      pendingRequest.current = null;
      return true;
    } catch (err) {
      // The server may have accepted a request even if its HTTP response was lost.
      try {
        const snapshot = await api('session');
        setSession(snapshot);
        if (snapshot.messages.some((message) => message.id === request.request_id)) {
          pendingRequest.current = null;
          return true;
        }
      } catch { /* Retain the original, useful error message. */ }
      if (err.status) pendingRequest.current = null;
      setError(err.message || 'Could not send your message. Please try again.');
      return false;
    } finally {
      setWorking(false);
    }
  }

  async function reset() {
    setWorking(true);
    try {
      setSession(await api('session', { method: 'POST', body: '{"reset":true}' }));
      pendingRequest.current = null;
      setError('');
      return true;
    } catch (err) {
      setError(err.message);
      return false;
    } finally { setWorking(false); }
  }

  return { info, session, error, send, reset, retry: () => setReload((n) => n + 1), busy: working || !!session?.busy };
}
