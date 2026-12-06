"use strict";
// Stream text is a candidate only. Publication and citation links come from task results.
globalThis.RepoStream = {
  sanitizeDraft(text) {
    const raw = String(text || '');
    if (!raw) return '';
    // Strip structured answer envelope tags outside fenced code blocks while streaming.
    const TAG_RE = /<\/?(?:section|limitations|insufficient_evidence)(?:\s[^<>]*)?>/gi;
    const PARTIAL_TAIL_RE = /<\/?(?:s(?:e(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?|l(?:i(?:m(?:i(?:t(?:a(?:t(?:i(?:o(?:n(?:s)?)?)?)?)?)?)?)?)?)?|i(?:n(?:s(?:u(?:f(?:f(?:i(?:c(?:i(?:e(?:n(?:t(?:_(?:e(?:v(?:i(?:d(?:e(?:n(?:c(?:e)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)?)(?:\s[^<>]*)?$/i;
    const lines = raw.split('\n');
    const out = [];
    let fence = null;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const m = line.match(/^\s*(`{3,}|~{3,})/);
      if (m) {
        if (!fence) fence = m[1][0];
        else if (m[1][0] === fence) fence = null;
        out.push(line);
        continue;
      }
      if (fence) {
        out.push(line);
        continue;
      }
      let cleaned = line.replace(TAG_RE, '');
      if (i === lines.length - 1) cleaned = cleaned.replace(PARTIAL_TAIL_RE, '');
      if (line.trim() !== '' && cleaned.trim() === '') continue;
      out.push(cleaned);
    }
    return out.join('\n').replace(/\n{3,}/g, '\n\n').trimStart();
  },
  create({token, isRunning, onDraft}) {
    const drafts = new Map(), subscriptions = new Map();
    function apply(identifier, event) {
      const prior = drafts.get(identifier) || {revision: 0, text: ''};
      const revision = event.candidate_revision ?? prior.revision;
      if (revision < prior.revision) return;
      const current = revision > prior.revision ? {revision, text: ''} : {...prior};
      if (event.event === 'snapshot') current.text = (event.text || '').slice(0, 100000);
      else if (event.event === 'draft_delta') current.text = (current.text + (event.text || '')).slice(0, 100000);
      else if (event.event === 'draft_start') current.text = '';
      drafts.set(identifier, current);
      if (['draft_start', 'draft_delta', 'snapshot'].includes(event.event)) onDraft(identifier, current);
    }
    function follow(identifier) {
      if (subscriptions.has(identifier) || typeof TextDecoder === 'undefined') return;
      const controller = new AbortController();
      subscriptions.set(identifier, controller);
      (async () => {
        let after = 0;
        try {
          while (isRunning(identifier)) {
            const response = await fetch(`/api/tasks/${identifier}/events?after=${after}`, {
              headers: {'X-RepoAgent-Token': token}, signal: controller.signal
            });
            if (!response.ok || !response.body?.getReader) return;
            const reader = response.body.getReader(), decoder = new TextDecoder();
            let buffer = '', terminal = false;
            while (true) {
              const chunk = await reader.read();
              if (chunk.done) break;
              buffer += decoder.decode(chunk.value, {stream: true});
              if (buffer.length > 500000) throw new Error('stream capacity');
              let end;
              while ((end = buffer.indexOf('\n')) >= 0) {
                const line = buffer.slice(0, end); buffer = buffer.slice(end + 1);
                if (!line) continue;
                const event = JSON.parse(line);
                // A reconnect may replay an event; appending the same delta twice is invalid.
                if (event.sequence && event.sequence <= after) continue;
                after = Math.max(after, event.sequence || 0);
                apply(identifier, event);
                terminal ||= event.terminal || ['published', 'failed'].includes(event.event);
              }
            }
            if (terminal) return;
            await new Promise(resolve => setTimeout(resolve, 500));
          }
        } catch { /* The task poll remains the source of final publication status. */ }
        finally { subscriptions.delete(identifier); }
      })();
    }
    function finish(identifier) {
      subscriptions.get(identifier)?.abort();
      drafts.delete(identifier);
    }
    return {drafts, follow, apply, finish};
  }
};
