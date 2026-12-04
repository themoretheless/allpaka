const { appSource, webSource } = require('./harness');
const assert = require('assert');
const vm = require('vm');

const html = webSource('index.html');
const appSrc = appSource();
const harnessSrc = webSource('harness-ext.js');

// Strict CSP checks across updated HTML & JS
assert(!/<script(?![^>]*\bsrc=)[^>]*>/i.test(html), 'Found forbidden inline <script> in index.html');
assert(!/\son[a-z]+\s*=/i.test(html), 'Found forbidden inline event handler attribute in index.html');
assert(!/\sstyle\s*=/i.test(html), 'Found forbidden inline style= attribute in index.html');
assert(!/\sstyle\s*=\s*['"]/i.test(harnessSrc), 'Found inline style= string in harness-ext.js');

for (const id of [
  'session-id-btn',
  'session-read-btn',
  'ptc-subcall-banner',
  'mcp-on-demand',
  'allow-cross-session',
  'todo-reminder-interval',
  'subagent-model',
  'ops-wt-enter',
  'ops-wt-exit',
  'ops-pr-list',
  'ops-pr-diff',
  'ops-plugin-test',
  'plugin-test-output',
  'ops-timeline-refresh',
  'ops-timeline-body',
]) {
  assert(html.includes(`id="${id}"`), `Missing #${id} in index.html`);
}

function makeNode(tag) {
  return {
    tagName: String(tag || 'div').toUpperCase(),
    children: [],
    className: '',
    hidden: false,
    textContent: '',
    title: '',
    value: '',
    checked: false,
    dataset: {},
    classList: {
      set: new Set(),
      toggle(cls, force) {
        if (force === undefined) {
          if (this.set.has(cls)) this.set.delete(cls);
          else this.set.add(cls);
        } else if (force) {
          this.set.add(cls);
        } else {
          this.set.delete(cls);
        }
      },
      contains(cls) { return this.set.has(cls); },
    },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
  };
}

const els = {
  'plugin-kind': Object.assign(makeNode('select'), { value: 'mcp' }),
  'plugin-name': Object.assign(makeNode('input'), { value: 'probe-conn' }),
  'plugin-url': Object.assign(makeNode('input'), { value: 'http://127.0.0.1:7432/mcp' }),
  'plugin-test-output': makeNode('pre'),
  'ops-wt-slug': Object.assign(makeNode('input'), { value: 'feat-v023' }),
  'ops-wt-branch': Object.assign(makeNode('input'), { value: 'feat/v023' }),
  'ops-pr-num': Object.assign(makeNode('input'), { value: '77' }),
  'ops-forge-status': makeNode('pre'),
  'ops-timeline-body': makeNode('div'),
  'ptc-subcall-banner': makeNode('span'),
  'session-id-btn': makeNode('button'),
  'session-read-btn': makeNode('button'),
};

const apiCalls = [];
const spoken = [];
const context = {
  document: {
    getElementById: (id) => els[id] || (els[id] = makeNode('div')),
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
    querySelectorAll: () => [],
  },
  SpeechSynthesisUtterance: function FakeUtterance(text) { this.text = text; },
};
vm.createContext(context);
const settingsFn = appSrc.split('\n').find((line) => line.startsWith('function settings()'));
assert(settingsFn, 'Expected single-line function settings() in app.js');
vm.runInContext(settingsFn, context);
const ext = vm.runInContext(`${harnessSrc}\n;StudioHarnessExt;`, context);

// 1. Prompt history recall (ArrowUp / ArrowDown)
const msgs = [
  { role: 'user', content: 'First prompt' },
  { role: 'assistant', content: 'Reply 1' },
  { role: 'user', content: 'Second prompt' },
];
const u1 = ext.recallPromptHistory(msgs, { index: -1, draft: '' }, 'up', 'wip');
assert.equal(u1.text, 'Second prompt');
assert.deepEqual(u1.state, { index: 1, draft: 'wip' });
const u2 = ext.recallPromptHistory(msgs, u1.state, 'up', 'ignored');
assert.equal(u2.text, 'First prompt');
assert.equal(u2.state.index, 0);
const d1 = ext.recallPromptHistory(msgs, u2.state, 'down', '');
assert.equal(d1.text, 'Second prompt');
const d2 = ext.recallPromptHistory(msgs, d1.state, 'down', '');
assert.equal(d2.text, 'wip');
assert.equal(d2.state.index, -1);

// 2. Unread, PTC subcall, Timeline model, and TTS helpers
assert.equal(ext.formatSessionUnread({ unread: true }), true);
assert.equal(ext.formatSessionUnread({ unread: false }), false);
assert.equal(ext.formatActivePtcSubcall({ active_ptc_subcall: { tool: 'read_file', call_index: 3 } }), 'PTC субвызов: read_file (#3)');
assert.equal(ext.formatActivePtcSubcall({ active_ptc_subcall: null }), '');

const timeline = ext.buildTimelineModel(
  {
    plan: [{ id: 'p1', title: 'Audit', status: 'in_progress' }],
    worktree_return: { previous_project_id: 'default', previous_working_dir: '.' },
    parent: { session_id: 'ses_parent', source: 'web' },
    active_ptc_subcall: { tool: 'agentgrep', call_index: 2 },
  },
  { occupied_slots: 1, concurrency_limit: 4, total_count: 2, max_total: 16, agents: [{ id: 'a1', name: 'worker', role: 'audit', status: 'running' }] },
  { tasks: [{ id: 't1', title: 'Prep', status: 'pending', dependencies: [] }, { id: 't2', title: 'Verify', status: 'pending', dependencies: ['t1'] }] },
);
assert.equal(timeline.agentSummary.occupied_slots, 1);
assert.equal(timeline.agentSummary.concurrency_limit, 4);
assert.deepEqual(timeline.teamTasks[1].blockedBy, ['t1']);
assert.equal(timeline.branchSource, 'web');

const fakeSynth = { speaking: false, cancel() {}, speak(u) { spoken.push(u.text); } };
const tts = ext.speakAssistantReply('Hello parity world', fakeSynth);
assert.equal(tts.ok, true);
assert.deepEqual(spoken, ['Hello parity world']);

// 3. Settings serialization omits new v0.2.3 defaults and includes non-defaults
const settingStubs = {};
context.$ = (id) => settingStubs[id] || (settingStubs[id] = makeNode('input'));
context.collectSwarm = () => ({ members: [] });
const cleanSettings = context.settings();
assert.equal('mcp_on_demand' in cleanSettings, false);
assert.equal('allow_cross_session_messaging' in cleanSettings, false);
assert.equal('todo_reminder_interval' in cleanSettings, false);
assert.equal('subagent_model' in cleanSettings, false);
settingStubs['mcp-on-demand'].checked = true;
settingStubs['allow-cross-session'].checked = true;
settingStubs['todo-reminder-interval'].value = '5';
settingStubs['subagent-model'].value = 'deepseek-chat';
const configured = context.settings();
assert.equal(configured.mcp_on_demand, true);
assert.equal(configured.allow_cross_session_messaging, true);
assert.equal(configured.todo_reminder_interval, 5);
assert.equal(configured.subagent_model, 'deepseek-chat');

// 4. UI wiring for new endpoints
let sessionState = {
  id: 'ses_v023_abcdef',
  status: 'running',
  unread: true,
  working_dir: 'workspace/wt',
  worktree_return: { previous_project_id: 'default', previous_working_dir: '.' },
  active_ptc_subcall: { tool: 'read_file', call_index: 4 },
};
let chatsRefreshed = 0;
ext.init({
  $: (id) => els[id] || (els[id] = makeNode('div')),
  api: async (path, body) => {
    apiCalls.push({ path, body });
    if (path === 'plugins/test') return { ok: true, kind: 'mcp', tools: 2, tool_names: ['a', 'b'] };
    if (path === 'sessions/ses_v023_abcdef/agents') return { agents: [], occupied_slots: 0, concurrency_limit: 4, total_count: 0, max_total: 16 };
    if (path === 'sessions/ses_v023_abcdef/team') return { tasks: [] };
    if (path === 'sessions/ses_v023_abcdef/worktrees') return { worktrees: [] };
    if (path === 'sessions/ses_v023_abcdef/forge-pr') return { ok: true, prs: [] };
    return { ok: true };
  },
  del: async () => ({}),
  node: (tag, text, cls) => Object.assign(makeNode(tag), text !== undefined ? { textContent: String(text) } : {}, cls ? { className: cls } : {}),
  notify: () => {},
  fail: (e) => { throw e; },
  getSessionId: () => sessionState.id,
  getCurrent: () => sessionState,
  getProjectId: () => 'default',
  reloadSession: async () => {},
  refreshChats: async () => { chatsRefreshed += 1; },
});

ext.syncSession(sessionState);
assert.equal(els['ptc-subcall-banner'].hidden, false);
assert.equal(els['ptc-subcall-banner'].textContent, 'PTC субвызов: read_file (#4)');
assert.equal(els['session-id-btn'].hidden, false);
assert.equal(els['session-read-btn'].textContent, '● Непрочитано');

(async () => {
  await els['session-read-btn'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_v023_abcdef/read' && c.body && c.body.unread === false));
  assert.equal(chatsRefreshed, 1);

  await els['ops-plugin-test'].onclick();
  assert(apiCalls.some((c) => c.path === 'plugins/test' && c.body && c.body.name === 'probe-conn'));
  assert(els['plugin-test-output'].textContent.includes('"tools": 2'));

  await els['ops-wt-enter'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_v023_abcdef/worktree' && c.body && c.body.action === 'enter'));

  await els['ops-wt-exit'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_v023_abcdef/worktree' && c.body && c.body.action === 'exit'));

  await els['ops-pr-list'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_v023_abcdef/forge-pr' && c.body && c.body.action === 'list'));

  await els['ops-pr-diff'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_v023_abcdef/forge-pr' && c.body && c.body.action === 'diff' && c.body.pr_number === 77));

  await els['ops-timeline-refresh'].onclick();
  assert(els['ops-timeline-body'].children.length >= 1);

  console.log('PASS Studio v0.2.3 parity UI helpers, settings, timeline, and CSP invariants');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
