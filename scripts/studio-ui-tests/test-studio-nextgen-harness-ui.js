const { appSource, webSource } = require('./harness');
const assert = require('assert');
const vm = require('vm');

const html = webSource('index.html');
const appSrc = appSource();
const harnessSrc = webSource('harness-ext.js');

assert(!/<script(?![^>]*\bsrc=)[^>]*>/i.test(html), 'Found forbidden inline <script> in index.html');
assert(!/\son[a-z]+\s*=/i.test(html), 'Found forbidden inline event handler attribute in index.html');
assert(!/\sstyle\s*=/i.test(html), 'Found forbidden inline style= attribute in index.html');
assert(!/\sstyle\s*=\s*['"]/i.test(harnessSrc), 'Found inline style= string in harness-ext.js');

for (const id of [
  'auto-repo-map',
  'auto-verify',
  'micro-compact',
  'verify-commands',
  'editor-provider',
  'editor-model',
  'ops-repomap-query',
  'ops-repomap-load',
  'ops-repomap-out',
  'ops-verify-fast',
  'ops-verify-full',
  'ops-verify-out',
  'ops-diff-load',
  'ops-diff-out',
  'ops-scorecard-load',
  'ops-scorecard-out',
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
    value: '',
    checked: false,
    dataset: {},
    classList: { toggle() {} },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
  };
}

const els = {
  'ops-repomap-query': Object.assign(makeNode('input'), { value: 'Engine' }),
  'ops-repomap-out': makeNode('pre'),
  'ops-verify-out': makeNode('div'),
  'ops-diff-out': makeNode('pre'),
  'ops-scorecard-out': makeNode('div'),
};
const apiCalls = [];
const context = {
  document: {
    getElementById: (id) => els[id] || (els[id] = makeNode('div')),
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
    querySelectorAll: () => [],
  },
};
vm.createContext(context);
const settingsFn = appSrc.split('\n').find((line) => line.startsWith('function settings()'));
assert(settingsFn, 'Expected single-line function settings() in app.js');
vm.runInContext(settingsFn, context);
const ext = vm.runInContext(`${harnessSrc}\n;StudioHarnessExt;`, context);

// 1. Pure Next-Gen Harness summary helpers
const vSum = ext.formatVerificationSummary({
  ok: false,
  stack: 'rust',
  profile: 'fast',
  duration_ms: 42,
  diagnostics_count: 1,
  commands: [
    {
      command: 'cargo check',
      ok: false,
      duration_ms: 42,
      diagnostics: [{ severity: 'error', file: 'src/lib.rs', line: 12, message: 'type mismatch' }],
    },
  ],
});
assert.equal(vSum.ok, false);
assert(vSum.header.includes('FAIL'));
assert.equal(vSum.diagnostics[0].location, 'src/lib.rs:12');

const scSum = ext.formatScorecardSummary({
  health_score: 92,
  tool_success_rate: 0.9,
  tool_calls_total: 10,
  tool_calls_failed: 1,
  edited_files_count: 3,
  micro_compacted_saved_tokens: 450,
  model_breakdown: [{ provider_id: 'openai', model: 'gpt-4o-mini', calls: 2, failed: 0 }],
});
assert.equal(scSum.healthScore, 92);
assert.equal(scSum.successRatePct, 90);
assert(scSum.summaryLine.includes('92/100'));

const dSum = ext.formatSessionDiffSummary({
  total_files: 1,
  total_added: 4,
  total_removed: 2,
  files: [{ path: 'src/lib.rs', status: 'modified', added: 4, removed: 2, diff: '+ok' }],
});
assert.equal(dSum.totalFiles, 1);
assert(dSum.preview.includes('src/lib.rs [modified] (+4 -2)'));

// 2. Settings omission for defaults & exact serialization when configured
const stubs = {};
context.$ = (id) => stubs[id] || (stubs[id] = makeNode('input'));
context.collectSwarm = () => ({ members: [] });
const defaults = context.settings();
for (const key of ['auto_repo_map', 'auto_verify', 'micro_compact', 'verify_commands', 'editor_provider', 'editor_model']) {
  assert.equal(key in defaults, false, `Unexpected default key ${key}`);
}
context.$('auto-repo-map').checked = true;
context.$('auto-verify').checked = true;
context.$('micro-compact').checked = true;
context.$('verify-commands').value = 'cargo check; cargo test --lib';
context.$('editor-provider').value = 'deepseek';
context.$('editor-model').value = 'deepseek-chat';
const configured = context.settings();
assert.equal(configured.auto_repo_map, true);
assert.equal(configured.auto_verify, true);
assert.equal(configured.micro_compact, true);
assert.deepEqual(configured.verify_commands, ['cargo check', 'cargo test --lib']);
assert.equal(configured.editor_provider, 'deepseek');
assert.equal(configured.editor_model, 'deepseek-chat');

// 3. Operations "Карта и Проверка" handler wiring
ext.init({
  $: (id) => els[id] || (els[id] = makeNode('div')),
  api: async (path, body) => {
    apiCalls.push({ path, body });
    if (path.startsWith('sessions/ses_ng/repo-map')) return { map: 'src/lib.rs (score=10):\n  L1: pub fn run()' };
    if (path === 'sessions/ses_ng/verify') return { ok: true, stack: 'rust', profile: body.profile, duration_ms: 15, diagnostics_count: 0, commands: [{ command: 'cargo check', ok: true, duration_ms: 15, diagnostics: [] }] };
    if (path === 'sessions/ses_ng/diff') return { total_files: 1, total_added: 1, total_removed: 0, files: [{ path: 'src/lib.rs', status: 'modified', added: 1, removed: 0, diff: '+pub fn ok() {}' }] };
    if (path === 'sessions/ses_ng/scorecard') return { health_score: 100, tool_success_rate: 1.0, tool_calls_total: 2, tool_calls_failed: 0, edited_files_count: 1, micro_compacted_saved_tokens: 0, model_breakdown: [] };
    return {};
  },
  del: async () => ({}),
  node: (tag, text, cls) => Object.assign(makeNode(tag), text !== undefined ? { textContent: String(text) } : {}, cls ? { className: cls } : {}),
  notify: () => {},
  fail: (e) => { throw e; },
  getSessionId: () => 'ses_ng',
  getCurrent: () => ({ id: 'ses_ng' }),
  getProjectId: () => 'proj1',
  reloadSession: async () => {},
});

(async () => {
  await els['ops-repomap-load'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_ng/repo-map?query=Engine'));
  assert(els['ops-repomap-out'].textContent.includes('pub fn run()'));

  await els['ops-verify-fast'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_ng/verify' && c.body.profile === 'fast'));
  assert(els['ops-verify-out'].children.length === 1);

  await els['ops-diff-load'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_ng/diff'));
  assert(els['ops-diff-out'].textContent.includes('+pub fn ok() {}'));

  await els['ops-scorecard-load'].onclick();
  assert(apiCalls.some((c) => c.path === 'sessions/ses_ng/scorecard'));
  assert(els['ops-scorecard-out'].children.length === 1);

  console.log('PASS Studio Next-Gen Harness UI helpers, settings serialization, and intel panel');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
