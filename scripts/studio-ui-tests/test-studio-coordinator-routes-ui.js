'use strict';
const { webSource, flush } = require('./harness');
const assert = require('node:assert/strict');
const vm = require('node:vm');

function node(tag, text = '', className = '') {
  return {
    tag, textContent: text, className, children: [], dataset: {}, value: '',
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    setAttribute() {}, addEventListener() {}, focus() {},
    querySelector(sel) {
      const queue = [this];
      while (queue.length) {
        const item = queue.shift();
        if (sel === '.' + item.className || sel === '[data-swarm=' + item.dataset.swarm + ']') return item;
        queue.push(...item.children);
      }
      return null;
    },
  };
}

(async () => {
  const nodes = {}, pending = new Map(), seen = [], notices = [];
  const $ = id => nodes[id] ||= node(id);
  const swarmPanel = () => $('members');
  const model = 'qwen', name = 'TMTL-PC';
  const fields = Object.fromEntries(['label','role','provider','model','worker','workerProject','remove','choices']
    .map(key => [key, node('input')]));
  fields.model.value = model;
  fields.provider.value = 'local';
  fields.label.value = 'Qwen';
  const collectSwarm = () => ({ members: [{
    model, worker: fields.worker.value, worker_name: name, label: 'Qwen', provider: 'local',
  }] });
  const client = id => ({ joined: true, desktop: true, worker: 'https://' + id + '.joined.allpaka.invalid', name, address: id });
  const a = client('a'), b = client('b');
  const inventory = { models: [model], providers: ['local'], projects: [], catalog_available: true };
  let workers = [a,b], watch;
  const api = async (path, input) => {
    seen.push(path);
    if (path === 'swarm/connections') return { workers, pending: [] };
    if (path === 'swarm/probe') return new Promise(resolve => pending.set(input.worker, resolve));
    if (path === 'swarm/client/agents') { notices.push(input.worker); return; }
    throw new Error('Unexpected API call ' + path);
  };
  const context = vm.createContext({
    $, node, api, document: { addEventListener() {} }, providerList: () => [], URL,
    setInterval: fn => { watch = fn; }, collectSwarm, swarmPanel, updateSwarmCost() {}, savePrefs() {},
  });
  const c = vm.runInContext(webSource('coordinator.js') + '\nStudioCoordinator', context);
  $('mode').value = 'swarm';
  const row = node('div');
  swarmPanel().append(row);
  c.member(row, fields, false, name);
  c.init();
  assert.match(c.unavailable(collectSwarm()), /офлайн/);

  const first = watch();
  await flush();
  pending.get(b.worker)(inventory);
  await flush();
  assert.equal(fields.worker.value, '', 'do not select the fastest responder');
  assert.match(c.unavailable(collectSwarm()), /Проверяю/);
  pending.get(a.worker)(inventory);
  await first;
  assert.equal(fields.worker.value, '');
  assert.match(c.unavailable(collectSwarm()), /Несколько компьютеров/);
  assert.deepEqual(notices, []);

  workers = [a];
  await watch();
  assert.equal(fields.worker.value, a.worker);
  assert.equal(c.unavailable(collectSwarm()), '');
  assert.deepEqual(notices, [a.worker]);
  const stored = c.persistable(collectSwarm()).members[0];
  assert.equal(stored.worker, '');
  assert.equal(stored.worker_name, name);
  assert.equal(stored.model_only, true);
  await watch();
  assert.equal(seen.filter(path => path === 'swarm/probe').length, 2);
  assert.deepEqual(notices, [a.worker]);

  workers = [a,b];
  const second = watch();
  await flush();
  assert.equal(fields.worker.value, '', 'suspend a previously resolved name while another candidate is unchecked');
  pending.get(b.worker)(inventory);
  await second;
  assert.equal(fields.worker.value, '');
  const select = row.querySelector('.coord-connection').children[0].children[1];
  select.value = b.worker;
  select.onchange();
  assert.equal(fields.worker.value, b.worker, 'explicitly selected route wins');
  workers = [a];
  await watch();
  assert.match(c.unavailable(collectSwarm()), /офлайн/);
  assert.equal(fields.worker.value, b.worker, 'do not silently reassign an explicitly selected computer');
  assert.deepEqual(notices, [a.worker]);
  assert.ok(!seen.includes('swarm/discover'));
  $('mode').value = 'chat';
  const count = seen.length;
  await watch();
  assert.equal(seen.length, count, 'skip polling in a single-model chat');
})().catch(err => { console.error(err); process.exitCode = 1; });
