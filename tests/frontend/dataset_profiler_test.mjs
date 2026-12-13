import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const window = {};
for (const file of ['public/dataset-circuit.js', 'public/dataset-profiler.js']) {
  vm.runInNewContext(await readFile(file, 'utf8'), { window, Intl, Date, Map, Set, Math, Number, String });
}

const headers = ['amt', 'category', 'trans_date_trans_time', 'cc_num', 'is_fraud', 'constant', 'mixed', 'empty', 'duplicate_amt', 'merchant_id'];
const rows = [
  ['10', 'food', '2020-01-01T10:00:00', '4111111111111111', '0', 'x', '1', '', '10', 'm1'],
  ['20', 'travel', '2020-01-02T10:00:00', '4111111111111111', '1', 'x', 'bad', '', '20', 'm2'],
  ['', 'food', 'bad-date', '5555555555554444', '1', 'x', '2', '', '', 'm3'],
  ['100000000000000000000000000000000000000', 'food', '2020-01-04T10:00:00', '5555555555554444', '0', 'x', '3', '', '100000000000000000000000000000000000000', 'm4'],
];
const issues = new Map([[2, 'Malformed row width']]);
window.OBSCURA_DATASET_NAME = 'profile-fixture.csv';
const result = window.ObscuraDatasetProfiler.profile(headers, rows, 4, issues);
const byName = Object.fromEntries(result.profile.map(x => [x.name, x]));

assert.equal(result.rows, 4);
assert.equal(result.columns, headers.length);
assert.equal(result.missing_cells, 6);
assert.equal(result.invalid_rows, 1);
assert.equal(result.label_available, true);
assert.equal(result.label_valid, 4);
assert.equal(byName.amt.type, 'numeric');
assert.equal(byName.amt.stats.valid, 3);
assert.equal(byName.amt.stats.invalid, 0);
assert.equal(byName.amt.stats.min, 10);
assert.equal(byName.amt.stats.max, 1e38);
assert.ok(Number.isFinite(byName.amt.stats.mean));
assert.equal(byName.category.type, 'categorical');
assert.equal(byName.trans_date_trans_time.type, 'date/time');
assert.equal(byName.trans_date_trans_time.stats.valid, 3);
assert.equal(byName.trans_date_trans_time.stats.invalid, 1);
assert.equal(byName.cc_num.identifier, true);
assert.equal(byName.cc_num.quantum_eligible, false);
assert.equal(byName.is_fraud.relevance, 'LABEL / TARGET');
assert.equal(byName.is_fraud.quantum_eligible, false);
assert.equal(byName.constant.relevance, 'LOW INFORMATION');
assert.equal(byName.mixed.type, 'mixed');
assert.equal(byName.mixed.invalid, 1);
assert.equal(byName.empty.type, 'empty');
assert.equal(byName.duplicate_amt.duplicate_of, 'amt');
assert.equal(byName.merchant_id.identifier, true);
assert.equal(result.rf_missing.length, 8);

const noLabel = window.ObscuraDatasetProfiler.profile(['amount', 'kind'], [['2', 'a'], ['8', 'b']], -1, new Map());
assert.equal(noLabel.label_available, false);
assert.equal(noLabel.profile.filter(x => x.target).length, 0);
assert.ok(noLabel.profile.every(x => x.quantum_eligible));
assert.equal(noLabel.profile[0].identifier, false, 'continuous numeric variation must not be mistaken for row IDs');
const fraudLabel = window.ObscuraDatasetProfiler.profile(['amount', 'fraud_label'], [['2', '0'], ['8', '1']], -1, new Map());
assert.equal(fraudLabel.label_available, true, 'fraud_label is detected when no explicit target index is supplied');
assert.equal(fraudLabel.profile[1].relevance, 'LABEL / TARGET');
assert.equal(fraudLabel.profile[1].quantum_eligible, false, 'fraud_label is never encoded as a circuit feature');

const highCardHeaders = ['merchant_code'];
const highCardRows = Array.from({ length: 25 }, (_, i) => ['merchant-' + i]);
const highCard = window.ObscuraDatasetProfiler.profile(highCardHeaders, highCardRows, -1, new Map());
assert.equal(highCard.profile[0].identifier, true);
assert.equal(highCard.profile[0].quantum_eligible, false);

const cardinalityRows = Array.from({ length: 50 }, (_, i) => ['category-' + (i % 21)]);
const cardinality = window.ObscuraDatasetProfiler.profile(['shop_category'], cardinalityRows, -1, new Map());
assert.equal(cardinality.profile[0].identifier, false);
assert.equal(cardinality.profile[0].quantum_eligible, false);
assert.match(cardinality.profile[0].quantum_reason, /20-level limit/);

const second = window.ObscuraDatasetProfiler.profile(['population', 'segment'], [['1', 'north'], ['2', 'south']], -1, new Map());
assert.notEqual(JSON.stringify(second.profile.map(x => x.name)), JSON.stringify(noLabel.profile.map(x => x.name)));

let ingestion = readFileSync('public/dataset-evaluation-ui.js', 'utf8').trimEnd();
ingestion = ingestion.replace(/window\.ObscuraDatasetParser=.*?;window\.ObscuraSavedQSVC=.*?;mount\(\);\s*\}\)\(\);\s*$/, 'window.testParser={parseCsv:normalizeCsv,findLabelIndex:labelIndex};})();');
const storage = new Map(), parserWindow = {};
vm.runInNewContext(ingestion, {
  window: parserWindow, location: { origin: 'http://obscura.test', href: 'http://obscura.test/#intel' },
  sessionStorage: { getItem: k => storage.get(k) || null, setItem: (k,v) => storage.set(k,v) },
  crypto: { randomUUID: () => 'a'.repeat(32) }, TextDecoder, URL, fetch: async () => { throw new Error('not called'); },
});
for (const [file, label] of [['profiler_labeled.csv', true], ['profiler_unlabeled.csv', false]]) {
  const text = (await readFile('tests/fixtures/' + file, 'utf8')).replace(/^\uFEFF/, '');
  const parsed = parserWindow.testParser.parseCsv(text);
  if(label)assert.equal(parserWindow.testParser.findLabelIndex(['amount','fraud_label']),1);
  const actual = window.ObscuraDatasetProfiler.profile(parsed.headers, parsed.rows, label ? parsed.headers.indexOf('is_fraud') : -1, parsed.issues);
  assert.equal(actual.rows, 4 === parsed.rows.length ? 4 : 3);
  assert.equal(actual.label_available, label);
  assert.equal(actual.columns, parsed.headers.length);
  assert.ok(actual.profile.every(x => typeof x.relevance === 'string' && typeof x.quantum_eligible === 'boolean'));
}
console.log('Dataset profiler passed: whole-column statistics, date/mixed types, missingness, duplicates, high cardinality, identifiers, target protection, RF aliases and dataset replacement.');
