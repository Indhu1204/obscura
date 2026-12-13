import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const html = await readFile(new URL('../public/index.html', import.meta.url), 'utf8');
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)];
if (!scripts.length) throw new Error('No inline frontend scripts found.');
for (const [index, match] of scripts.entries()) {
  if (match[1].trim()) new vm.Script(match[1], { filename: `public/index.html:inline-${index + 1}` });
}
console.log(`JavaScript syntax OK (${scripts.length} inline script block(s)).`);
