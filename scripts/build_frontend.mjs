import { writeFile } from 'node:fs/promises';

const value = process.env.OBSCURA_API_BASE_URL?.trim();
if (!value) {
  throw new Error('Set OBSCURA_API_BASE_URL to the deployed API origin before building for production.');
}
const url = new URL(value);
if (url.protocol !== 'https:' || url.username || url.password || url.pathname !== '/' || url.search || url.hash) {
  throw new Error('OBSCURA_API_BASE_URL must be an HTTPS origin without credentials, path, query, or fragment.');
}
const config = `/* Generated from OBSCURA_API_BASE_URL during the frontend build. */\nwindow.OBSCURA_CONFIG = ${JSON.stringify({ apiBaseUrl: url.origin })};\n`;
await writeFile(new URL('../public/runtime-config.js', import.meta.url), config, 'utf8');
console.log(`Configured frontend API origin: ${url.origin}`);
