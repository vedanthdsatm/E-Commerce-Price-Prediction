/**
 * scripts/build_vercel.mjs
 *
 * Generates public/config.js at Vercel build time using the API_BASE_URL
 * environment variable (pointing to the Render FastAPI backend).
 * Zero external dependencies — uses only Node.js built-ins.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const configPath = path.resolve(__dirname, '..', 'public', 'config.js');

const rawApiUrl =
  process.env.API_BASE_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  process.env.VITE_API_URL ||
  '';

const normalizedApiUrl = rawApiUrl.trim().replace(/\/+$/, '');

if (process.env.VERCEL === '1' && !normalizedApiUrl) {
  console.warn(
    '[build_vercel] WARNING: API_BASE_URL is not set. Set API_BASE_URL in Vercel Project Settings -> Environment Variables to your Render URL (e.g. https://price-prediction-api.onrender.com) and redeploy.'
  );
} else if (normalizedApiUrl) {
  console.log(`[build_vercel] Configured API_BASE_URL=${normalizedApiUrl}`);
} else {
  console.log('[build_vercel] API_BASE_URL is empty (using same-origin mode).');
}

const content = `/**
 * public/config.js (generated during Vercel build)
 */
window.APP_CONFIG = {
  API_BASE_URL: ${JSON.stringify(normalizedApiUrl)},
};
`;

fs.writeFileSync(configPath, content, 'utf8');
console.log(`[build_vercel] Wrote ${configPath}`);
