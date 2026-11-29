/**
 * public/app.js
 * Frontend logic for PricePredict AI (Vercel Frontend + Render Backend & Local Deployment)
 * Supports normal English specifications & dimensions, product additions, and live predictions.
 */

let SAMPLES_CACHE = [];
let CURRENT_PRED_RESULT = null;
let BACKEND_READY = false;

const DEFAULT_PRODUCTION_API_URL = 'https://price-prediction-api-pjxy.onrender.com';
const TRANSIENT_STATUSES = new Set([502, 503, 504, 520, 522, 524]);

function getApiBaseUrl() {
  const configured =
    window.APP_CONFIG && typeof window.APP_CONFIG.API_BASE_URL === 'string'
      ? window.APP_CONFIG.API_BASE_URL.trim()
      : '';
  if (configured) {
    return configured.replace(/\/+$/, '');
  }
  if (window.location && window.location.hostname.endsWith('.vercel.app')) {
    return DEFAULT_PRODUCTION_API_URL;
  }
  return '';
}

function apiUrl(path) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return `${getApiBaseUrl()}${normalizedPath}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function parseJsonSafe(res) {
  const text = await res.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return {
      detail: `Server returned status ${res.status}. The Render backend may be waking up from sleep; please retry in a moment.`,
    };
  }
}

/**
 * Fetches an API endpoint with automatic retries for Render free-tier cold starts.
 * Retries only on network/timeout errors and 502/503/504 gateway statuses.
 */
async function fetchWithRetry(path, options = {}, retryConfig = {}) {
  const {
    maxAttempts = 7,
    timeoutMs = 20000,
    baseDelayMs = 3000,
    onRetry = null,
  } = retryConfig;

  let lastError = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const controller = new AbortController();
    const timerId = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const res = await fetch(apiUrl(path), {
        ...options,
        signal: controller.signal,
      });
      clearTimeout(timerId);

      if (TRANSIENT_STATUSES.has(res.status) && attempt < maxAttempts) {
        const delayMs = Math.min(baseDelayMs * attempt, 10000);
        if (onRetry) onRetry(attempt, maxAttempts, delayMs, res.status);
        await sleep(delayMs);
        continue;
      }

      return res;
    } catch (err) {
      clearTimeout(timerId);
      lastError = err;

      if (attempt < maxAttempts) {
        const delayMs = Math.min(baseDelayMs * attempt, 10000);
        if (onRetry) onRetry(attempt, maxAttempts, delayMs, null);
        await sleep(delayMs);
        continue;
      }
    }
  }

  const reason =
    lastError && lastError.name === 'AbortError'
      ? 'Request timed out while waiting for the backend.'
      : 'Unable to reach the ML backend right now.';
  throw new Error(
    `${reason} The Render free-tier server may still be waking up (~30-60s). Please try again in a few seconds.`
  );
}

async function checkBackendHealth() {
  const pill = document.getElementById('backend-status-pill');
  const maxAttempts = 8;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const res = await fetchWithRetry(
        '/api/health',
        { method: 'GET' },
        { maxAttempts: 1, timeoutMs: 12000 }
      );
      const data = await parseJsonSafe(res);
      if (res.ok && data.model_loaded) {
        BACKEND_READY = true;
        if (pill) pill.textContent = 'ML Model: Active & Ready';
        if (SAMPLES_CACHE.length === 0) {
          loadSampleChips();
        }
        if (localStorage.getItem('pricepredict_token')) {
          loadAddedProducts();
        }
        return true;
      }
    } catch {
      // Render container is still booting or asleep; retry below.
    }

    BACKEND_READY = false;
    if (pill) {
      pill.textContent =
        attempt === 1
          ? 'ML Backend: Waking Up (30–60s)...'
          : `ML Backend: Waking Up (${attempt}/${maxAttempts})...`;
    }

    if (attempt < maxAttempts) {
      await sleep(Math.min(3000 * attempt, 8000));
    }
  }

  if (pill) pill.textContent = 'ML Backend: Offline (Retry Action)';
  return false;
}

// ----------------------------------------------------
// Initialization
// ----------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
  checkAuthSession();
  loadSampleChips();
  checkBackendHealth();
});

// ----------------------------------------------------
// Authentication Handling
// ----------------------------------------------------
function checkAuthSession() {
  const token = localStorage.getItem('pricepredict_token');
  const userJson = localStorage.getItem('pricepredict_user');

  if (token && userJson) {
    try {
      const user = JSON.parse(userJson);
      showAppScreen(user);
    } catch {
      showAuthScreen();
    }
  } else {
    showAuthScreen();
  }
}

function showAuthScreen() {
  document.getElementById('auth-screen').classList.remove('hidden');
  document.getElementById('app-screen').classList.add('hidden');
}

function showAppScreen(user) {
  document.getElementById('auth-screen').classList.add('hidden');
  document.getElementById('app-screen').classList.remove('hidden');

  // Set user display name & avatar initial
  const displayName = user.name || user.email.split('@')[0];
  document.getElementById('user-display-name').textContent = displayName;
  document.getElementById('user-avatar').textContent = displayName.charAt(0).toUpperCase();

  // Load user's added products
  loadAddedProducts();
}

function switchAuthTab(tab) {
  const loginTab = document.getElementById('tab-login');
  const regTab = document.getElementById('tab-register');
  const loginForm = document.getElementById('login-form');
  const regForm = document.getElementById('register-form');

  if (tab === 'login') {
    loginTab.classList.add('active');
    regTab.classList.remove('active');
    loginForm.classList.remove('hidden');
    regForm.classList.add('hidden');
  } else {
    regTab.classList.add('active');
    loginTab.classList.remove('active');
    regForm.classList.remove('hidden');
    loginForm.classList.add('hidden');
  }
}

function togglePassword(inputId) {
  const inp = document.getElementById(inputId);
  inp.type = inp.type === 'password' ? 'text' : 'password';
}

async function handleLogin(e) {
  e.preventDefault();
  const email = document.getElementById('login-email').value.trim();
  const password = document.getElementById('login-password').value.trim();
  const errBox = document.getElementById('login-error');
  const btn = document.getElementById('login-submit-btn');
  const btnLabel = btn.querySelector('span');
  const origText = btnLabel ? btnLabel.textContent : 'Sign In to Predictor';

  errBox.classList.add('hidden');
  btn.disabled = true;
  if (btnLabel) btnLabel.textContent = 'Signing in...';

  try {
    const res = await fetchWithRetry(
      '/api/login',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      },
      {
        onRetry: (attempt) => {
          if (btnLabel) btnLabel.textContent = `Waking up server (${attempt})...`;
        },
      }
    );

    const data = await parseJsonSafe(res);
    if (!res.ok) {
      throw new Error(data.detail || 'Authentication failed.');
    }

    BACKEND_READY = true;
    localStorage.setItem('pricepredict_token', data.token);
    localStorage.setItem('pricepredict_user', JSON.stringify(data.user));
    showAppScreen(data.user);
    if (SAMPLES_CACHE.length === 0) {
      loadSampleChips();
    }
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    if (btnLabel) btnLabel.textContent = origText;
  }
}

async function quickDemoLogin() {
  document.getElementById('login-email').value = 'demo@ecommerce.ai';
  document.getElementById('login-password').value = 'password123';
  document.getElementById('login-form').dispatchEvent(new Event('submit'));
}

async function handleRegister(e) {
  e.preventDefault();
  const name = document.getElementById('reg-name').value.trim();
  const email = document.getElementById('reg-email').value.trim();
  const password = document.getElementById('reg-password').value.trim();
  const errBox = document.getElementById('register-error');
  const btn = document.getElementById('reg-submit-btn');
  const btnLabel = btn.querySelector('span');
  const origText = btnLabel ? btnLabel.textContent : 'Create Account & Continue';

  errBox.classList.add('hidden');
  btn.disabled = true;
  if (btnLabel) btnLabel.textContent = 'Creating account...';

  try {
    const res = await fetchWithRetry(
      '/api/register',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, email, password }),
      },
      {
        onRetry: (attempt) => {
          if (btnLabel) btnLabel.textContent = `Waking up server (${attempt})...`;
        },
      }
    );

    const data = await parseJsonSafe(res);
    if (!res.ok) {
      throw new Error(data.detail || 'Registration failed.');
    }

    BACKEND_READY = true;
    localStorage.setItem('pricepredict_token', data.token);
    localStorage.setItem('pricepredict_user', JSON.stringify(data.user));
    showAppScreen(data.user);
    if (SAMPLES_CACHE.length === 0) {
      loadSampleChips();
    }
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    if (btnLabel) btnLabel.textContent = origText;
  }
}

function handleLogout() {
  localStorage.removeItem('pricepredict_token');
  localStorage.removeItem('pricepredict_user');
  showAuthScreen();
}

// ----------------------------------------------------
// Sample Products Quick Fill (Normal English Words)
// ----------------------------------------------------
async function loadSampleChips() {
  try {
    const res = await fetchWithRetry('/api/samples', {}, { maxAttempts: 4, timeoutMs: 12000 });
    if (!res.ok) return;
    const samples = await parseJsonSafe(res);
    if (!Array.isArray(samples)) return;
    SAMPLES_CACHE = samples;

    const container = document.getElementById('sample-chips');
    container.innerHTML = '';

    samples.forEach((sample, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip-btn';
      btn.textContent = `${sample.category} (${sample.brand || 'Item'})`;
      btn.onclick = () => fillSampleForm(idx);
      container.appendChild(btn);
    });

    // Automatically prefill sample 0 on first load
    if (samples.length > 0) {
      fillSampleForm(0);
    }
  } catch (err) {
    console.error('Error loading sample products:', err);
  }
}

function fillSampleForm(index) {
  const sample = SAMPLES_CACHE[index];
  if (!sample) return;

  document.getElementById('prod-title').value = sample.title || '';
  document.getElementById('prod-brand').value = sample.brand || '';
  document.getElementById('prod-dimensions').value = sample.dimensions || '';
  document.getElementById('prod-weight').value = sample.weight || '';
  document.getElementById('prod-screensize').value = sample.screen_size || '';
  document.getElementById('prod-specs').value = sample.specs || '';
  document.getElementById('prod-highlights').value = sample.highlights || '';
  
  const ratingVal = sample.rating !== undefined ? sample.rating : 4.5;
  document.getElementById('prod-rating').value = ratingVal;
  updateRatingBadge(ratingVal);
}

function updateRatingBadge(val) {
  document.getElementById('rating-val-badge').textContent = `${parseFloat(val).toFixed(1)} ⭐`;
}

function resetProductForm() {
  document.getElementById('prod-title').value = '';
  document.getElementById('prod-brand').value = '';
  document.getElementById('prod-dimensions').value = '';
  document.getElementById('prod-weight').value = '';
  document.getElementById('prod-screensize').value = '';
  document.getElementById('prod-specs').value = '';
  document.getElementById('prod-highlights').value = '';
  document.getElementById('prod-rating').value = 4.5;
  updateRatingBadge(4.5);
  document.getElementById('prediction-result').classList.add('hidden');
  CURRENT_PRED_RESULT = null;
  document.getElementById('prod-title').focus();
}

function getFormData() {
  const title = document.getElementById('prod-title').value.trim();
  const brand = document.getElementById('prod-brand').value.trim();
  const dimensions = document.getElementById('prod-dimensions').value.trim();
  const weight = document.getElementById('prod-weight').value.trim();
  const screenSize = document.getElementById('prod-screensize').value.trim();
  const specifications = document.getElementById('prod-specs').value.trim();
  const highlights = document.getElementById('prod-highlights').value.trim();
  const rating = parseFloat(document.getElementById('prod-rating').value);
  const currency = document.getElementById('currency-select').value;

  return {
    title,
    brand,
    dimensions,
    weight,
    screen_size: screenSize,
    specifications,
    highlights,
    rating,
    currency,
  };
}

// ----------------------------------------------------
// Prediction & Product Addition Handlers
// ----------------------------------------------------
async function handlePredictOnly(e) {
  if (e) e.preventDefault();

  const token = localStorage.getItem('pricepredict_token');
  if (!token) {
    handleLogout();
    return;
  }

  const payload = getFormData();
  if (!payload.title) {
    alert('Please enter a product title to predict price.');
    return;
  }

  const btn = document.getElementById('predict-submit-btn');
  const btnText = document.getElementById('btn-text');
  const btnLoader = document.getElementById('btn-loader');

  btn.disabled = true;
  btnText.textContent = 'Estimating Price...';
  btnLoader.classList.remove('hidden');

  try {
    const res = await fetchWithRetry(
      '/api/predict',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`,
        },
        body: JSON.stringify(payload),
      },
      {
        onRetry: (attempt) => {
          btnText.textContent = `Waking up server (${attempt})...`;
        },
      }
    );

    const data = await parseJsonSafe(res);
    if (!res.ok) {
      if (res.status === 401) {
        handleLogout();
        throw new Error('Your session has expired. Please sign in again.');
      }
      throw new Error(data.detail || 'Prediction failed. Please check inputs.');
    }

    const pred = data.result;
    CURRENT_PRED_RESULT = pred;
    renderPredictionResult(pred);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btnText.textContent = '🔮 Predict Price';
    btnLoader.classList.add('hidden');
  }
}

async function handleAddAndSaveProduct() {
  const token = localStorage.getItem('pricepredict_token');
  if (!token) {
    handleLogout();
    return;
  }

  const payload = getFormData();
  if (!payload.title) {
    alert('Please enter a product title before adding to catalog.');
    return;
  }

  const addBtn = document.getElementById('add-product-btn');
  addBtn.disabled = true;
  addBtn.innerHTML = '<span>Adding...</span>';

  try {
    const res = await fetchWithRetry(
      '/api/products',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`,
        },
        body: JSON.stringify(payload),
      },
      {
        onRetry: (attempt) => {
          addBtn.innerHTML = `<span>Waking up server (${attempt})...</span>`;
        },
      }
    );

    const data = await parseJsonSafe(res);
    if (!res.ok) {
      if (res.status === 401) {
        handleLogout();
        throw new Error('Session expired. Please sign in.');
      }
      throw new Error(data.detail || 'Failed to add product.');
    }

    // Render prediction result hero
    if (data.prediction) {
      CURRENT_PRED_RESULT = data.prediction;
      renderPredictionResult(data.prediction);
    }

    // Refresh added products list
    await loadAddedProducts();

    // Scroll down to newly added product
    document.querySelector('.catalog-section').scrollIntoView({ behavior: 'smooth' });
  } catch (err) {
    alert(err.message);
  } finally {
    addBtn.disabled = false;
    addBtn.innerHTML = '<span>➕ Add to Catalog</span>';
  }
}

function renderPredictionResult(pred) {
  const resultContainer = document.getElementById('prediction-result');
  const sym = pred.currency_symbol || '$';

  document.getElementById('res-currency-sym').textContent = sym;
  document.getElementById('res-price-val').textContent = pred.predicted_price.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

  const lower = pred.confidence_range.lower.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const upper = pred.confidence_range.upper.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  document.getElementById('res-range-val').textContent = `${sym}${lower} – ${sym}${upper}`;

  // Extracted Attributes
  const fe = pred.features_extracted || {};
  document.getElementById('res-brand-val').textContent = fe.cleaned_brand || 'Unknown';
  
  const w = fe.extracted_weight_oz;
  document.getElementById('res-weight-val').textContent = (w !== null && w !== undefined && !isNaN(w)) ? `${w.toFixed(1)} oz` : 'Not Specified';

  const v = fe.extracted_volume_cu_in;
  document.getElementById('res-volume-val').textContent = (v !== null && v !== undefined && !isNaN(v)) ? `${v.toFixed(1)} cu in` : 'Not Specified';

  document.getElementById('res-base-usd').textContent = `$${pred.base_usd_price.toFixed(2)}`;

  resultContainer.classList.remove('hidden');
  resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function handleCurrencyChange() {
  if (CURRENT_PRED_RESULT && !document.getElementById('prediction-result').classList.contains('hidden')) {
    handlePredictOnly();
  }
}

// ----------------------------------------------------
// Added Products History (Catalog Management)
// ----------------------------------------------------
async function loadAddedProducts() {
  const token = localStorage.getItem('pricepredict_token');
  if (!token) return;

  try {
    const res = await fetchWithRetry(
      '/api/products',
      {
        headers: { 'Authorization': `Bearer ${token}` },
      },
      { maxAttempts: 3, timeoutMs: 12000 }
    );
    if (!res.ok) return;

    const data = await parseJsonSafe(res);
    const products = data.products || [];
    renderAddedProductsList(products);
  } catch (err) {
    console.error('Error fetching added products:', err);
  }
}

function renderAddedProductsList(products) {
  const container = document.getElementById('added-products-container');
  const countBadge = document.getElementById('added-count-badge');
  countBadge.textContent = `${products.length} Products Added`;

  if (products.length === 0) {
    container.innerHTML = `
      <div id="empty-catalog-state" class="empty-state">
        <div class="empty-icon">🏷️</div>
        <h3>No Custom Products Added Yet</h3>
        <p>Fill out the product title and plain English specifications above, then click <strong>"➕ Add to Catalog"</strong> to save and track your product price estimates.</p>
      </div>
    `;
    return;
  }

  container.innerHTML = '';
  products.forEach((prod) => {
    const card = document.createElement('div');
    card.className = 'product-row-card';

    // Physical spec pill badges
    const pills = [];
    if (prod.weight) pills.push(`⚖️ ${prod.weight}`);
    if (prod.dimensions) pills.push(`📐 ${prod.dimensions}`);
    if (prod.screen_size) pills.push(`🖥️ ${prod.screen_size}`);
    pills.push(`⭐ ${parseFloat(prod.rating).toFixed(1)}`);

    const pillsHtml = pills.map((p) => `<span class="spec-pill">${p}</span>`).join(' ');

    const lowerRange = prod.confidence_range ? prod.confidence_range.lower.toFixed(2) : '0';
    const upperRange = prod.confidence_range ? prod.confidence_range.upper.toFixed(2) : '0';

    card.innerHTML = `
      <div class="prod-main-info">
        <div class="prod-brand-tag">${escapeHtml(prod.brand || 'Unknown Brand')}</div>
        <div class="prod-title-heading">${escapeHtml(prod.title)}</div>
        <div class="prod-specs-pills">${pillsHtml}</div>
      </div>
      <div class="prod-price-area">
        <div class="prod-price-num">${prod.currency_symbol || '$'}${prod.predicted_price.toFixed(2)}</div>
        <div class="prod-range-text">Range: ${prod.currency_symbol || '$'}${lowerRange} – ${prod.currency_symbol || '$'}${upperRange}</div>
      </div>
      <div class="prod-actions">
        <button type="button" class="delete-btn" onclick="deleteProduct('${prod.id}')" title="Delete Product">🗑️</button>
      </div>
    `;
    container.appendChild(card);
  });
}

async function deleteProduct(productId) {
  const token = localStorage.getItem('pricepredict_token');
  if (!token) return;

  if (!confirm('Remove this product from your catalog?')) return;

  try {
    const res = await fetchWithRetry(`/api/products/${productId}`, {
      method: 'DELETE',
      headers: { 'Authorization': `Bearer ${token}` },
    });
    if (!res.ok) throw new Error('Failed to delete product.');
    await loadAddedProducts();
  } catch (err) {
    alert(err.message);
  }
}

function escapeHtml(str) {
  if (!str) return '';
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}
