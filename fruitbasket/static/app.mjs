import { CameraLoop } from './camera.mjs';

const byId = (id) => document.getElementById(id);
const profile = byId('profile');
const video = byId('video');
const counts = byId('counts');
const photo = byId('photo');
let appConfig;
let stream;
let activeAttempt;
let preview;
let selected;
let cameraGeneration = 0;
let viewGeneration = 0;
let pendingAuto;
let lastResult;
let photoFile;
let liveTimer;
let lastLiveAt;
let liveInterval;
let extraSignature;
const liveOverlay = byId('live-overlay');
const lateFrame = byId('late-frame');
const lateOverlay = byId('late-overlay');
const maskToggle = byId('masks');
const stage = byId('preview').parentElement;
const cameraIsPhotoOnly = !navigator.mediaDevices?.getUserMedia && matchMedia('(pointer: coarse)').matches;
const startCameraLabel = cameraIsPhotoOnly ? 'Сделать фото' : 'Включить камеру';
const colors = ['#f6ad9c', '#ffe38c', '#d4ee95', '#ffc188'];
const fruitLabels = {apple: 'Яблоко', banana: 'Банан', pear: 'Груша', orange: 'Апельсин'};
const sources = {photo: 'Фото', camera: 'Камера', auto: 'Набор собран'};
const dates = new Intl.DateTimeFormat('ru-RU', {dateStyle: 'short', timeStyle: 'medium'});
const countsPlural = new Intl.PluralRules('ru');
const fruitQuantity = {one: 'плод', few: 'плода', many: 'плодов', other: 'плода'};
const nutritionNumbers = new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 2});
const nutritionFields = [
  ['kcal', 'Энергия', 'ккал'], ['protein_g', 'Белки', 'г'],
  ['fat_g', 'Жиры', 'г'], ['carbs_g', 'Углеводы', 'г'],
];

async function request(url, method = 'GET', body, signal) {
  const headers = {};
  if (body instanceof Blob) headers['Content-Type'] = 'application/octet-stream';
  else if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const response = await fetch(url, {method, body, headers, signal});
  if (response.status === 204) return;
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Проверьте параметры запроса.');
  return result;
}

function notice(id, message, error = false) {
  const element = byId(id);
  element.textContent = message;
  element.hidden = !message;
  element.dataset.error = String(error);
}

function writeCounts(result) {
  const total = byId('detected-total');
  total.hidden = !result;
  if (result) {
    const value = Object.values(result.counts).reduce((sum, count) => sum + count, 0);
    total.textContent = value + ' ' + fruitQuantity[countsPlural.select(value)];
  }
  for (const row of counts.children) {
    const count = result?.counts[row.dataset.key] ?? 0;
    const delta = count - Number(row.querySelector('input').value);
    row.querySelector('strong').textContent = result ? count : '—';
    const badge = row.querySelector('.delta');
    badge.dataset.sign = !result ? '' : delta > 0 ? 'extra' : delta < 0 ? 'short' : 'match';
    badge.textContent = !result ? '—' : delta > 0 ? 'Лишние ' + delta : delta < 0 ? 'Не хватает ' + -delta : 'Точно';
  }
  const extra = byId('extra-counts');
  const registry = result?.classes ?? appConfig.profiles[profile.value]?.classes
    ?? (profile.value === 'extended' ? appConfig.extended_registry : []) ?? [];
  const extras = registry.filter((item) => item.id === null);
  const signature = JSON.stringify(extras.map(({key, caption}) => [key, caption, result?.counts[key]]));
  if (signature === extraSignature) return;
  extraSignature = signature;
  byId('extra-summary').textContent = 'Другие фрукты · ' + extras.length;
  byId('extra-panel').hidden = !extras.length;
  extra.replaceChildren();
  for (const fruit of extras) {
    const name = document.createElement('span');
    name.textContent = fruit.caption;
    if (fruit.status === 'experimental') name.title = 'Экспериментальный класс';
    const value = document.createElement('strong');
    value.textContent = result?.counts[fruit.key] ?? '—';
    const item = document.createElement('span');
    item.className = 'fruit-chip';
    item.append(name, value);
    extra.append(item);
  }
}

function target() {
  const result = {};
  for (const row of counts.children) {
    const control = row.querySelector('input');
    if (!control.reportValidity()) throw new Error('Проверьте количество фруктов в корзине.');
    result[row.dataset.key] = control.valueAsNumber;
  }
  return result;
}

function configureCounts() {
  for (const fruit of appConfig.core) {
    const row = document.createElement('div');
    row.className = 'count-row';
    row.dataset.key = fruit.key;
    const name = document.createElement('label');
    name.htmlFor = 'target-' + fruit.key;
    name.textContent = fruit.caption;
    const input = document.createElement('input');
    Object.assign(input, {id: name.htmlFor, type: 'number', min: 0, max: 999, value: 0, required: true});
    input.addEventListener('input', () => resetAttempt());
    const stepper = document.createElement('div');
    stepper.className = 'stepper';
    const quantityButton = (step, symbol, action) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = symbol;
      button.setAttribute('aria-label', action + ': ' + fruit.caption.toLowerCase());
      button.addEventListener('click', () => {
        const current = input.valueAsNumber;
        const next = Math.max(0, Math.min(999, (Number.isFinite(current) ? current : 0) + step));
        if (next === current) return;
        input.value = next;
        input.dispatchEvent(new Event('input', {bubbles: true}));
      });
      return button;
    };
    stepper.append(quantityButton(-1, '−', 'Уменьшить цель'), input, quantityButton(1, '+', 'Увеличить цель'));
    const badge = document.createElement('span');
    badge.className = 'delta';
    row.append(name, stepper, document.createElement('strong'), badge);
    counts.append(row);
  }
}

function draw(canvas, result) {
  canvas.width = result.width;
  canvas.height = result.height;
  const ctx = canvas.getContext('2d');
  const scale = Math.max(.55, result.width / (canvas.clientWidth || 640));
  ctx.lineWidth = 1.55 * scale;
  ctx.font = '750 ' + 11.5 * scale + 'px Manrope, system-ui, sans-serif';
  const colorFor = (box) => colors[((box.id ?? box.index + 1) - 1) % colors.length];
  if (byId('masks').checked) for (const box of result.contours) {
    ctx.strokeStyle = colorFor(box);
    ctx.fillStyle = colorFor(box) + '37';
    ctx.beginPath();
    for (const [x, y] of box.polygon) ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  if (byId('boxes').checked) for (const box of result.detections) {
    const [x1, y1, x2, y2] = box.xyxy;
    if (x2 <= x1 || y2 <= y1) continue;
    const color = colorFor(box);
    const label = (fruitLabels[box.key] ?? box.caption) + ' ' + Math.round(box.confidence * 100) + '%';
    const badgeHeight = 21 * scale;
    const top = Math.max(0, y1 - badgeHeight - 3 * scale);
    const labelWidth = Math.min(result.width, ctx.measureText(label).width + 18 * scale);
    const left = Math.max(0, Math.min(x1, result.width - labelWidth));
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.roundRect(x1, y1, x2 - x1, y2 - y1, 5 * scale);
    ctx.stroke();
    ctx.fillStyle = '#15261feb';
    ctx.beginPath();
    ctx.roundRect(left, top, labelWidth, badgeHeight, 5 * scale);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(left + 6 * scale, top + badgeHeight / 2, 2.1 * scale, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = '#f5fae9';
    ctx.fillText(label, left + 11 * scale, top + 14 * scale, Math.max(1, labelWidth - 13 * scale));
  }
}

async function showFrame(result) {
  const image = new Image();
  image.src = '/api/frames/' + result.frame_id + '/image';
  await image.decode();
  return image.src;
}

async function renderFrame(result, generation) {
  const src = await showFrame(result);
  if (generation !== viewGeneration) return false;
  preview = result;
  lastResult = result;
  byId('preview-image').src = src;
  byId('empty').hidden = true;
  byId('preview').hidden = false;
  fitStage(result, byId('preview'));
  byId('save').disabled = false;
  draw(byId('overlay'), result);
  writeCounts(result);
  return true;
}

function fitStage(result, layer) {
  const scale = Math.min(stage.clientWidth / result.width, stage.clientHeight / result.height);
  layer.style.width = result.width * scale + 'px';
  layer.style.height = result.height * scale + 'px';
}

function drawLive(result) {
  fitStage(result, liveOverlay);
  draw(liveOverlay, result);
}

async function showLateFrame(result) {
  const generation = viewGeneration;
  try {
    const src = await showFrame(result);
    if (generation !== viewGeneration || result !== preview || !stream || !liveOverlay.hidden) return;
    if (!byId('boxes').checked && !maskToggle.checked) return;
    byId('late-image').src = src;
    draw(lateOverlay, result);
    lateFrame.hidden = false;
  } catch (error) {
    if (generation === viewGeneration && result === preview) notice('scan-status', error.message, true);
  }
}

function renderLive(result, sampledAt) {
  preview = lastResult = result;
  byId('save').disabled = false;
  writeCounts(result);
  const now = performance.now();
  if (lastLiveAt !== undefined) {
    const interval = now - lastLiveAt;
    liveInterval = liveInterval ? liveInterval * .7 + interval * .3 : interval;
  }
  lastLiveAt = now;
  byId('live-rate').textContent = liveInterval ? (1000 / liveInterval).toFixed(1) + ' кадров/с' : 'Камера';
  byId('live-rate').hidden = false;
  const maxAge = result.mask_model ? 1600 : 750;
  const remaining = maxAge - (now - sampledAt);
  clearTimeout(liveTimer);
  liveOverlay.hidden = remaining <= 0;
  if (remaining > 0) {
    lateFrame.hidden = true;
    drawLive(result);
    liveTimer = setTimeout(() => { liveOverlay.hidden = true; }, remaining);
  } else if (result.detections.length && (byId('boxes').checked || maskToggle.checked)) {
    void showLateFrame(result);
  } else {
    lateFrame.hidden = true;
  }
}

function frameBlob() {
  if (video.readyState < 2) return Promise.reject(new Error('Камера ещё не передала кадр.'));
  const canvas = byId('capture');
  const factor = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * factor);
  canvas.height = Math.round(video.videoHeight * factor);
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => canvas.toBlob((blob) => {
    if (blob) resolve(blob);
    else reject(new Error('Не удалось прочитать кадр камеры.'));
  }, 'image/jpeg', .91));
}

const loop = new CameraLoop(async (session, sequence, signal) => {
  const sampledAt = performance.now();
  const blob = await frameBlob();
  const query = new URLSearchParams({profile: session.profile, attempt_id: session.id, sequence,
    masks: maskToggle.checked && !maskToggle.disabled});
  return {result: await request('/api/frames?' + query, 'POST', blob, signal), sampledAt};
}, ({result, sampledAt}, session) => {
  if (session.generation !== viewGeneration) return;
  if (result.candidate_id && !pendingAuto) {
    pendingAuto = {attempt: session.id, frame: result.candidate_id, tries: 0, nextRetry: 0};
  }
  const job = pendingAuto;
  if (job && !job.saved) {
    if (result.snapshot_id) void presentAutomatic(job, result.snapshot_id);
    else if (job.tries < 3 && Date.now() >= job.nextRetry) void saveAutomatic(job);
  }
  renderLive(result, sampledAt);
  notice('scan-status', result.mask_error ?? '');
  if (!job) {
    const state = Object.values(result.target).some(Boolean)
      ? (result.stable_frames > 0 ? 'Точное совпадение · удерживайте корзину в кадре.' : 'Сверьте разницу по видам.')
      : 'Задайте состав, чтобы сохранить снимок автоматически.';
    notice('basket-status', state);
  }
}, (error) => notice('scan-status', error.message, true));

async function presentAutomatic(job, id) {
  if (pendingAuto !== job) return;
  job.saved = true;
  byId('retry-auto').hidden = true;
  notice('basket-status', 'Набор собран');
  const link = byId('confirmation');
  link.dataset.snapshot = id;
  link.hidden = false;
  await refreshHistory();
}

async function saveAutomatic(job) {
  if (pendingAuto !== job || job.saved || job.saving) return;
  job.saving = true;
  job.tries += 1;
  byId('retry-auto').hidden = true;
  try {
    const saved = await request('/api/attempts/' + job.attempt + '/save', 'POST', {frame_id: job.frame});
    await presentAutomatic(job, saved.id);
  } catch (error) {
    if (pendingAuto !== job) return;
    job.nextRetry = Date.now() + 1000 * job.tries;
    byId('retry-auto').hidden = false;
    notice('basket-status', 'Снимок готов. ' + error.message, true);
  } finally {
    job.saving = false;
  }
}

function detachAttempt() {
  loop.stop();
  clearTimeout(liveTimer);
  liveOverlay.hidden = lateFrame.hidden = byId('live-rate').hidden = true;
  lastLiveAt = liveInterval = undefined;
  const previous = activeAttempt;
  activeAttempt = undefined;
  pendingAuto = undefined;
  byId('confirmation').hidden = byId('retry-auto').hidden = true;
  if (previous) request('/api/attempts/' + previous, 'DELETE').catch(() => {});
}

async function resetAttempt() {
  if (!stream) {
    writeCounts(lastResult);
    return;
  }
  detachAttempt();
  const generation = ++viewGeneration;
  writeCounts(null);
  byId('save').disabled = true;
  preview = null;
  lastResult = null;
  byId('preview').hidden = true;
  video.hidden = false;
  try {
    const frames = byId('stable-frames');
    const seconds = byId('stable-seconds');
    if (!frames.reportValidity() || !seconds.reportValidity()) return;
    const currentProfile = profile.value;
    const result = await request('/api/attempts', 'POST', {
      profile: currentProfile, target: target(), frames: frames.valueAsNumber, seconds: seconds.valueAsNumber,
    });
    if (generation !== viewGeneration || !stream) {
      request('/api/attempts/' + result.attempt_id, 'DELETE').catch(() => {});
      return;
    }
    activeAttempt = result.attempt_id;
    notice('basket-status', 'Проверяем текущий кадр…');
    loop.start({id: activeAttempt, profile: currentProfile, generation});
  } catch (error) {
    if (generation === viewGeneration) notice('basket-status', error.message, true);
  }
}

function stopCamera(retainFrame = true) {
  const lastCameraFrame = retainFrame && stream ? preview : undefined;
  ++cameraGeneration;
  ++viewGeneration;
  detachAttempt();
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
  video.hidden = true;
  byId('empty').hidden = Boolean(preview);
  byId('switch-label').hidden = true;
  byId('restart').disabled = true;
  byId('camera-label').textContent = startCameraLabel;
  byId('camera').dataset.active = 'false';
  byId('camera').disabled = false;
  notice('basket-status', 'Задайте цель и включите камеру.');
  if (lastCameraFrame) {
    const generation = viewGeneration;
    byId('save').disabled = true;
    renderFrame(lastCameraFrame, generation).catch(error => {
      if (generation === viewGeneration) notice('scan-status', error.message, true);
    });
  }
}

async function startCamera(deviceId) {
  stopCamera(false);
  const generation = cameraGeneration;
  byId('camera').disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Откройте приложение через localhost или HTTPS для доступа к камере.');
    const capture = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30},
        ...(deviceId ? {deviceId: {exact: deviceId}} : {facingMode: {ideal: 'environment'}})},
    });
    if (generation !== cameraGeneration) {
      capture.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = capture;
    photoFile = null;
    video.srcObject = stream;
    for (const track of stream.getVideoTracks()) track.addEventListener('ended', () => {
      if (generation === cameraGeneration) {
        stopCamera();
        notice('scan-status', 'Видеопоток остановлен. Включите камеру снова.', true);
      }
    });
    await video.play();
    if (generation !== cameraGeneration) return;
    byId('empty').hidden = true;
    byId('camera-label').textContent = 'Остановить камеру';
    byId('camera').dataset.active = 'true';
    byId('camera').disabled = false;
    byId('restart').disabled = false;
    notice('scan-status', '');
    await resetAttempt();
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === 'videoinput');
    if (generation !== cameraGeneration) return;
    const chooser = byId('devices');
    chooser.replaceChildren(...devices.map((device, index) => new Option(device.label || 'Камера ' + (index + 1), device.deviceId)));
    chooser.value = stream.getVideoTracks()[0].getSettings().deviceId;
    byId('switch-label').hidden = devices.length < 2;
  } catch (error) {
    if (generation !== cameraGeneration) return;
    stopCamera();
    const cameraErrors = {
      NotAllowedError: 'Разрешите доступ к камере в настройках браузера.',
      NotFoundError: 'Камера не найдена. Подключите камеру или загрузите фото.',
      NotReadableError: 'Камера занята или недоступна. Закройте другие приложения, использующие её.',
    };
    notice('scan-status', cameraErrors[error.name] ?? error.message, true);
  }
}

const countSummary = (result) => {
  const classes = [...appConfig.core, ...(appConfig.profiles.extended?.classes ?? [])];
  return Object.entries(result.counts).filter(([key, value]) => value || appConfig.core.some(fruit => fruit.key === key))
    .map(([key, value]) => (classes.find((fruit) => fruit.key === key)?.caption ?? key) + ' ' + value).join(' · ');
};

function updateHomeMetrics(history) {
  const fruits = history.reduce((total, item) => total + Object.values(item.counts).reduce((sum, count) => sum + count, 0), 0);
  byId('metric-snapshots').textContent = history.length;
  byId('metric-fruits').textContent = fruits;
  byId('stats-caption').hidden = history.length < 100;
}

let historyRequest = 0;
let clearingHistory = false;
async function refreshHistory() {
  const generation = ++historyRequest;
  try {
    const history = await request('/api/history');
    if (generation !== historyRequest) return;
    updateHomeMetrics(history);
    byId('history-list').replaceChildren(...history.map((item) => {
      const li = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.snapshotId = item.id;
      button.setAttribute('aria-pressed', String(selected?.id === item.id));
      const thumbnail = document.createElement('img');
      thumbnail.src = item.image_url;
      thumbnail.alt = '';
      thumbnail.loading = 'lazy';
      thumbnail.className = 'history-thumb';
      const label = document.createElement('span');
      label.className = 'history-entry';
      const source = document.createElement('strong');
      source.textContent = sources[item.source];
      const time = document.createElement('small');
      time.textContent = dates.format(new Date(item.captured_at));
      label.append(source, time);
      button.append(thumbnail, label);
      button.addEventListener('click', () => openSnapshot(item.id));
      li.append(button);
      return li;
    }));
    byId('clear-history').disabled = clearingHistory || !history.length;
    notice('history-status', history.length ? '' : 'Сохранённых снимков пока нет.');
  } catch (error) {
    if (generation === historyRequest) notice('history-status', error.message, true);
  }
}

async function clearHistory() {
  if (!window.confirm('Удалить все сохранённые снимки и расчёты КБЖУ? Восстановить их будет невозможно.')) return;
  const button = byId('clear-history');
  clearingHistory = true;
  button.disabled = true;
  try {
    await request('/api/history', 'DELETE');
  } catch (error) {
    notice('history-status', error.message, true);
    button.disabled = !byId('history-list').childElementCount;
    return;
  } finally {
    clearingHistory = false;
  }
  ++detailRequest;
  selected = undefined;
  byId('detail').hidden = true;
  byId('detail-image').removeAttribute('src');
  byId('history-list').replaceChildren();
  byId('confirmation').hidden = true;
  if (byId('scan-status').querySelector('a[href="#history"]')) notice('scan-status', '');
  await refreshHistory();
}

function nutrientSummary(values) {
  return nutritionFields.map(([key, label, unit]) =>
    (key === 'kcal' ? '' : label + ' ') + nutritionNumbers.format(values[key]) + ' ' + unit).join(' · ');
}

function displayNutrition(card) {
  byId('nutrition-result').hidden = !card;
  byId('nutrition-totals').replaceChildren(...(card ? nutritionFields : []).map(([key, name, unit]) => {
    const cell = document.createElement('div');
    const measure = document.createElement('strong');
    measure.textContent = nutritionNumbers.format(card.totals[key]) + ' ' + unit;
    cell.append(name, measure);
    return cell;
  }));
  for (const line of byId('mass-fields').querySelectorAll('.nutrition-portion')) {
    const portion = card?.portions[line.dataset.key];
    line.hidden = !portion;
    line.textContent = portion ? 'На ' + nutritionNumbers.format(portion.grams) + ' г · ' + nutrientSummary(portion) : '';
  }
}

function displayNutritionOptions(snapshot) {
  const reference = snapshot.nutrition_reference;
  const foods = Object.entries(reference.foods);
  byId('nutrition').hidden = !foods.length;
  byId('nutrition-source').textContent = reference.source;
  byId('mass-fields').replaceChildren(...foods.map(([key, food]) => {
    const item = document.createElement('article');
    item.className = 'nutrition-food';
    const heading = document.createElement('h4');
    heading.textContent = food.caption;
    const basis = document.createElement('p');
    basis.className = 'muted';
    basis.textContent = 'На ' + reference.basis_grams + ' г · ' + nutrientSummary(food.per_100g);
    const source = document.createElement('a');
    Object.assign(source, {href: food.source_url, target: '_blank', rel: 'noreferrer',
                           title: food.description, textContent: 'Запись USDA №' + food.per_100g.fdc_id});
    const footer = document.createElement('div');
    footer.className = 'nutrition-food-controls';
    const mass = document.createElement('label');
    mass.textContent = 'Масса, г';
    const input = document.createElement('input');
    Object.assign(input, {type: 'number', min: 0, max: 100000, step: 'any', inputMode: 'decimal', name: key,
                          value: snapshot.nutrition?.portions[key]?.grams ?? ''});
    input.setAttribute('aria-label', 'Масса в граммах — ' + food.caption);
    mass.append(input);
    footer.append(mass, source);
    const portion = document.createElement('p');
    portion.className = 'nutrition-portion';
    portion.dataset.key = key;
    item.append(heading, basis);
    if (food.note) {
      const note = document.createElement('p');
      note.className = 'muted';
      note.textContent = food.note;
      item.append(note);
    }
    item.append(footer, portion);
    return item;
  }));
  const missing = Object.keys(snapshot.counts).filter((key) => snapshot.counts[key] > 0 && !reference.foods[key]);
  const names = missing.map((key) => snapshot.detections.find((box) => box.key === key)?.caption ?? key);
  notice('nutrition-unavailable', names.length ? 'Нет справочных значений КБЖУ для этих плодов — ' + names.join(', ') : '');
  displayNutrition(snapshot.nutrition);
  notice('nutrition-error', '');
}

let detailRequest = 0;
async function openSnapshot(id) {
  const generation = ++detailRequest;
  try {
    const result = await request('/api/history/' + id);
    if (generation !== detailRequest) return;
    selected = result;
    for (const button of byId('history-list').querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button.dataset.snapshotId === id));
    }
    byId('detail').hidden = false;
    byId('detail-title').textContent = sources[result.source] + ' · ' + dates.format(new Date(result.captured_at));
    byId('detail-image').src = result.image_url;
    byId('detail-export').href = '/export/' + id + '.json';
    byId('detail-counts').textContent = countSummary(result) + (result.target ? ' | Цель: ' + countSummary({counts: result.target}) : '');
    byId('detail-model').textContent = 'Модель ' + result.model.file + (result.model.sha256 ? ' · ' + result.model.sha256.slice(0, 12) : ' · имитация');
    byId('masks').disabled = !(result.contours.length || appConfig.profiles[profile.value]?.has_masks);
    draw(byId('detail-overlay'), result);
    displayNutritionOptions(result);
  } catch (error) {
    if (generation === detailRequest) notice('history-status', error.message, true);
  }
}

function showProfile() {
  const report = appConfig.profiles[profile.value];
  const errors = appConfig.errors;
  const warning = appConfig.warnings?.[profile.value] ?? errors?.[profile.value + '_segment'];
  const supported = report && (report.classes.length + ' ' + (report.classes.length === 4 ? 'вида' : 'видов'));
  const masks = report?.has_masks ? 'Доступны контуры' : 'Контуры недоступны';
  notice('model-status', report ? [supported, masks, warning].filter(Boolean).join(' · ')
    : (errors?.[profile.value] ?? errors?.connection ?? 'Веса выбранного режима не подключены.'), !report);
  byId('masks').disabled = !(report?.has_masks || selected?.contours.length);
  byId('test-banner').hidden = !appConfig.test_mode;
}

function showRecognizedFruits() {
  byId('metric-core').textContent = appConfig.core.length;
  byId('recognized-fruits').replaceChildren(...appConfig.core.map((fruit) => {
    const item = document.createElement('li');
    item.dataset.fruit = fruit.key;
    item.textContent = fruit.caption;
    return item;
  }));
  const extended = appConfig.profiles.extended?.classes.length;
  notice('recognized-extended', extended ? 'В расширенном режиме доступны ' + extended + ' видов.' : '');
}

async function refreshModelStatus() {
  try {
    appConfig = await request('/api/config');
    showProfile();
    showRecognizedFruits();
    writeCounts(lastResult);
  } catch (error) {
    notice('model-status', error.message, true);
  }
}

async function submitPhoto(file) {
  stopCamera(false);
  const generation = viewGeneration;
  preview = lastResult = null;
  byId('preview').hidden = true;
  byId('empty').hidden = false;
  byId('save').disabled = true;
  writeCounts(null);
  const masks = maskToggle.checked && !maskToggle.disabled;
  notice('scan-status', masks ? 'Распознаём фрукты и строим контуры…' : 'Распознаём фрукты…');
  try {
    const query = new URLSearchParams({profile: profile.value, masks});
    const result = await request('/api/frames?' + query, 'POST', file);
    if (await renderFrame(result, generation)) {
      if (!masks && maskToggle.checked && !maskToggle.disabled) return addFrameContours(result, generation);
      notice('scan-status', result.mask_error ?? '');
    }
  } catch (error) {
    if (generation === viewGeneration) notice('scan-status', error.message, true);
  }
}

async function addFrameContours(frame, generation) {
  byId('save').disabled = true;
  notice('scan-status', 'Строим контуры для этого кадра…');
  try {
    const result = await request('/api/frames/' + frame.frame_id + '/contours', 'POST');
    if (await renderFrame(result, generation)) notice('scan-status', result.mask_error ?? '');
  } catch (error) {
    if (generation !== viewGeneration) return;
    notice('scan-status', error.message, true);
    byId('save').disabled = false;
  }
}

function navigateToScanner() {
  window.location.hash = '#studio';
  updateNavigation();
}

function openPhoto(file) {
  if (!file) return;
  notice('quick-status', '');
  navigateToScanner();
  photoFile = file;
  void submitPhoto(file);
}

function openCamera() {
  if (stream) stopCamera();
  else if (cameraIsPhotoOnly) byId('phone-camera').click();
  else void startCamera();
}

function bindQuickStart() {
  const dropZone = byId('drop-photo');
  dropZone.addEventListener('dragover', (event) => {
    if (!Array.from(event.dataTransfer.types).includes('Files')) return;
    event.preventDefault();
    dropZone.dataset.dragging = 'true';
  });
  dropZone.addEventListener('dragleave', (event) => {
    if (!dropZone.contains(event.relatedTarget)) delete dropZone.dataset.dragging;
  });
  dropZone.addEventListener('drop', (event) => {
    event.preventDefault();
    delete dropZone.dataset.dragging;
    if (byId('quick-photo').disabled) {
      notice('quick-status', 'Сканер ещё подключается. Повторите загрузку чуть позже.', true);
      return;
    }
    openPhoto(event.dataTransfer.files[0]);
  });
  byId('quick-camera').addEventListener('click', () => {
    navigateToScanner();
    openCamera();
  });
  byId('quick-example').addEventListener('click', () => {
    navigateToScanner();
    byId('scan-example').click();
  });
  for (const input of [photo, byId('quick-photo'), byId('phone-camera')]) {
    input.addEventListener('change', () => {
      const file = input.files[0];
      input.value = '';
      openPhoto(file);
    });
  }
  if (cameraIsPhotoOnly) byId('quick-camera-label').textContent = startCameraLabel;
  byId('camera-label').textContent = startCameraLabel;
}

async function bind() {
  appConfig = await request('/api/config');
  configureCounts();
  showProfile();
  showRecognizedFruits();
  writeCounts(null);
  window.setInterval(() => {
    if (appConfig.errors?.connection) refreshModelStatus();
  }, 5000);
  profile.addEventListener('change', () => {
    ++viewGeneration;
    preview = lastResult = null;
    byId('preview').hidden = byId('save').disabled = true;
    byId('empty').hidden = Boolean(stream);
    showProfile();
    if (stream) void resetAttempt();
    else if (photoFile) void submitPhoto(photoFile);
    else writeCounts(null);
  });
  byId('scan-example').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    const generation = viewGeneration;
    button.disabled = true;
    try {
      const response = await fetch('/assets/scanner-example.jpg');
      if (!response.ok) throw new Error('Не удалось загрузить фото для примера.');
      const file = await response.blob();
      if (generation !== viewGeneration) return;
      photoFile = file;
      await submitPhoto(file);
    } catch (error) {
      if (generation === viewGeneration) notice('scan-status', error.message, true);
    } finally {
      button.disabled = false;
    }
  });
  byId('camera').addEventListener('click', openCamera);
  byId('devices').addEventListener('change', (event) => startCamera(event.target.value));
  byId('restart').addEventListener('click', resetAttempt);
  for (const key of ['stable-frames', 'stable-seconds']) byId(key).addEventListener('change', resetAttempt);
  byId('retry-auto').addEventListener('click', () => { if (pendingAuto) saveAutomatic(pendingAuto); });
  byId('confirmation').addEventListener('click', (event) => openSnapshot(event.currentTarget.dataset.snapshot));
  byId('clear-history').addEventListener('click', clearHistory);
  byId('save').addEventListener('click', async () => {
    const frame = preview;
    if (!frame) return;
    try {
      const saved = await request('/api/frames/' + frame.frame_id + '/save', 'POST');
      notice('scan-status', 'Кадр сохранён.');
      await refreshHistory();
      await openSnapshot(saved.id);
      const link = document.createElement('a');
      link.href = '#history';
      link.textContent = 'Открыть снимок и КБЖУ';
      byId('scan-status').append(' ', link);
    } catch (error) { notice('scan-status', error.message, true); }
  });
  for (const id of ['boxes', 'masks']) byId(id).addEventListener('change', () => {
    if (id === 'masks' && maskToggle.checked && !stream && preview && !preview.mask_model) {
      void addFrameContours(preview, viewGeneration);
    } else if (preview && stream) {
      if (!liveOverlay.hidden) drawLive(preview);
      if (!lateFrame.hidden) void showLateFrame(preview);
      if (!byId('boxes').checked && !maskToggle.checked) lateFrame.hidden = true;
    } else if (preview) draw(byId('overlay'), preview);
    if (selected) draw(byId('detail-overlay'), selected);
  });
  new ResizeObserver(() => {
    if (stream && preview && !liveOverlay.hidden) drawLive(preview);
    else if (preview && !byId('preview').hidden) fitStage(preview, byId('preview'));
  }).observe(stage);
  byId('nutrition').addEventListener('submit', async (event) => {
    event.preventDefault();
    const id = selected.id;
    const masses = Object.fromEntries([...new FormData(event.currentTarget)]
      .filter(([, value]) => value !== '').map(([key, value]) => [key, Number(value)]));
    if (!Object.keys(masses).length) {
      notice('nutrition-error', 'Введите массу хотя бы одного вида фруктов.', true);
      return;
    }
    try {
      const card = await request('/api/history/' + id + '/nutrition', 'POST', {masses});
      if (selected?.id === id) {
        selected.nutrition = card;
        displayNutrition(card);
        notice('nutrition-error', '');
      }
    } catch (error) {
      if (selected?.id === id) notice('nutrition-error', error.message, true);
    }
  });
  window.addEventListener('pagehide', () => stopCamera(false));
  for (const id of ['quick-photo', 'quick-camera', 'quick-example']) byId(id).disabled = false;
  await refreshHistory();
}

function updateNavigation() {
  const hash = window.location.hash;
  const active = ['#studio', '#history'].includes(hash) ? hash : '#home';
  if (active !== '#studio' && (stream || byId('camera').disabled)) stopCamera();
  for (const id of ['home', 'studio', 'history']) byId(id).hidden = '#' + id !== active;
  for (const link of document.querySelectorAll('.top nav a')) {
    if (link.hash === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
  if (hash !== '#start') window.scrollTo(0, 0);
}

window.addEventListener('hashchange', updateNavigation);
updateNavigation();
bindQuickStart();
bind().catch((error) => {
  notice('model-status', error.message, true);
  notice('quick-status', error.message, true);
});
