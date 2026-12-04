import test from 'node:test';
import assert from 'node:assert/strict';
import { CameraLoop } from '../fruitbasket/static/camera.mjs';

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return {promise, resolve};
}

test('camera serializes requests and discards a stale result on camera switch', async () => {
  const requests = [];
  const rendered = [];
  const firstStarted = deferred();
  const secondStarted = deferred();
  const secondRendered = deferred();
  const loop = new CameraLoop((session, sequence, signal) => {
    const frame = deferred();
    requests.push({session, sequence, signal, frame});
    if (session === 'front') firstStarted.resolve();
    if (session === 'back') secondStarted.resolve();
    return frame.promise;
  }, (result) => {
    rendered.push(result);
    secondRendered.resolve();
  }, assert.fail, 20);
  try {
    loop.start('front');
    await firstStarted.promise;
    assert.equal(requests.length, 1);
    loop.start('back');
    await secondStarted.promise;
    assert.equal(requests[0].signal.aborted, true);
    assert.equal(requests[1].sequence, 1);
    requests[0].frame.resolve('old frame');
    requests[1].frame.resolve('current frame');
    await secondRendered.promise;
    assert.deepEqual(rendered, ['current frame']);
  } finally {
    loop.stop();
  }
});
