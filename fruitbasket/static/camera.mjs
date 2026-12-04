export class CameraLoop {
  constructor(process, onFrame, onError, interval = 360) {
    this.process = process;
    this.onFrame = onFrame;
    this.onError = onError;
    this.interval = interval;
    this.generation = 0;
  }

  start(session) {
    this.stop();
    let sequence = 0;
    const generation = this.generation;
    const tick = async () => {
      if (generation !== this.generation) return;
      this.controller = new AbortController();
      try {
        const result = await this.process(session, ++sequence, this.controller.signal);
        if (generation === this.generation) await this.onFrame(result, session);
      } catch (error) {
        if (generation === this.generation && error.name !== 'AbortError') this.onError(error);
      }
      if (generation === this.generation) this.timer = setTimeout(tick, this.interval);
    };
    this.timer = setTimeout(tick, 0);
  }

  stop() {
    ++this.generation;
    clearTimeout(this.timer);
    this.controller?.abort();
  }
}
