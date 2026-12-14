// A single clock for the photo comparison and the architecture walkthrough.
// Rotate stills, never the live Three.js model or a user's camera.
export function createSlideshow({pinned, next, prepare, show, onHold, onPlay}) {
  const buttons = [...document.querySelectorAll('.scene-play')];
  const visible = new Set();
  const duration = 5000;
  let timer, rings = [];
  let paused = pinned, motion = true, blocked = false;
  const enabled = () => !paused && motion;
  function schedule() {
    clearTimeout(timer);
    timer = null;
    rings.forEach(ring => ring.cancel());
    rings = [];
    const playing = enabled();
    for (const button of buttons) {
      button.title = playing ? '暂停场景轮播' : '播放场景轮播';
      button.setAttribute('aria-label', button.title);
      button.querySelector('use').setAttribute('href', 'site/icons.svg#' + (playing ? 'pause' : 'play'));
    }
    for (const el of document.querySelectorAll('.flow-detail, .case-row [aria-live]')) {
      el.setAttribute('aria-live', playing ? 'off' : 'polite');
    }
    if (!visible.size || !playing || blocked) return;

    const id = next();
    // A slow network should extend the current slide, not mix two scenes.
    const ready = prepare(id).catch(error => {
      console.warn('Scene preview:', error);
      return false;
    });
    rings = buttons.map(button => button.querySelector('.progress').animate(
      [{strokeDashoffset: 1}, {strokeDashoffset: 0}], {duration, fill:'forwards'}));
    const handle = timer = setTimeout(async () => {
      const loaded = await ready;
      if (timer !== handle) return;
      if (!loaded) return pause();
      show(id);
      for (const img of document.querySelectorAll('.gallery img, .steps .diagram, .flow-node img, #lesson-visual')) {
        img.animate([{opacity:.28}, {opacity:1}], {duration:380, easing:'ease-out'});
      }
      schedule();
    }, duration);
  }
  function pause() {
    if (paused) return;
    paused = true;
    schedule();
  }
  for (const button of buttons) {
    button.onclick = () => {
      if (enabled()) {
        pause();
        onHold();
        return;
      }
      onPlay();
      paused = false;
      motion = true; // Explicit opt-in affects only the slides.
      schedule();
    };
  }
  const observer = new IntersectionObserver(changes => {
    for (const entry of changes) {
      if (entry.intersectionRatio >= .3) visible.add(entry.target);
      else visible.delete(entry.target);
    }
    schedule();
  }, {threshold: .3});
  for (const el of document.querySelectorAll('.gallery, .steps, .architecture-board, #lesson')) observer.observe(el);
  for (const el of document.querySelectorAll('#showcase, #method, #architecture-view')) {
    el.addEventListener('focusin', event => {
      if (event.target.matches(':focus-visible') && !event.target.closest('#present, .scene-play')) pause();
    });
  }
  return {
    pause,
    setMotion(value) { motion = value; schedule(); },
    block(value) {
      if (value === blocked) return;
      blocked = value;
      schedule();
    }
  };
}
