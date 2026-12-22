// Run from the repository root with the local HTTP server running (site/README.md).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright-core');
const {unzipSync} = require('fflate');

async function checkFilm(page, url) {
  const video = page.locator('#film video');
  assert.equal(await video.getAttribute('src'), null);
  assert.equal(await video.getAttribute('poster'), null);
  await page.click('#watch-film');
  assert(await page.isVisible('#film[open]'));
  assert.equal(new URL(page.url()).searchParams.get('film'), '1');
  assert.equal(await video.getAttribute('src'), await page.locator('#film [download]').evaluate(a => a.href));
  if (await video.evaluate(v => v.canPlayType('video/mp4; codecs="avc1.64002A,mp4a.40.2"'))) {
    await page.waitForFunction(() => document.querySelector('#film video').currentTime > .1);
    assert.deepEqual(await video.evaluate(v => [v.videoWidth, v.videoHeight, Math.round(v.duration)]), [1920, 1080, 60]);
    await video.evaluate(v => { v.pause(); v.currentTime = 59; });
    await page.waitForFunction(() => {
      const v = document.querySelector('#film video');
      return !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime - 59) < .05;
    });
  }
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !new URL(location.href).searchParams.has('film'));
  assert(await video.evaluate(v => v.paused && !v.hasAttribute('src')));
  assert(await page.isVisible('#watch-film:focus'));

  await page.goto(new URL('?scene=3&film=1', url).href);
  await page.waitForSelector('#film[open] #play-film');
  assert(await video.evaluate(v => v.paused && !v.hasAttribute('src')));
  const apple = '?scene=2&explore=1&object=03_red_apple&wire=1';
  assert.equal(await page.getAttribute('#film-apple', 'href'), apple);
  assert.equal(await page.getAttribute('#film-notes', 'href'), 'https://github.com/DarkStars1922/TabletopSceneGen/blob/main/site/media/README.md');
  assert.match(fs.readFileSync('site/media/README.md', 'utf8'), /Cold Funk.*Kevin MacLeod.*creativecommons\.org\/licenses\/by\/4\.0/);
  await page.click('#film [data-close]');
  await page.waitForFunction(() => !new URL(location.href).searchParams.has('film'));
  assert.equal(new URL(page.url()).searchParams.get('scene'), '3');
  await page.goto(new URL(apple, url).href);
  await page.waitForSelector('#lab[open] #stage[data-state=ready]');
  assert.equal(await page.getAttribute('[data-action=wire]', 'aria-pressed'), 'true');
  assert.equal(await page.getAttribute('#objects [aria-pressed=true]', 'data-id'), '03_red_apple');
  assert.equal(await page.inputValue('#view'), 'detail');
  await page.click('[data-action=reset]');
  assert.equal(await page.inputValue('#view'), 'hero');
  await page.selectOption('#view', 'detail');
  await page.click('#objects [data-id="03_red_apple"]');
  assert.equal(await page.inputValue('#view'), 'hero');
  assert(await page.isDisabled('#view option[value=detail]'));
  await page.click('[data-action=wire]');
  assert(!new URL(page.url()).searchParams.has('wire'));
  await page.click('[data-action=wire]');
  assert.equal(new URL(page.url()).searchParams.get('wire'), '1');
  await page.click('#lab [data-close]');
  await page.waitForFunction(() => !new URL(location.href).searchParams.has('wire'));
}

async function checkHomeCamera(page) {
  const zoom = percent => page.waitForFunction(expected =>
    document.querySelector('#zoom-level').textContent === expected, percent + '%');
  await zoom(100);
  await page.click('[data-action=spin]');
  await page.click('[data-action=zoom-in]');
  await zoom(120);
  assert.equal(await page.getAttribute('[data-action=spin]', 'aria-pressed'), 'false');
  await page.click('[data-action=zoom-out]');
  await zoom(100);
  const box = await page.locator('#stage-home canvas').boundingBox();
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  const scroll = await page.evaluate(() => scrollY);
  await page.mouse.move(x, y);
  await page.mouse.wheel(0, -360);
  await page.waitForFunction(() => parseInt(document.querySelector('#zoom-level').textContent) > 100);
  assert.equal(await page.evaluate(() => scrollY), scroll);
  await page.mouse.down({button:'right'});
  await page.mouse.move(x + 55, y - 30, {steps:3});
  await page.mouse.up({button:'right'});
  assert(await page.isHidden('#lab'));
  assert(await page.isHidden('#pins'));
  await page.click('[data-action=reset]');
  await zoom(100);
  assert(await page.isVisible('.pin.left'));
}

async function checkArchitecture(page, comparison) {
  await page.click('nav a[href="#architecture"]');
  await page.waitForSelector('nav a[href="#architecture"][aria-current=location]');
  const exampleReady = page.locator('#trace-object:enabled');
  await exampleReady.waitFor();
  assert.match(await page.innerText('#step-facts'), /18 → 0/);
  assert.equal(await page.locator('.flow-lines .route[d]').count(), 10);
  await page.click('#present');
  for (const step of ['detect', 'depth', 'mesh', 'plane', 'dro', 'vlm', 'tsa', 'export']) {
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.getAttribute('#presentation [aria-pressed=true][data-step]', 'data-step'), step);
    assert.equal(new URL(page.url()).searchParams.get('step'), step);
    assert.equal(await page.locator('#step-facts dd').count(), 3);
    assert(await page.locator('#step-links a').count() >= 2);
  }
  await page.click('[data-step=vlm]');
  assert.match(await page.innerText('#step-facts'), /182\.2 cm → 23\.0 cm/);
  for (const scene of comparison.per_scene_raw) {
    const id = scene.scene_id.split('_').pop();
    await page.click('#presentation [data-scene="' + id + '"]');
    await exampleReady.waitFor();
    await page.click('[data-step=plane]');
    assert((await page.innerText('#step-facts')).includes(scene.plane_fit_rmse_mm.toFixed(3) + ' mm'));
    assert.equal(await page.getAttribute('[data-step=dro] img', 'src'), 'site/preview/mesh-' + id + '.webp');
    await page.locator('[data-step=dro] img').evaluate(img => img.decode());
  }
  await page.click('#presentation [data-scene="2"]');
  await exampleReady.waitFor();
  await page.click('[data-step=vlm]');
  assert.match(await page.innerText('#step-facts'), /桌面 → 粉色浅盘/);
  await page.click('#trace-object');
  await page.waitForSelector('#lab[open] #stage[data-state=ready]');
  assert.equal(await page.getAttribute('#objects [aria-pressed=true]', 'data-id'), '01_green_apple');
  assert.match(await page.innerText('#properties'), /粉色浅盘/);
  await page.keyboard.press('Escape');
  await page.waitForSelector('#lab', {state: 'hidden'});
  assert(await page.isVisible('#presentation[open]'));
  await page.keyboard.press('Escape');
  await page.waitForSelector('#architecture #present');
  await page.reload();
  await exampleReady.waitFor();
  assert.equal(await page.getAttribute('[data-step=vlm]', 'aria-pressed'), 'true');
  assert.match(await page.innerText('#step-facts'), /6\.4 cm → 8\.0 cm/);
  await page.click('#flow-next');
  assert.match(await page.innerText('#step-facts'), /9\.2 cm · 粉色浅盘/);
  await page.click('#flow-home');
  assert(!new URL(page.url()).searchParams.has('step'));
}

async function checkLecture(page, comparison) {
  const part = n => page.click('[data-part="' + n + '"]');
  const topic = n => page.click('[data-topic="' + n + '"]');
  const figure = tag => page.waitForSelector('#lesson-visual[data-diagram="' + tag + '"]');
  const selected = () => new URL(page.url()).searchParams;

  await page.click('nav a[href="#method"]');
  await page.click('#method [data-scene="3"]');
  await page.waitForSelector('.pipeline-frame img[src$="finish-3.webp"]');
  await page.click('#sketch');
  assert.equal(await page.locator('.diagram > img:visible').count(), 4);
  await page.click('#sketch');
  await page.click('[data-lesson="2.3"]');
  await figure('2.3');
  assert.match(await page.innerText('#lesson-visual'), /30\.6% → 62\.1%/);
  await page.reload();
  await figure('2.3');
  assert.equal(selected().get('scene'), '3');
  const oldLink = new URL(page.url());
  oldLink.searchParams.set('topic', '4');
  await page.goto(oldLink.href);
  await figure('2.1');
  assert.equal(selected().get('scene'), '3');
  assert(!selected().has('topic'));
  await page.click('#present');
  await part(1);
  assert.equal(await page.locator('.lesson-rail [aria-haspopup="dialog"], #notes, #lesson-duration, #part-time').count(), 0);
  for (let p = 1; p <= 3; p++) {
    assert.equal(await page.locator('#lesson [data-topic]').count(), 3);
    for (let t = 1; t <= 3; t++) {
      const tag = p + '.' + t;
      await figure(tag);
      assert.equal(selected().get('part'), String(p));
      assert.equal(Number(selected().get('topic') || 1), t);
      assert.equal(await page.getAttribute('#lesson [data-topic][aria-pressed=true]', 'data-topic'), String(t));
      assert((await page.innerText('#lesson-title')).trim().length > 0);
      assert.equal(await page.locator('#lesson-points p').count(), 3);
      assert(await page.locator('#lesson-links a').count() >= 2);
      await page.locator('#lesson-visual img').evaluateAll(images => Promise.all(images.map(img => img.decode())));
      if (tag === '1.1') {
        assert.equal(await page.locator('#lesson-visual .lesson-photo rect').count(), 8);
        assert.equal(await page.locator('.pipeline-frame .lesson-photo rect').count(), 8);
      }
      if (tag === '1.2') {
        await page.press('#lesson-range', 'End');
        assert.equal(await page.textContent('#lesson-visual output'), '2.00 m');
      }
      if (tag === '2.3') {
        await page.press('#lesson-range', 'ArrowRight');
        assert.equal(await page.inputValue('#lesson-range'), '1');
        await page.locator('#lesson-range').fill('30');
        assert.equal(await page.textContent('.lesson-svg .answer'), '100.0%');
        // Arrow keys adjust the focused slider. Return to the topic before testing chapter navigation.
        await page.focus('#lesson [data-topic][aria-pressed=true]');
      }
      if (tag === '3.2') {
        await page.press('#lesson-range', 'End');
        assert.match(await page.textContent('.plate-move'), /3\.0 mm/);
        assert.match(await page.textContent('.cup-move'), /15\.0 mm/);
      }
      if (tag === '3.3') {
        const rows = page.locator('.audit-grid tbody tr');
        assert.equal(await rows.count(), 4);
        for (const [j, scene] of comparison.per_scene_raw.entries()) {
          const cells = await rows.nth(j).locator('td').allTextContents();
          const refined = comparison.per_scene_refined[j];
          assert.equal(cells[1], scene.collisions + ' → ' + refined.collisions);
          assert.equal(cells[2], scene.max_pen_mm.toFixed(2) + ' → ' + refined.max_pen_mm.toFixed(2));
        }
      }
      if (t < 3) await page.click('#lesson-next');
    }
    if (p === 3) {
      await page.click('#presentation [data-scene="2"]');
      await topic(2);
      await figure('3.2');
      await page.click('#lesson-object:enabled');
      await page.waitForSelector('#lab[open] #stage[data-state=ready]');
      assert.equal(await page.getAttribute('#objects [aria-pressed=true]', 'data-id'), '01_green_apple');
      await page.keyboard.press('Escape');
      await page.waitForSelector('#lab', {state:'hidden'});
      await topic(3);
    }
    assert(await page.isVisible('#presentation[open]'));
    await page.keyboard.press('ArrowRight');
  }
  assert(await page.isVisible('.architecture-board'));
  assert(!selected().has('part') && !selected().has('topic'));
  await page.keyboard.press('Escape');
  await page.waitForSelector('#architecture #present');
}

async function checkSlideshow(page, url) {
  await page.emulateMedia({reducedMotion:'no-preference'});
  await page.goto(new URL('#architecture', url).href, {waitUntil:'domcontentloaded'});
  await page.waitForSelector('#trace-object:enabled');
  const gallery = page.locator('.photo-tabs [data-scene][aria-pressed=true]');
  for (const id of ['4','1','2','3','4']) {
    await page.waitForSelector('#architecture-view [data-scene="' + id + '"][aria-pressed=true]');
    await page.waitForSelector('#trace-object:enabled');
    assert.deepEqual(await gallery.evaluateAll(buttons => buttons.map(b => b.dataset.scene)), [id,id,id]);
    assert.equal(await page.getAttribute('.switcher [aria-pressed=true]', 'data-scene'), '4');
    assert.equal(await page.locator('.pipeline-frame').count(), 4);
    const paths = await page.locator('.gallery img,.pipeline-frame img,.flow-node img')
      .evaluateAll(images => images.map(img => img.getAttribute('src')));
    assert.equal(paths.length, 10);
    for (const path of paths) assert(path.includes('image_' + id) || path.endsWith('-' + id + '.webp'), path);
    assert((await page.getAttribute('#glb','href')).includes('image_' + id + '/'));
  }
  await page.click('#architecture-view .scene-play');
  assert.equal(new URL(page.url()).searchParams.get('scene'), '4');
  await page.click('#architecture-view .scene-play');
  await page.click('[data-step=mesh]');
  assert.equal(await page.getAttribute('#showcase .scene-play', 'aria-label'), '播放场景轮播');
  await page.click('#explain-step');
  assert.equal(await page.getAttribute('#lesson-visual','data-diagram'), '2.1');
  assert.equal(new URL(page.url()).searchParams.get('part'), '2');
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.getAttribute('#lesson-visual','data-diagram'), '2.2');
  await page.emulateMedia({reducedMotion:'reduce'});
  await page.click('[data-part="0"]');
}

async function check(browser, url) {
  const page = await browser.newPage({viewport: {width: 1280, height: 800}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', res => { if (res.status() >= 400) errors.push(res.url()); });
  await page.goto(url);
  const ready = page.locator('#stage[data-state="ready"]');
  await ready.waitFor();
  assert.equal(await page.getAttribute('.switcher [aria-pressed=true]', 'data-scene'), '4');
  assert.equal(await page.getAttribute('#motion', 'aria-label'), '播放页面动效');
  const initial = await page.locator('.pin.left').evaluate(el => el.style.left);
  await page.click('#motion');
  await page.waitForFunction(x => document.querySelector('.pin.left').style.left !== x, initial);
  await page.click('#motion');
  await page.click('[data-action=reset]');
  await checkHomeCamera(page);
  await page.click('[data-action=annotations]');
  assert(await page.isHidden('.pin.left'));
  assert(await page.isHidden('.dimension'));
  await page.click('[data-action=annotations]');
  await page.click('[data-action=spin]');
  assert(await page.isVisible('.draft'));
  assert(await page.isHidden('.dimension'));
  await page.click('[data-action=annotations]');
  assert.equal(await page.getAttribute('[data-action=spin]', 'aria-pressed'), 'false');
  assert(await page.isVisible('.pin.left'));
  await page.click('[data-mode=points]');
  await page.click('.intro [data-explore]');
  assert.equal(await page.getAttribute('[data-action=points]', 'aria-pressed'), 'true');
  await page.click('[data-action=wire]');
  assert.equal(await page.getAttribute('[data-action=points]', 'aria-pressed'), 'false');
  await page.click('#lab [data-close]');
  await page.waitForSelector('#stage-home [data-mode=surface][aria-pressed=true]');
  await page.click('.metrics a');
  assert.match(await page.innerText('#measure'), /114\.31 mm/);

  const summary = JSON.parse(fs.readFileSync('outputs/final_project_summary.json'));
  const results = summary.neural_vlm_comparison.per_scene_refined;
  for (const scene of results) {
    const id = scene.scene_id.split('_').pop();
    const dir = 'outputs/colab_vlm_refined/' + scene.scene_id + '/';
    const layout = JSON.parse(fs.readFileSync(dir + 'scene_layout.json'));
    await page.click('.switcher [data-scene="' + id + '"]');
    await ready.waitFor();
    assert.equal(await page.getAttribute('#glb', 'href'), dir + 'scene_assembled.glb');
    assert.equal(await page.locator('#stability i').count(), scene.objects);
    const {shape, width_m, depth_m} = layout.table;
    const width = Math.round(width_m * 100), depth = Math.round(depth_m * 100);
    const measures = shape === 'round' ? ['Ø ' + width + ' cm'] : [width + ' cm', depth + ' cm'];
    assert.deepEqual(await page.locator('.dimension:visible text').allTextContents(), measures);
    assert.equal(await page.getAttribute('#source-photo','href'), 'data/raw_images/real_world/' + scene.scene_id + '.png');
    const previous = await page.innerText('#progress');
    await page.click('.step-object[data-delta="1"]');
    assert.notEqual(await page.innerText('#progress'), previous);
    const index = Number((await page.innerText('#progress')).split('/')[0]) - 1;
    await page.click('#focus-object');
    assert.equal(await page.getAttribute('#objects [aria-pressed=true]', 'data-id'), layout.objects[index].instance_id);
    await page.click('#objects [aria-pressed=true]');
    assert.equal(await page.locator('#objects button').count(), scene.objects);
    for (const obj of layout.objects) {
      await page.click('#objects [data-id="' + obj.instance_id + '"]');
      const properties = await page.innerText('#properties');
      assert(properties.includes(obj.name));
      assert.equal(await page.getAttribute('#properties a','href'), dir + obj.mesh_path);
      if (obj.instance_id === '03_red_apple') {
        assert(properties.includes('粉色浅盘'));
        await page.reload();
        await ready.waitFor();
        assert((await page.innerText('#properties')).includes('粉色浅盘'));
      }
    }
    await page.click('#lab [data-close]');
    const [download] = await Promise.all([page.waitForEvent('download'), page.click('#pack')]);
    const files = unzipSync(fs.readFileSync(await download.path()));
    assert.equal(Object.keys(files).length, 3 + 3 * (scene.objects + 1));
    for (const [key, bytes] of Object.entries(files)) {
      assert.deepEqual(Buffer.from(bytes), fs.readFileSync(dir + key));
      if (!key.startsWith('simulation/')) continue;
      for (const match of Buffer.from(bytes).toString().matchAll(/"\.\.\/(assets\/[^"]+\.obj)"/g)) {
        assert(files[match[1]], match[1]);
      }
    }
    console.log(scene.scene_id, scene.objects, 'instances;', Object.keys(files).length, 'ZIP entries');
  }

  await page.click('[data-figure="1"]');
  for (let i = 1; i <= 6; ++i) {
    await page.locator('.picture img').evaluate(img => img.decode());
    assert.equal(await page.innerText('.pager span'), i + ' / 6');
    await page.keyboard.press('ArrowRight');
  }
  await page.keyboard.press('Escape');
  await checkArchitecture(page, summary.neural_vlm_comparison);
  await checkLecture(page, summary.neural_vlm_comparison);
  await checkSlideshow(page, url);
  await page.setViewportSize({width: 360, height: 760});
  await page.click('#menu');
  await page.click('nav a[href="#architecture"]');
  await page.click('[data-step=dro]');
  assert.equal(await page.getAttribute('[data-step=dro]', 'aria-pressed'), 'true');
  assert(await page.isVisible('#flow-bbox'));
  await page.click('#explain-step');
  await page.waitForSelector('#lesson-visual[data-diagram="2.3"]');
  assert(await page.isVisible('#lesson-range'));
  assert.equal(await page.locator('#lesson [data-topic]:visible').count(), 3);
  await page.click('#lesson-next');
  await page.waitForSelector('#lesson-visual[data-diagram="3.1"]');
  await page.click('#lesson-prev');
  await page.waitForSelector('#lesson-visual[data-diagram="2.3"]');
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.click('#menu');
  await page.click('nav a[href="#ablation"]');
  await page.click('[data-study="geometry"]');
  assert.match(await page.innerText('#geometry'), /83.0%/);
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.route('**/scene_assembled.glb', route => route.abort());
  await page.goto(url);
  await page.waitForSelector('#stage[data-state=error]');
  assert(await page.isVisible('#poster'));
  await page.click('#menu');
  await page.click('nav a[href="#architecture"]');
  await page.waitForSelector('#trace-object:enabled');
  assert.match(await page.innerText('#step-facts'), /18 → 0/);
  await page.unroute('**/scene_assembled.glb');
  await page.click('.stage-status button');
  await ready.waitFor();
  await checkFilm(page, url);

  await page.goto(new URL('viewer/index.html', url).href);
  await page.waitForFunction(() => document.querySelector('#status-toast')?.textContent.startsWith('Loaded'));
  assert.match(await page.innerText('#status-toast'), /^Loaded real_image_4 /);
  assert.match(await page.innerText('#scene-select option:checked'), /^\[colab_vlm_refined\] real_image_4 /);
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({args: ['--enable-unsafe-swiftshader']});
  try {
    await check(browser, process.argv[2] || 'http://127.0.0.1:8088/');
  } finally {
    await browser.close();
  }
})();
