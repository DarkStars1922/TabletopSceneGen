// Run from the repository root with the local HTTP server running (site/README.md).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright-core');
const {unzipSync} = require('fflate');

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

async function check(browser, url) {
  const page = await browser.newPage({viewport: {width: 1280, height: 800}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', res => { if (res.status() >= 400) errors.push(res.url()); });
  await page.goto(url);
  const ready = page.locator('#stage[data-state="ready"]');
  await ready.waitFor();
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
  await page.setViewportSize({width: 360, height: 760});
  await page.click('#menu');
  await page.click('nav a[href="#architecture"]');
  await page.click('[data-step=dro]');
  assert.equal(await page.getAttribute('[data-step=dro]', 'aria-pressed'), 'true');
  assert(await page.isVisible('#flow-bbox'));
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

  await page.goto(new URL('viewer/index.html', url).href);
  await page.waitForFunction(() => document.querySelector('#status-toast')?.textContent.startsWith('Loaded'));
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
