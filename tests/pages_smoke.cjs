// Run from the repository root with the local HTTP server running (site/README.md).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright-core');
const {unzipSync} = require('fflate');

async function check(browser, url) {
  const page = await browser.newPage({viewport: {width: 1280, height: 800}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', res => { if (res.status() >= 400) errors.push(res.url()); });
  await page.goto(url);
  const ready = page.locator('#stage[data-state="ready"]');
  await ready.waitFor();
  const summary = JSON.parse(fs.readFileSync('outputs/final_project_summary.json'));
  const results = summary.neural_vlm_comparison.per_scene_refined;
  for (const scene of results) {
    const id = scene.scene_id.split('_').pop();
    const dir = 'outputs/colab_vlm_refined/' + scene.scene_id + '/';
    const layout = JSON.parse(fs.readFileSync(dir + 'scene_layout.json'));
    await page.click('.switcher [data-scene="' + id + '"]');
    await ready.waitFor();
    assert.equal(await page.getAttribute('#glb', 'href'), dir + 'scene_assembled.glb');
    await page.click('.intro [data-explore]');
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
  await page.setViewportSize({width: 360, height: 760});
  await page.click('#menu');
  await page.click('nav a[href="#ablation"]');
  await page.click('[data-study="geometry"]');
  assert.match(await page.innerText('#geometry'), /83.0%/);
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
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
