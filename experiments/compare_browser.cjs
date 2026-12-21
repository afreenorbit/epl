// Verify and screenshot the running name-based comparison view.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const url = process.env.HALFSPACE_WEB_URL || 'http://127.0.0.1:18763';
const output = process.argv[2];

(async () => {
  const browser = await chromium.launch({
    channel: process.env.BROWSER_BINARY ? undefined : 'chrome',
    executablePath: process.env.BROWSER_BINARY,
  });
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 1030}, deviceScaleFactor: 2});
    await page.goto(url + '/compare');
    await page.getByRole('columnheader', {name: /Bukayo Saka/}).waitFor();
    await page.getByRole('columnheader', {name: /Mohamed Salah/}).waitFor();
    const compare = page.getByRole('button', {name: 'Compare', exact: true});
    await page.getByLabel('Second player').selectOption('Cole Palmer');
    const reply = page.waitForResponse(result => result.url().includes('/api/players/compare?'));
    await compare.click();
    const result = await reply;
    assert.equal(result.status(), 200);
    assert.deepEqual((await result.json()).players.map(player => player.player), ['Bukayo Saka', 'Cole Palmer']);
    await page.getByRole('columnheader', {name: /Cole Palmer/}).waitFor();
    assert.equal(new URL(page.url()).searchParams.get('right'), 'Cole Palmer');
    await page.reload();
    await page.getByRole('columnheader', {name: /Cole Palmer/}).waitFor();
    if (output) {
      await page.screenshot({path: output, animations: 'disabled'});
    }
    console.log('Comparison API, live table, and reloadable link verified.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
