const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 760, height: 700 } });
  for (const f of process.argv.slice(2)) {
    await p.goto('file://' + f);
    await p.screenshot({ path: f.replace('.svg', '.png'), fullPage: true });
  }
  await b.close();
})();
