// 在仓库根目录执行 node --test tools/test_xor_lab.cjs。无需安装 npm 包。
const test = require('node:test');
const assert = require('node:assert/strict');
const rows = require('../Visualizations/xor-lab/model.js');
test('默认权重实现异或，两个正例映射到同一位置', () => {
  const values = rows();
  assert.deepEqual(values.map(r=>r.output), [0,1,1,0]);
  assert.deepEqual(values.map(r=>[r.h1,r.h2]), [[0,0],[1,0],[1,0],[2,1]]);
});
test('覆盖滑块全部组合，恒等映射无法分对四点', () => {
  // 步长 1/4 可以在二进制中精确表示，不会因舍入而跳过端点。
  for(let b=0;b<=2;b+=.25)for(let w=-3;w<=1;w+=.25){
    assert.ok(rows(false,b,w).some(r=>r.output!==r.target));
  }
});
test('分数刚好等于 0.5 时也算 1', () => {
  // 对 11，分数是 2 + w；对比边界及其下方一个步长。
  assert.equal(rows(true,1,-1.5)[3].output,1);
  assert.equal(rows(true,1,-1.75)[3].output,0);
});
