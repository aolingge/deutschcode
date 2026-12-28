// 在仓库根目录执行 node --test tools/test_xor_lab.cjs。无需安装 npm 包。
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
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
test('四个输入都有德语/中文逐步讲解，列出隐藏单元和分数', () => {
  const explainRow = rows.explainRow;
  assert.equal(typeof explainRow, 'function');
  for (const [relu, nameDe, nameZh] of [[true, 'ReLU', 'ReLU'], [false, 'Identität', '恒等映射']]) {
    const data = rows(relu, 1, -2);
    for (const row of data) {
      const info = explainRow(row, relu, 1, -2);
      assert.equal(info.steps.length, 5);
      assert.deepEqual(info.hidden, { h1: row.h1, h2: row.h2 });
      assert.equal(info.score, row.score);
      assert.equal(info.output, row.output);
      assert.equal(info.target, row.target);
      assert.equal(info.correct, row.output === row.target);
      for (const step of info.steps) {
        assert.ok(step.de.length > 0 && step.zh.length > 0);
        assert.ok(!/NaN|undefined/.test(step.de + step.zh));
      }
      assert.match(info.steps[0].de, new RegExp(`\\(${row.x}, ${row.y}\\)`));
      assert.match(info.steps[1].de, new RegExp(nameDe));
      assert.match(info.steps[1].zh, new RegExp(nameZh));
      assert.match(info.steps[1].de, /h₁/);
      assert.match(info.steps[2].de, /h₂/);
      assert.match(info.steps[3].de, /Score/);
      assert.match(info.steps[3].zh, /分数/);
      assert.ok(info.steps[1].de.includes(String(row.h1)));
      assert.ok(info.steps[2].de.includes(String(row.h2)));
      assert.ok(info.steps[3].de.includes(String(row.score)) && info.steps[3].zh.includes(String(row.score)));
      assert.ok(info.steps[4].de.includes(row.score >= 0.5 ? '≥' : '<'));
      assert.ok(info.steps[4].zh.includes(row.score >= 0.5 ? '≥' : '<'));
    }
  }
});
test('四个输入的默认输出与目标逐一对应', () => {
  const data = rows(true, 1, -2);
  assert.deepEqual(data.map(r => ['' + r.x + r.y, r.h1, r.h2, r.score, r.output, r.target]), [
    ['00', 0, 0, 0, 0, 0],
    ['01', 1, 0, 1, 1, 1],
    ['10', 1, 0, 1, 1, 1],
    ['11', 2, 1, 0, 0, 0]
  ]);
});
test('滑块网格中所有 0.5 边界点都预测为 1，邻近下方点为 0', () => {
  let reluBoundaries = 0, identityBoundaries = 0;
  for (const relu of [true, false]) for (let b = 0; b <= 2; b += .25) for (let w = -3; w <= 1; w += .25) {
    for (const row of rows(relu, b, w)) {
      if (row.score === .5) {
        assert.equal(row.output, 1, `score=0.5 应判为 1：relu=${relu} b=${b} w=${w} 输入=${row.x}${row.y}`);
        assert.equal(row.score >= .5, true);
        if (relu) reluBoundaries++; else identityBoundaries++;
      }
    }
  }
  assert.ok(reluBoundaries > 0, '网格中应至少找到一个 ReLU 的 0.5 边界点');
  assert.ok(identityBoundaries > 0, '网格中应至少找到一个恒等映射的 0.5 边界点');
  // ReLU：b=1 时 11 的分数是 2 + w，w=-1.5 恰为 0.5，降到 -1.75 后为 0.25。
  assert.equal(rows(true, 1, -1.5)[3].score, .5);
  assert.equal(rows(true, 1, -1.5)[3].output, 1);
  assert.equal(rows(true, 1, -1.75)[3].score, .25);
  assert.equal(rows(true, 1, -1.75)[3].output, 0);
  // 恒等映射：b=0.75 时 01/10 的分数是 1 + 0.25w，w=-2 恰为 0.5，降到 -2.25 后为 0.4375。
  assert.equal(rows(false, .75, -2)[1].score, .5);
  assert.equal(rows(false, .75, -2)[1].output, 1);
  assert.equal(rows(false, .75, -2)[2].score, .5);
  assert.equal(rows(false, .75, -2)[2].output, 1);
  assert.equal(rows(false, .75, -2.25)[1].score, .4375);
  assert.equal(rows(false, .75, -2.25)[1].output, 0);
});
test('分数恰好等于 0.5 时讲解注明边界，低于阈值时不注明', () => {
  const explainRow = rows.explainRow;
  // ReLU、b=1、w=-1.5：输入 11 的分数是 2 + 1 × (-1.5) = 0.5，正好落在阈值上。
  const boundary = rows(true, 1, -1.5)[3];
  assert.equal(boundary.score, 0.5);
  const boundaryInfo = explainRow(boundary, true, 1, -1.5);
  const boundaryStep = boundaryInfo.steps[4];
  assert.ok(boundaryStep.de.includes('genau auf der Schwelle') && boundaryStep.de.includes('≥ 0,5'), '边界德语提示缺失');
  assert.ok(boundaryStep.zh.includes('正好等于阈值') && boundaryStep.zh.includes('≥ 0.5'), '边界中文提示缺失');
  assert.ok(boundaryStep.de.includes('1') && boundaryStep.zh.includes('1'));
  // 同一设置降到 w=-1.75：输入 11 的分数是 0.25，低于阈值，不应出现边界提示。
  const below = rows(true, 1, -1.75)[3];
  assert.equal(below.score, 0.25);
  const belowStep = explainRow(below, true, 1, -1.75).steps[4];
  assert.ok(!belowStep.de.includes('genau auf der Schwelle'));
  assert.ok(!belowStep.zh.includes('正好等于阈值'));
  // 恒等映射、b=0.75、w=-2：输入 01 时 h₁=1、h₂=0.25，分数为 1 + (-2) × 0.25 = 0.5。
  const identityBoundary = rows(false, 0.75, -2)[1];
  assert.equal(identityBoundary.score, 0.5);
  const identityStep = explainRow(identityBoundary, false, 0.75, -2).steps[4];
  assert.ok(identityStep.de.includes('genau auf der Schwelle'));
  assert.ok(identityStep.zh.includes('正好等于阈值'));
  // 非边界点（默认 11 分数为 0）不包含提示。
  const normalStep = explainRow(rows(true, 1, -2)[3], true, 1, -2).steps[4];
  assert.ok(!normalStep.de.includes('genau auf der Schwelle'));
  assert.ok(!normalStep.zh.includes('正好等于阈值'));
});
test('讲解中分数显示与阈值符号一致：四舍五入到 0.5 但原始值略低于 0.5 时不出现“0.5 < 0.5”', () => {
  const explainRow = rows.explainRow;
  // ReLU、b=1、w=-1.50001：输入 11 的原始分数是 2 + (-1.50001) = 0.49999，低于阈值；
  // 但四位小数四舍五入后会显示成 0.5，旧文本会写成“0.5 < 0.5”。
  const row = rows(true, 1, -1.50001)[3];
  assert.ok(row.score < 0.5 && Number(row.score.toFixed(4)) === 0.5);
  assert.equal(row.output, 0);
  const info = explainRow(row, true, 1, -1.50001);
  const scoreStep = info.steps[3];
  const thresholdStep = info.steps[4];
  // 步骤 4（分数）与步骤 5（阈值）必须使用同一个分数文本。
  const scoreDe = scoreStep.de.split(' = ').pop().replace(/\.$/, '');
  const scoreZh = scoreStep.zh.split(' = ').pop().replace(/。$/, '');
  assert.equal(scoreDe, scoreZh);
  assert.ok(thresholdStep.de.includes(`Schwelle: ${scoreDe} < 0,5`), `德语阈值步骤应与真实分数一致：${thresholdStep.de}`);
  assert.ok(thresholdStep.zh.includes(`阈值：${scoreZh} < 0.5`), `中文阈值步骤应与真实分数一致：${thresholdStep.zh}`);
  assert.ok(!thresholdStep.de.includes('0.5 <') && !thresholdStep.de.includes('0,5 <'));
  assert.ok(!thresholdStep.zh.includes('0.5 <'));
  assert.equal(Number(scoreDe) < 0.5, true);
  // 阈值提示只在原始分数恰好等于 0.5 时出现，这里略低于 0.5，不应出现。
  assert.ok(!thresholdStep.de.includes('genau auf der Schwelle'));
  assert.ok(!thresholdStep.zh.includes('正好等于阈值'));
  // 同理在恒等映射的非网格参数下检查步骤 4 与步骤 5 文本一致且符号不矛盾。
  for (const delta of [-1e-5, 1e-5]) {
    const b = 0.75, w = -2 + delta;
    const r = rows(false, b, w)[1];
    const i = explainRow(r, false, b, w);
    const text = i.steps[3].de.split(' = ').pop().replace(/\.$/, '');
    const symbol = r.score >= 0.5 ? '≥' : '<';
    assert.ok(i.steps[4].de.includes(`Schwelle: ${text} ${symbol} 0,5`));
    assert.ok(i.steps[4].zh.includes(`阈值：${text} ${r.score >= 0.5 ? '≥' : '<'} 0.5`));
    assert.equal(Number(text) >= 0.5, r.score >= 0.5);
  }
  // 网格内参数的显示文本保持四位小数格式不变。
  const gridInfo = explainRow(rows(true, 1, -1.5)[3], true, 1, -1.5);
  assert.ok(gridInfo.steps[3].de.includes('= 0.5.'));
  assert.ok(gridInfo.steps[4].de.includes('Schwelle: 0.5 ≥ 0,5'));
});
test('ReLU 截断提示：负的自变量注明被截成 0，非负输入与恒等映射不提示且数值不变', () => {
  const explainRow = rows.explainRow;
  // ReLU、b=1、输入 00：s=0 非负，但 s − b = −1 被截成 0，只有 h₂ 步骤需要说明截断。
  const truncated = explainRow(rows(true, 1, -2)[0], true, 1, -2);
  const h1Step = truncated.steps[1];
  const h2Step = truncated.steps[2];
  assert.ok(h1Step.de.includes('f(0) = 0') && !h1Step.de.includes('abgeschnitten'));
  assert.ok(h1Step.zh.includes('f(0) = 0') && !h1Step.zh.includes('截断'));
  assert.ok(h2Step.de.includes('f(-1) = 0'), `应为 f(-1) = 0：${h2Step.de}`);
  assert.ok(h2Step.zh.includes('f(-1) = 0'), `应为 f(-1) = 0：${h2Step.zh}`);
  assert.ok(h2Step.de.includes('Der negative Wert -1 wird durch ReLU auf 0 abgeschnitten.'), `德语截断提示缺失：${h2Step.de}`);
  assert.ok(h2Step.zh.includes('负值 -1 被 ReLU 截断为 0。'), `中文截断提示缺失：${h2Step.zh}`);
  // 追加说明不能改变讲解对象里的任何数值结果与步骤数量。
  assert.equal(truncated.steps.length, 5);
  assert.deepEqual(truncated.hidden, { h1: 0, h2: 0 });
  assert.equal(truncated.score, 0);
  assert.equal(truncated.output, 0);
  assert.equal(truncated.target, 0);
  assert.equal(truncated.correct, true);
  // 非整数偏移 b=0.25 同样触发截断提示：s − b = −0.25 被截成 0。
  const smallB = explainRow(rows(true, 0.25, -2)[0], true, 0.25, -2);
  assert.ok(smallB.steps[2].de.includes('f(-0.25) = 0') && smallB.steps[2].de.includes('Der negative Wert -0.25 wird durch ReLU auf 0 abgeschnitten.'));
  assert.ok(smallB.steps[2].zh.includes('f(-0.25) = 0') && smallB.steps[2].zh.includes('负值 -0.25 被 ReLU 截断为 0。'));
  assert.equal(smallB.hidden.h2, 0);
  // b=0 时 s − b = 0 恰好等于 0，不是负数，因此不出现截断提示。
  const zeroB = explainRow(rows(true, 0, -2)[0], true, 0, -2);
  assert.ok(zeroB.steps[2].de.includes('f(0) = 0'));
  assert.ok(!zeroB.steps[2].de.includes('abgeschnitten'));
  assert.ok(!zeroB.steps[2].zh.includes('截断'));
  // ReLU、输入 01、b=1：s=1 且 s − b = 0，两步自变量都非负，都不应提示截断。
  const nonNegative = explainRow(rows(true, 1, -2)[1], true, 1, -2);
  for (const step of nonNegative.steps) {
    assert.ok(!step.de.includes('abgeschnitten'));
    assert.ok(!step.zh.includes('截断'));
  }
  // 恒等映射、b=1、输入 00：s − b = −1 原样保留为 h₂ = −1，不能误称负值被截成 0。
  const identity = explainRow(rows(false, 1, -2)[0], false, 1, -2);
  assert.ok(identity.steps[2].de.includes('f(-1) = -1'));
  assert.ok(identity.steps[2].zh.includes('f(-1) = -1'));
  assert.ok(!identity.steps[2].de.includes('abgeschnitten'));
  assert.ok(!identity.steps[2].zh.includes('截断'));
  // 合成一个 s 为负的行，验证 h₁ 步骤也会说明截断，而分数仍按 f(s)=0 计算。
  const negativeSum = explainRow({ x: -1, y: 0, h1: 0, h2: 0, score: 0, output: 0, target: 0 }, true, 1, -2);
  assert.ok(negativeSum.steps[1].de.includes('f(-1) = 0') && negativeSum.steps[1].de.includes('abgeschnitten'));
  assert.ok(negativeSum.steps[1].zh.includes('f(-1) = 0') && negativeSum.steps[1].zh.includes('截断'));
  assert.ok(negativeSum.steps[2].de.includes('f(-2) = 0') && negativeSum.steps[2].de.includes('abgeschnitten'));
  assert.ok(negativeSum.steps[2].zh.includes('f(-2) = 0') && negativeSum.steps[2].zh.includes('截断'));
  assert.equal(negativeSum.score, 0);
});
// 用最小假 DOM 直接运行页面内联脚本，验证选择、猜测、查看、重置逻辑，无需安装浏览器依赖。
function mountPage() {
  const root = path.resolve(__dirname, '..', 'Visualizations', 'xor-lab');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  const inline = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.equal(inline.length, 1);
  const nodes = {};
  // 记录页面代码对表格行调用 focus() 的顺序，用来断言键盘切换后焦点恢复到新渲染的行。
  const focusLog = [];
  const make = (id, extra) => (nodes[id] = Object.assign({ id, innerHTML: '', textContent: '', value: '', selectedIndex: 0, dataset: {} }, extra));
  make('settings', { oninput: null, reset() { nodes.activation.selectedIndex = 0; nodes.bias.value = '1'; nodes.weight.value = '-2'; } });
  make('activation');
  make('bias', { value: '1' });
  make('weight', { value: '-2' });
  for (const id of ['biasLabel', 'weightLabel', 'feedback', 'why', 'explain', 'inputPlot', 'hiddenPlot', 'show', 'reset']) make(id);
  // 假 DOM 的 tbody.querySelector 只在当前 innerHTML 真的含有对应 data-point 行时才返回可聚焦的行对象，
  // 这样如果页面在重渲染前查询旧行、或把焦点给错行，测试就会失败。
  make('rows', {
    querySelector(sel) {
      const m = /^tr\[data-point="(\d)"\]$/.exec(sel);
      if (!m) return null;
      if (!nodes.rows.innerHTML.includes(`<tr data-point="${m[1]}"`)) return null;
      return { dataset: { point: m[1] }, focus() { focusLog.push(m[1]); } };
    }
  });
  make('point', { value: '3' });
  const guessButtons = [{ dataset: { guess: '0' }, onclick: null }, { dataset: { guess: '1' }, onclick: null }];
  const document = {
    getElementById: id => nodes[id],
    querySelectorAll: sel => { assert.equal(sel, '[data-guess]'); return guessButtons; }
  };
  const modelSource = fs.readFileSync(path.join(root, 'model.js'), 'utf8');
  vm.runInNewContext(modelSource + '\n' + inline[0][1], { document, Number, console });
  return { nodes, guessButtons, focusLog };
}
test('页面交互：选择四个数据点显示双语讲解，未揭晓不泄露分数，重置恢复', () => {
  const { nodes, guessButtons } = mountPage();
  // 初始未揭晓：表格分数是问号，讲解只给提示，不出现 Score。
  assert.ok(nodes.rows.innerHTML.includes('>?<'));
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
  assert.ok(!nodes.explain.innerHTML.includes('Score'));
  // 猜 0：默认网络对 11 输出 0，反馈正确，讲解列出隐藏单元、分数与德中五步。
  guessButtons[0].onclick();
  assert.ok(nodes.feedback.textContent.includes('猜对了'));
  assert.ok(nodes.feedback.textContent.includes('4 / 4'));
  assert.ok(nodes.explain.innerHTML.includes('数据点 11'));
  assert.ok(nodes.explain.innerHTML.includes('Eingabe') && nodes.explain.innerHTML.includes('输入'));
  assert.ok(nodes.explain.innerHTML.includes('Verstecktes Neuron') && nodes.explain.innerHTML.includes('隐藏单元'));
  assert.ok((nodes.explain.innerHTML.match(/<li>/g) || []).length === 5);
  assert.ok(nodes.explain.innerHTML.includes('Score ='));
  // 切换数据点到 00：保持已揭晓状态，讲解更新为 00 的三个数值。
  nodes.point.value = '0';
  nodes.point.onchange();
  assert.ok(nodes.explain.innerHTML.includes('数据点 00'));
  assert.ok(nodes.explain.innerHTML.includes('h₁ = 0') && nodes.explain.innerHTML.includes('h₂ = 0'));
  // 点击表格行切换到 01。
  nodes.rows.onclick({ target: { closest: sel => sel === 'tr[data-point]' ? { dataset: { point: '1' } } : null } });
  assert.equal(nodes.point.value, '1');
  assert.ok(nodes.explain.innerHTML.includes('数据点 01'));
  // 拖动滑块后重新隐藏，避免旧反馈残留。
  nodes.settings.oninput();
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
  // 切到恒等映射并直接查看：讲解出现恒等映射的德语和中文名称。
  nodes.activation.selectedIndex = 1;
  nodes.show.onclick();
  assert.ok(nodes.explain.innerHTML.includes('Identität') && nodes.explain.innerHTML.includes('恒等映射'));
  // 重置：参数恢复默认、讲解点回到 11、重新隐藏分数。
  nodes.reset.onclick();
  assert.equal(nodes.point.value, '3');
  assert.equal(nodes.activation.selectedIndex, 0);
  assert.equal(nodes.bias.value, '1');
  assert.equal(nodes.weight.value, '-2');
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
});
test('选中行高亮：只有当前讲解数据点带 aria-current，切换、重算与重置同步', () => {
  const { nodes } = mountPage();
  const currentRows = () => [...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]);
  const ariaCount = () => (nodes.rows.innerHTML.match(/aria-current="true"/g) || []).length;
  // 初始选中 11（下标 3）：仅该行带标记，其余行没有。
  assert.deepEqual(currentRows(), ['3']);
  assert.equal(ariaCount(), 1);
  // 切换下拉到 00：标记移到下标 0，且始终只有一个。
  nodes.point.value = '0';
  nodes.point.onchange();
  assert.deepEqual(currentRows(), ['0']);
  assert.equal(ariaCount(), 1);
  // 点击表格行切到 10（下标 2）：标记同步，讲解对象一致。
  nodes.rows.onclick({ target: { closest: sel => sel === 'tr[data-point]' ? { dataset: { point: '2' } } : null } });
  assert.equal(nodes.point.value, '2');
  assert.deepEqual(currentRows(), ['2']);
  assert.equal(ariaCount(), 1);
  // 揭晓后再拖动滑块重算表格，选中行标记仍保留且不重复。
  nodes.show.onclick();
  nodes.weight.value = '-1.5';
  nodes.settings.oninput();
  assert.deepEqual(currentRows(), ['2']);
  assert.equal(ariaCount(), 1);
  // 重置：选中数据点回到 11，标记只落在下标 3。
  nodes.reset.onclick();
  assert.equal(nodes.point.value, '3');
  assert.deepEqual(currentRows(), ['3']);
  assert.equal(ariaCount(), 1);
});
test('键盘可达性：表格行可聚焦，Enter/Space 切换讲解点，其他按键不响应', () => {
  const { nodes } = mountPage();
  // 四个数据点行都带 tabindex="0"，可以进入 Tab 顺序。
  assert.equal((nodes.rows.innerHTML.match(/<tr data-point="\d" tabindex="0"/g) || []).length, 4);
  const keyEvent = (key, point) => {
    let prevented = false;
    const target = { closest: sel => sel === 'tr[data-point]' ? { dataset: { point } } : null };
    nodes.rows.onkeydown({ key, target, preventDefault() { prevented = true; } });
    return prevented;
  };
  // 先揭晓，确认键盘切换同样保持讲解内容并更新选中行。
  nodes.show.onclick();
  // Enter 选中 00：阻止默认行为，讲解与高亮同步。
  assert.equal(keyEvent('Enter', '0'), true);
  assert.equal(nodes.point.value, '0');
  assert.ok(nodes.explain.innerHTML.includes('数据点 00'));
  assert.deepEqual([...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]), ['0']);
  // Space 选中 10：阻止页面滚动，讲解与高亮同步。
  assert.equal(keyEvent(' ', '2'), true);
  assert.equal(nodes.point.value, '2');
  assert.ok(nodes.explain.innerHTML.includes('数据点 10'));
  assert.deepEqual([...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]), ['2']);
  // 其他按键（如 Tab、a）不触发切换，也不调用 preventDefault。
  assert.equal(keyEvent('Tab', '1'), false);
  assert.equal(nodes.point.value, '2');
  assert.equal(keyEvent('a', '1'), false);
  assert.equal(nodes.point.value, '2');
  // 点击空白处（无 tr）不报错、不改变选择。
  let prevented = false;
  nodes.rows.onkeydown({ key: 'Enter', target: { closest: () => null }, preventDefault() { prevented = true; } });
  assert.equal(prevented, false);
  assert.equal(nodes.point.value, '2');
  // 鼠标点击行为保持不变。
  nodes.rows.onclick({ target: { closest: sel => sel === 'tr[data-point]' ? { dataset: { point: '3' } } : null } });
  assert.equal(nodes.point.value, '3');
  assert.ok(nodes.explain.innerHTML.includes('数据点 11'));
});
test('键盘切换后焦点恢复到新渲染的选中行，鼠标与下拉切换不强制聚焦', () => {
  const { nodes, focusLog } = mountPage();
  // 先揭晓答案，这样键盘切换后不仅焦点恢复，讲解内容也保持已揭晓状态。
  nodes.show.onclick();
  const key = (key, point) => {
    let prevented = false;
    nodes.rows.onkeydown({ key, target: { closest: sel => sel === 'tr[data-point]' ? { dataset: { point } } : null }, preventDefault() { prevented = true; } });
    return prevented;
  };
  // 未揭晓时按 Enter 选中 00：重写 tbody 后焦点必须落到新的 00 行，而不是丢失在页面上。
  for (const keyName of ['Enter', ' ', 'Spacebar']) {
    const points = ['0', '1', '2'];
    const point = points[focusLog.length];
    assert.equal(key(keyName, point), true);
    assert.equal(nodes.point.value, point);
    assert.equal(focusLog[focusLog.length - 1], point, `${keyName} 后焦点应回到 ${point} 行`);
  }
  // 重渲染后新行的 aria-current 与获得焦点的行一致，讲解面板同步。
  const currentRows = [...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]);
  assert.deepEqual(currentRows, ['2']);
  assert.ok(nodes.explain.innerHTML.includes('数据点 10'));
  assert.equal(nodes.rows.innerHTML.includes('<tr data-point="2" tabindex="0" aria-current="true">'), true);
  // 非切换按键不渲染、不移动焦点。
  const before = focusLog.length;
  assert.equal(key('Tab', '1'), false);
  assert.equal(focusLog.length, before);
  // 鼠标点击切换行和下拉选择不主动调用 focus()，避免抢走用户当前焦点。
  nodes.rows.onclick({ target: { closest: sel => sel === 'tr[data-point]' ? { dataset: { point: '3' } } : null } });
  assert.equal(nodes.point.value, '3');
  nodes.point.value = '1';
  nodes.point.onchange();
  assert.equal(nodes.point.value, '1');
  assert.equal(focusLog.length, before);
});
test('讲解标题显示当前激活函数 f、偏移 b 与权重 w，并随滑块和切换数据点同步', () => {
  const { nodes, guessButtons } = mountPage();
  const header = () => nodes.explain.innerHTML.split('</strong>')[0];
  // 未揭晓时只有提示，不显示参数标题。
  assert.ok(!header().includes('f = '));
  // 揭晓默认参数：f = ReLU、b = 1、w = -2。
  guessButtons[0].onclick();
  assert.ok(header().includes('数据点 11'));
  assert.ok(header().includes('f = ReLU'), `默认标题应显示 f = ReLU：${header()}`);
  assert.ok(header().includes('b = 1'));
  assert.ok(header().includes('w = -2'));
  // 拖动滑块后重新揭晓：标题参数同步更新为新值，不残留旧值。
  nodes.bias.value = '0.75';
  nodes.weight.value = '-1.5';
  nodes.settings.oninput();
  assert.ok(!header().includes('f = '), '重算后未揭晓不应保留参数标题');
  nodes.show.onclick();
  assert.ok(header().includes('b = 0.75'), `b 应更新为 0.75：${header()}`);
  assert.ok(header().includes('w = -1.5'), `w 应更新为 -1.5：${header()}`);
  assert.ok(!header().includes('b = 1　') && !header().includes('w = -2'), `不应残留旧参数：${header()}`);
  assert.ok(header().includes('f = ReLU'));
  // 切换激活函数：标题中的 f 改为恒等映射，其余参数继续跟随滑块。
  nodes.activation.selectedIndex = 1;
  nodes.bias.value = '2';
  nodes.weight.value = '1';
  nodes.settings.oninput();
  nodes.show.onclick();
  assert.ok(header().includes('f = 恒等映射'), `恒等映射标题应显示 f = 恒等映射：${header()}`);
  assert.ok(!header().includes('f = ReLU'));
  assert.ok(header().includes('b = 2') && header().includes('w = 1'));
  // 切换数据点后标题保留当前参数并更新数据点与隐藏单元。
  nodes.point.value = '1';
  nodes.point.onchange();
  assert.ok(header().includes('数据点 01'));
  assert.ok(header().includes('f = 恒等映射') && header().includes('b = 2') && header().includes('w = 1'));
  // 恒等映射、b=2、输入 01：h₁ = f(1) = 1，h₂ = f(1 − 2) = −1。
  assert.ok(header().includes('h₁ = 1') && header().includes('h₂ = -1'), `隐藏单元应随数据点更新：${header()}`);
});
test('表格六个列标题都带 scope="col"，行列结构与交互保持不变', () => {
  const root = path.resolve(__dirname, '..', 'Visualizations', 'xor-lab');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  // 提取 thead 的六个表头，逐个断言显式声明为列标题，供屏幕阅读器关联列与数据单元格。
  const headers = [...html.matchAll(/<th([^>]*)>([^<]*)<\/th>/g)].map(m => ({ attrs: m[1], text: m[2] }));
  assert.equal(headers.length, 6, '表格应有 6 个表头');
  assert.deepEqual(headers.map(h => h.text), ['输入', 'h₁', 'h₂', '分数', '预测', '目标']);
  for (const h of headers) {
    assert.match(h.attrs, /\bscope="col"/, `表头“${h.text}”缺少 scope="col"`);
  }
  // 表头改动不影响行渲染、初始选中与未揭晓状态。
  const { nodes } = mountPage();
  assert.equal((nodes.rows.innerHTML.match(/<tr data-point="\d" tabindex="0"/g) || []).length, 4);
  assert.deepEqual([...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]), ['3']);
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
});
test('讲解标题的隐藏单元与分数使用和步骤相同的格式化结果，不出现原始浮点尾数', () => {
  const { nodes } = mountPage();
  const header = () => nodes.explain.innerHTML.split('</strong>')[0];
  // 恒等映射、b=0.3、w=-2、输入 01：h₁=1，h₂=0.7，原始分数为 1 + (-2) × 0.7 = -0.3999999999999999。
  nodes.activation.selectedIndex = 1;
  nodes.bias.value = '0.3';
  nodes.weight.value = '-2';
  nodes.settings.oninput();
  nodes.point.value = '1';
  nodes.point.onchange();
  nodes.show.onclick();
  const rawScore = rows(false, 0.3, -2)[1].score;
  assert.notEqual(String(rawScore), '-0.4');
  assert.ok(header().includes('h₁ = 1'), `标题应显示格式化后的 h₁：${header()}`);
  assert.ok(header().includes('h₂ = 0.7'), `标题应显示格式化后的 h₂：${header()}`);
  assert.ok(header().includes('分数 = -0.4'), `标题分数应格式化为 -0.4：${header()}`);
  assert.ok(!header().includes(String(rawScore)), `标题不应出现原始浮点尾数：${header()}`);
  // 标题里的分数文本必须与步骤 4（分数）和步骤 5（阈值）完全一致。
  const headerScore = /分数 = ([^<]+)/.exec(header())[1];
  assert.equal(headerScore, '-0.4');
  const stepScore = /Score = [^<]*? = (-?[0-9.]+)\./.exec(nodes.explain.innerHTML)[1];
  const thresholdScore = /Schwelle: ([^ ]+) </.exec(nodes.explain.innerHTML)[1];
  assert.equal(stepScore, headerScore);
  assert.equal(thresholdScore, headerScore);
  // 网格参数下的现有显示不变：默认 ReLU、b=1、w=-2、输入 11 标题显示 h₁=2、h₂=1、分数=0。
  const grid = mountPage();
  const gridHeader = () => grid.nodes.explain.innerHTML.split('</strong>')[0];
  grid.guessButtons[0].onclick();
  assert.ok(gridHeader().includes('h₁ = 2'), `网格参数标题应显示 h₁ = 2：${gridHeader()}`);
  assert.ok(gridHeader().includes('h₂ = 1'), `网格参数标题应显示 h₂ = 1：${gridHeader()}`);
  assert.ok(gridHeader().includes('分数 = 0'), `网格参数标题应显示分数 = 0：${gridHeader()}`);
});
test('讲解点选择器附近有可见键盘操作提示，表格四行仍可聚焦', () => {
  const root = path.resolve(__dirname, '..', 'Visualizations', 'xor-lab');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  // 提示放在讲解点下拉与讲解面板之间，键盘用户选完数据点就能看到表格行的操作方法。
  const selectPos = html.indexOf('<select id="point"');
  const hintPos = html.indexOf('<p id="keyboardHint"');
  const explainPos = html.indexOf('<div id="explain"');
  assert.ok(selectPos > 0 && hintPos > selectPos && explainPos > hintPos, '键盘提示应位于讲解点选择器与讲解面板之间');
  const hintTag = /<p id="keyboardHint"[^>]*>([\s\S]*?)<\/p>/.exec(html);
  assert.ok(hintTag, '缺少 id="keyboardHint" 的提示段落');
  // 提示需明确写出 Tab、Enter 与空格，且没有被 hidden 属性或内联样式隐藏。
  assert.doesNotMatch(hintTag[0].split('>')[0], /hidden|display\s*:\s*none|visibility\s*:\s*hidden/i, '键盘提示不能对用户隐藏');
  assert.match(hintTag[1], /Tab/, '提示应说明用 Tab 聚焦表格行');
  assert.match(hintTag[1], /Enter/, '提示应说明按 Enter 切换');
  assert.match(hintTag[1], /空格/, '提示应说明按空格切换');
  // 新增提示不影响渲染结果：四行仍带 tabindex="0"，初始选中 11 且保持未揭晓。
  const { nodes } = mountPage();
  assert.equal((nodes.rows.innerHTML.match(/<tr data-point="\d" tabindex="0"/g) || []).length, 4);
  assert.deepEqual([...nodes.rows.innerHTML.matchAll(/<tr data-point="(\d)"[^>]*aria-current="true">/g)].map(m => m[1]), ['3']);
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
});
test('表格带可访问名称说明用途，表头与可聚焦行保持不变', () => {
  const root = path.resolve(__dirname, '..', 'Visualizations', 'xor-lab');
  const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
  // <caption> 是表格的可访问名称来源；视觉隐藏样式确保它只给屏幕阅读器读，不改变页面布局。
  const caption = /<table[^>]*>\s*<caption([^>]*)>([\s\S]*?)<\/caption>/.exec(html);
  assert.ok(caption, '表格缺少 <caption> 可访问名称');
  assert.match(caption[1], /\bclass="sr-only"/, 'caption 应使用视觉隐藏样式以免影响布局');
  assert.match(caption[2], /输入/, '名称应说明表格列出输入');
  assert.match(caption[2], /分数/, '名称应说明表格列出分数');
  assert.match(caption[2], /预测/, '名称应说明表格列出预测');
  assert.match(html, /\.sr-only\{[^}]*clip:/, '缺少视觉隐藏 .sr-only 样式');
  // 表头仍为 6 个且带 scope="col"。
  const headers = [...html.matchAll(/<th([^>]*)>([^<]*)<\/th>/g)];
  assert.equal(headers.length, 6);
  for (const h of headers) assert.match(h[1], /\bscope="col"/);
  // caption 改动不影响四行 tabindex="0" 与初始未揭晓状态。
  const { nodes } = mountPage();
  assert.equal((nodes.rows.innerHTML.match(/<tr data-point="\d" tabindex="0"/g) || []).length, 4);
  assert.ok(nodes.explain.innerHTML.includes('先猜一猜'));
});
