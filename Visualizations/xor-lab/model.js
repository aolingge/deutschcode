'use strict';
// 四个输入按 00、01、10、11 排列，输出表和两幅图共用这个顺序。
// 每个样本只有两个二进制特征。目标值取决于它们是否不同。
function xorRows(relu = true, offset = 1, weight = -2) {
  // 去掉 ReLU 后，隐藏单元的负值也能通过；这时网络只能做仿射变换。
  const activate = x => relu ? Math.max(0, x) : x;
  return [[0,0],[0,1],[1,0],[1,1]].map(([x,y]) => {
    // 求和把 01 和 10 合到同一点。它们目标相同，因此仍有可能分对。
    const s = x + y;
    const h1 = activate(s);
    // offset 决定第二个单元从何处开始增长；默认只对 11 产生贡献。
    const h2 = activate(s - offset);
    // 第二项抵消第一项在右侧的上升。score 是分数，可能超出 [0,1]。
    const score = h1 + weight * h2;
    return {x,y,h1,h2,score,output:Number(score >= 0.5),target:Number(x !== y)};
  });
}
// 把浮点数修整为最多四位小数，避免 0.30000000000000004 这类二进制误差出现在讲解里。
// 只影响显示文本，不参与任何分数或预测计算。
function formatNumber(value) {
  return String(Number(value.toFixed(4)));
}
// 为“一个已选中的数据点”生成德语、中文对照的逐步讲解。
// row 必须是 xorRows 返回的对象之一，携带 x、y、h1、h2、score、output、target。
// relu、offset、weight 与生成 row 时使用的参数一致，仅用于在文本里复现公式。
// 返回 { hidden: { h1, h2 }, score, output, target, correct, steps }，
// 其中每个 step 同时含 de（德语，先显示）和 zh（中文翻译），方便页面逐行渲染和测试核对。
function explainRow(row, relu = true, offset = 1, weight = -2) {
  // 激活函数名称要在两种语言里分别写出，不能把德语词直接混进中文句子。
  const activation = relu ? { de: 'ReLU', zh: 'ReLU' } : { de: 'Identität', zh: '恒等映射' };
  // 三个关键标量先格式化成文本，保证步骤和汇总里的数字一致。
  const s = formatNumber(row.x + row.y);
  const h1 = formatNumber(row.h1);
  const h2 = formatNumber(row.h2);
  const shifted = formatNumber(row.x + row.y - offset);
  const score = formatNumber(row.score);
  const offsetText = formatNumber(offset);
  const weightText = formatNumber(weight);
  // 阈值固定为 0.5，且判定条件是“大于等于”，等于 0.5 时也预测 1。
  const reached = row.score >= 0.5;
  // 恰好落在阈值上时，在最后一步追加一句双语边界提示，避免误以为要严格大于 0.5。
  const atThreshold = row.score === 0.5;
  const correct = row.output === row.target;
  const steps = [
    {
      de: `Eingabe (x₁, x₂) = (${row.x}, ${row.y}): s = x₁ + x₂ = ${row.x} + ${row.y} = ${s}.`,
      zh: `输入 (x₁, x₂) = (${row.x}, ${row.y})：s = x₁ + x₂ = ${row.x} + ${row.y} = ${s}。`
    },
    {
      de: `Verstecktes Neuron h₁ = f(s) = f(${s}) = ${h1} mit f = ${activation.de}.`,
      zh: `隐藏单元 h₁ = f(s) = f(${s}) = ${h1}，其中 f 为${activation.zh}。`
    },
    {
      de: `Verstecktes Neuron h₂ = f(s − b) = f(${s} − ${offsetText}) = f(${shifted}) = ${h2}.`,
      zh: `隐藏单元 h₂ = f(s − b) = f(${s} − ${offsetText}) = f(${shifted}) = ${h2}。`
    },
    {
      de: `Score = h₁ + w × h₂ = ${h1} + (${weightText}) × ${h2} = ${score}.`,
      zh: `分数 = h₁ + w × h₂ = ${h1} + (${weightText}) × ${h2} = ${score}。`
    },
    {
      de: `Schwelle: ${score} ${reached ? '≥' : '<'} 0,5 → Vorhersage ${row.output}; Ziel ${row.target} → ${correct ? 'richtig' : 'falsch'}.` + (atThreshold ? ' Der Score liegt genau auf der Schwelle; die Regel „≥ 0,5“ sagt weiterhin 1 voraus.' : ''),
      zh: `阈值：${score} ${reached ? '≥' : '<'} 0.5 → 预测 ${row.output}；目标 ${row.target} → ${correct ? '正确' : '错误'}。` + (atThreshold ? '分数正好等于阈值；按“≥ 0.5”的规则仍然预测 1。' : '')
    }
  ];
  return {
    hidden: { h1: row.h1, h2: row.h2 },
    score: row.score,
    output: row.output,
    target: row.target,
    correct,
    steps
  };
}
// 同一份计算逻辑也可在 Node 测试中调用，避免测试另写一份近似实现。
// 讲解函数作为属性挂载，保持原来 module.exports 直接是 xorRows 的接口不变。
if (typeof module !== 'undefined') {
  module.exports = xorRows;
  module.exports.explainRow = explainRow;
}
