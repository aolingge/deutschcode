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
// 同一份计算逻辑也可在 Node 测试中调用，避免测试另写一份近似实现。
if (typeof module !== 'undefined') module.exports = xorRows;
