# TRIO_QUEUE

Scope: `Visualizations/xor-lab/`, `tools/test_xor_lab.cjs`, `TRIO_QUEUE.md`.

## READY
- [ ] R5 ReLU 截断说明：当 s < 0 或 s − b < 0 时，讲解只显示 f(负数) = 0，可补充“负数被截成 0”的一句德语/中文说明。
  - Acceptance: b > 0 且输入 00 时，h₂ 步骤注明截断；不改变任何数值结果。
- [ ] R7 参数汇总：讲解标题可同时显示当前 f、b、w，便于对照滑块与公式。
  - Acceptance: 切换激活函数或滑块后，标题中的参数值同步更新。
- [ ] R9 键盘切换后的焦点保持：`render()` 重写 `tbody.innerHTML` 会销毁当前获得焦点的行，键盘用户按 Enter/Space 后焦点丢失到页面上。
  - Acceptance: 键盘触发切换后，新渲染的对应 `tr[data-point]` 恢复焦点；假 DOM 测试用可追踪的 `focus()` 断言选中行获得焦点，鼠标与下拉切换不强制抢焦点。

## DONE
- [x] R1 逐步讲解（德语/中文）：`explainRow` 为 00/01/10/11 返回 5 步德语+中文文本，列出 s、h₁、h₂、分数与阈值判断。
  - 验证：`node --test tools/test_xor_lab.cjs` 通过（7/7）。
- [x] R2 选择数据点交互：页面新增数据点选择器与讲解面板，未揭晓只显示提示、揭晓后按德语/中文逐条展示；点击表格行可切换；滑块重算后重新隐藏；原有猜 0/1、直接查看、重置保持不变。
  - 验证：假 DOM 回归测试执行真实内联脚本，覆盖选择、猜测、查看、滑块、重置；内联脚本语法检查通过。
- [x] R3 阈值边界回归：全网格扫描两种激活函数，所有 score===0.5 的点均输出 1；ReLU 与恒等映射各有 0.5 边界点及下方一个 0.25 步长的非边界点断言；另覆盖四输入默认输出表。
  - 验证：`node --test tools/test_xor_lab.cjs` 通过（7/7）。
- [x] R4 选中行高亮：表格选中行加 `aria-current="true"` 并配背景色/左侧色条；下拉切换、点击行、滑块重算、重置均只标记当前讲解数据点。
  - 验证：新增回归测试“选中行高亮”，断言初始 11、切换 00、点击 10、重算后、重置后均只有一个 `aria-current` 且落在正确行；`node --test tools/test_xor_lab.cjs` 通过（8/8）。
- [x] R6 边界提示：`explainRow` 在分数恰好等于 0.5 时于阈值步骤追加德语/中文边界提示（“genau auf der Schwelle … ≥ 0,5”/“正好等于阈值……仍然预测 1”），低于或高于阈值时不添加，不改变任何数值与交互。
  - 验证：新增回归测试覆盖 ReLU b=1 w=-1.5（11 分数 0.5）、w=-1.75（分数 0.25）、恒等映射 b=0.75 w=-2（01 分数 0.5）及默认非边界点；`node --test tools/test_xor_lab.cjs` 通过（9/9）。
- [x] R8 键盘可达性：表格讲解行增加 `tabindex="0"` 与 `:focus-visible` 样式，`rows` 监听 keydown，Enter/Space 切换选中数据点与讲解面板并阻止页面滚动；其他按键与空白区域不响应，鼠标点击行为不变。
  - 验证：新增回归测试断言四行均带 `tabindex="0"`，Enter 切到 00、Space 切到 10 时 `preventDefault` 被调用且讲解/高亮同步，Tab 与 `a` 不切换，空白处不调用 `preventDefault`，鼠标点击切到 11 仍有效；`node --test tools/test_xor_lab.cjs` 通过（10/10）。

## BLOCKED
- 无
