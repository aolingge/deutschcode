# TRIO_QUEUE

Scope: `Visualizations/xor-lab/`, `tools/test_xor_lab.cjs`, `TRIO_QUEUE.md`.

## READY
- [ ] R11 回归覆盖补充：“猜错”路径与“直接查看后切换数据点”尚无测试。
  - Acceptance: 新增测试断言点击猜 1（默认 11 输出 0）时反馈含“再看一下 11 的分数”、不含“猜对了”，并保留“模型分对 4 / 4 个输入”；点击“直接查看”后切换数据点到 00/01，讲解保持已揭晓且不出现猜测判定文案。
- [ ] R14 未揭晓状态下切换数据点不泄露分数：现有测试只覆盖揭晓后切换，缺少未揭晓时用下拉、表格点击、键盘 Enter/Space 在四个数据点间切换的回归。
  - Acceptance: 新增测试在未揭晓（以及滑块重算重新隐藏后）分别用下拉、点击行、Enter、Space 切换四个数据点，断言表格分数/预测列始终为 `?`、讲解面板保持“先猜一猜”提示且不含 `Score` 或 `分数 =`，选中行 `aria-current` 仍正确同步。
- [ ] R17 表格行与键盘提示语义关联：可聚焦的 `<tr data-point>` 没有 `aria-describedby="keyboardHint"`，屏幕阅读器用户 Tab 到某行时听不到 Enter/空格可切换讲解点的说明。
  - Acceptance: 在 `render()` 渲染每行时添加 `aria-describedby="keyboardHint"`，且 `#keyboardHint` 仍存在；新增测试断言四行都带该属性、提示元素存在且 Enter/Space 切换与 `aria-current` 同步行为不变。
- [ ] R18 滑块数值输出关联：`<output id="biasLabel">` 与 `<output id="weightLabel">` 没有 `for="bias"` / `for="weight"`，辅助技术不一定能把显示的数值识别为对应滑块的输出。
  - Acceptance: 两个 `<output>` 分别添加 `for` 指向对应滑块 id，保持现有标签包裹结构；新增测试断言 `for` 属性正确、滑块输入后 `biasLabel`/`weightLabel` 文本仍随当前值更新且布局与交互不变。

## DONE
- [x] R16 表格可访问名称：`index.html` 的 `<table>` 新增 `<caption class="sr-only">四个输入及其隐藏单元、分数、预测与目标对照表</caption>`，并添加 `.sr-only` 视觉隐藏样式，屏幕阅读器可获知表格用途且不影响现有布局与交互。
  - 验证：新增回归测试断言 `<caption>` 存在且带 `sr-only` 类、名称含“输入”“分数”“预测”、`.sr-only` 样式含 `clip`；同时断言 6 个表头仍带 `scope="col"`、四行仍带 `tabindex="0"`、初始保持未揭晓；`node --test tools/test_xor_lab.cjs` 通过（18/18）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R12 键盘操作提示：`index.html` 在讲解点选择器与 `#explain` 之间新增可见提示段落 `#keyboardHint`（说明用 Tab 聚焦表格行、按 Enter 或空格切换讲解点），仅增加 `.hint` 颜色字号样式，现有交互与布局不变。
  - 验证：新增回归测试断言提示位于 `<select id="point">` 与 `#explain` 之间、未被 hidden/内联样式隐藏且含 `Tab`、`Enter`、`空格`，并断言四行仍带 `tabindex="0"`、初始选中 11、讲解保持未揭晓；`node --test tools/test_xor_lab.cjs` 通过（17/17）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R15 表格表头语义：`index.html` 表头 6 个 `<th>` 均加上 `scope="col"`，屏幕阅读器可把列标题与数据单元格关联。
  - 验证：新增回归测试提取表头逐个断言 6 个标题文字顺序与 `scope="col"` 属性存在，并断言四行仍带 `tabindex="0"`、初始选中行仍为 11、讲解保持未揭晓提示；`node --test tools/test_xor_lab.cjs` 通过（16/16）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R13 讲解标题数值格式统一：`index.html` 的讲解标题改用 `formatNumber(info.hidden.h1)`、`formatNumber(info.hidden.h2)`、`formatScore(info.score)`，与步骤 2–5 的格式化结果一致；非网格参数下不再出现 `-0.3999999999999999` 之类的原始浮点尾数。
  - 验证：新增回归测试在恒等映射 b=0.3、w=-2、输入 01 下断言标题为 `h₁ = 1`、`h₂ = 0.7`、`分数 = -0.4`，标题分数文本与步骤 4/5 相同且不含原始值，并断言默认网格参数 ReLU b=1 w=-2 输入 11 仍显示 `h₁ = 2`、`h₂ = 1`、`分数 = 0`；`node --test tools/test_xor_lab.cjs` 通过（15/15）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R7 参数汇总：`index.html` 讲解标题在数据点之后显示当前 `f = ReLU/恒等映射`、`b = formatNumber(b)`、`w = formatNumber(w)`；未揭晓时不显示该标题；滑块变化先隐藏，重新揭晓后按当前参数渲染；切换数据点保留当前参数并更新数据点与隐藏单元值。
  - 验证：新增回归测试覆盖默认揭晓 `f = ReLU、b = 1、w = -2`、滑块改为 b=0.75/w=-1.5 后重算隐藏并重新揭晓不残留旧值、切换恒等映射及 b=2/w=1、切换数据点到 01 后标题同步 `h₁ = 1、h₂ = -1`；`node --test tools/test_xor_lab.cjs` 通过（14/14）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R5 ReLU 截断说明：`explainRow` 在 ReLU 且 `s < 0`（h₁ 步骤）或 `s − b < 0`（h₂ 步骤）时，在对应步骤追加德语/中文“负值被截成 0”说明；非负输入与恒等映射不追加，所有数值、步骤数量和交互不变。
  - 验证：新增回归测试覆盖默认 b=1 输入 00（`f(-1) = 0` 含德中截断提示、hidden/score/output 不变）、b=0.25 输入 00（`f(-0.25) = 0`）、b=0 输入 00 与输入 01 不提示、恒等映射 `f(-1) = -1` 不误提示，以及合成负和行验证 h₁/h₂ 两步提示；`node --test tools/test_xor_lab.cjs` 通过（13/13）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R10 讲解分数显示与阈值判断一致：`explainRow` 改用 `formatScore`；默认仍按四位小数显示，只有显示值的 `≥ 0.5` 判断与原始 `score` 不一致时逐位增加小数位数（最多 15 位，仍不一致则输出原始数值文本），分数步骤与阈值步骤共用同一文本。网格内参数文本与所有数值结果不变。
  - 验证：新增回归测试覆盖 ReLU b=1 w=-1.50001（原始 0.49999、四位小数显示 0.5）断言步骤 4/5 分数文本相同且写作 `< 0.5`、不出现“0.5 < 0.5”、不误加边界提示；另覆盖恒等映射 b=0.75 w=-2±1e-5 的文本与符号一致及默认网格文本 `0.5 ≥ 0,5`；`node --test tools/test_xor_lab.cjs` 通过（12/12）。（`.venv` 不存在，未运行 `tools/check_comments.py --strict`。）
- [x] R9 键盘切换后的焦点保持：`rows` 的 keydown 处理器在 `render()` 重写 `tbody.innerHTML` 后，用 `rows.querySelector('tr[data-point="…"]')` 找到新行并调用 `focus()`；仅键盘路径恢复焦点，鼠标点击与下拉切换不抢焦点。
  - 验证：假 DOM 增加可追踪的 `focusLog` 与检查 `innerHTML` 的 `querySelector`；新增测试覆盖 Enter、空格、Spacebar 三种键、非切换按键不移动焦点、鼠标与下拉不调用 `focus()`、重渲染后 `aria-current` 与讲解同步；`node --test tools/test_xor_lab.cjs` 通过（11/11）。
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
