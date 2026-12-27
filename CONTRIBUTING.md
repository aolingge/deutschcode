# 参与改进

感谢帮忙修正课程、讲义、实验副本或工具脚本。这个仓库首先是一套本地学习材料，改动请小而有重点，并附上最小可复现的验证。

## 提 PR 前

- 先说明要解决的问题：哪一课、哪个脚本或哪份文档让学习者卡住，或哪里与事实不符。
- 运行最相关的检查，并在 PR 里写明命令和结果：
  - `python tools/check_repo.py`：Python 语法、JSON/Notebook 结构和 README 相对链接；
  - `python tools/test_course.py`：课程 Notebook 结构、课程间链接和 59 份实验副本（需要 `pip install nbformat==5.10.4`）；
  - 改动学习代码时按 `tools/COMMENT_GUIDE.md` 补中文注释，并运行 `python tools/check_comments.py --strict`（需要本地 `.venv`）。
- 不要改动已有课程代码的可执行逻辑、输出和用户作答区；需要尝试新代码时请放到 `Experiments/` 的新副本或单独说明。
- 不要提交 `.venv/`、`01-AI-For-Beginners/`、个人进度 `Progress/学习进度.md`、运行日志或 `build/` 产物。

## 安全与隐私

不要在 issue、PR、提交或截图中放入真实令牌、Cookie、私有路径、个人学习记录或带令牌的 Jupyter 链接。示例统一使用占位符，例如 `EXAMPLE_TOKEN`。

## 许可

提交贡献即表示同意按本仓库的 MIT License 发布原创部分；来自微软 AI for Beginners 的衍生材料继续遵循其 MIT License，详见 `THIRD-PARTY-NOTICES.md`。
