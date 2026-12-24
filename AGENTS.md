# 深度学习工作区
用户说“继续学习深度学习”时先读 Progress/学习进度.md 和对应练习，按真实作答续学。默认一次讲完整课，按 Course/ 对应本地讲义顺序穿插数学、直观示例和可运行代码，课末集中练习。用户指定分步或只看某节时跟随本轮要求。新增课程也采用这个格式，源文件放 tools/lessons/，保留作答，使用独立内核验证新增示例。区分环境验证、提示后完成与独立掌握。课后追加证据与下次起点。
用 .venv/Scripts/python.exe 运行。01-AI-For-Beginners 是上游原版，实验修改另存 Experiments，保留数据相对路径。练习答案由用户填写。

所有面向用户的学习代码——Course/ 讲义、START、Teaching、Exercises、Visualizations、Experiments 副本与其 Python 辅助模块/测试——必须带详细中文注释，解释目的、原理、数据形状/变化、参数与易错点，不能只逐行翻译。只增加或修改注释和空行，不改可执行代码、字符串/docstring、输出、元数据或用户作答；上游原版保持只读。新增课程或改动学习代码后先按 tools/COMMENT_GUIDE.md 写注释，再运行 `.venv/Scripts/python.exe -X utf8 tools/check_comments.py --strict`（或 --paths 指定范围）；不通过不交付。日常教学仍按真实作答诊断，助手运行通过不计入用户掌握。
