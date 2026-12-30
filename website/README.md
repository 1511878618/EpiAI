# EpiAI 教程网站

[网站首页](https://1511878618.github.io/EpiAI/) · [在线教程](https://1511878618.github.io/EpiAI/learn.html) · [科研绘图](https://1511878618.github.io/EpiAI/gallery.html) · [示例报告](https://1511878618.github.io/EpiAI/report.html)

## 更新内容

网站与下载包共用仓库内的 `tutorial/course/`。修改教程时请保存执行过的 Notebook，核对单元输出中没有私有数据或本地路径。构建时从这 28 课及课程 README 生成在线和离线阅读版，无需安装 EpiAI 或重新训练。图册与报告使用已经核对的 HTML 快照。更新这两项时请一并替换 `EpiAI-科研绘图图册.html` 和 `examples/practice_report.html`。

`course-files.txt` 是完整包的文件清单。增删文件或更换 wheel 时，同步更新清单和课程的依赖、版本说明。不要把运行后生成的模型和临时输出提交到仓库。课程目录里的样例和预先计算的输出用于教学，软件许可证不代表其他数据的授权条款。

向 `main` 推送课程目录、网站源码或发布工作流的改动后，GitHub Actions 自动检查并部署网站。构建失败时不会替换上次成功的页面。可以在 [发布记录](https://github.com/1511878618/EpiAI/actions/workflows/tutorial-pages.yml) 核对状态。[version.json](https://1511878618.github.io/EpiAI/version.json) 和首页底部显示最近一次成功发布所用的提交。单独改动软件包源码不会更换教程依赖。

## 发布后核对

在 [GitHub Actions](https://github.com/1511878618/EpiAI/actions) 中打开对应提交。`CI` 检查全仓库的 Ruff 规则、源码和测试的 Black 格式、教程构建及三个 Python 版本的单元测试。运行摘要展示每个版本的行覆盖率，Artifacts 区域保留报告 14 天。只有仓库配置了 `CODECOV_TOKEN`，CI 才会将报告同步到 Codecov。`EpiAI tutorial site` 负责构建和发布网站。

发布后核对首页底部的提交号，并用 `downloads/SHA256SUMS.txt` 校验下载包。若仅修改了教程文字，仍需确认单课下载和离线版显示的是同一份内容。

## 本地预览

在仓库根目录使用 Python 3.12。输出路径须尚未创建，再次构建时可换一个目录名。

```bash
python -m pip install -r website/requirements.txt
python -B website/build.py build/preview/EpiAI
python -m http.server 8000 --bind 127.0.0.1 --directory build/preview
```

打开 http://127.0.0.1:8000/EpiAI/ 。检查页面跳转、图册、报告和下载。`downloads/SHA256SUMS.txt` 记录每个下载文件的 SHA-256 值。
