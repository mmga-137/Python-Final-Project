# Python 期末项目 · NumPy OpenCLIP 图文检索

用 NumPy 实现课程提供的微调 ViT-B/32 的前向计算。文本可以搜索图片，图片也可以搜索对应的新闻标题和说明。项目补齐了课程的 9 道练习、45 处代码空缺，沿用原始 BPE、图像预处理和教师测试入口。

## 运行

在项目根目录使用 Python 3.13 执行以下命令。`openclip.npz` 来自课程附件，下载源码后需将它放到 `clip.py` 同级。本地项目目录已经包含该文件。

```powershell
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "a red sports car at an auto show"
python test.py --interactive
```

交互模式中可以输入文本或粘贴本地图片路径，也可以用 `text:` 和 `image:` 指定输入。输入 `q` 退出。如果需要把 Top-1 图像、说明和 JSON 写到文件，使用 `--output results/query`。

## Lens 图文搜索

Windows 上双击项目目录的 `启动网页.cmd`，或运行 `python workbench.py --open`。模型加载完成后会自动打开默认浏览器。首次启动时请保留服务窗口，重复打开会复用已运行的 Lens 服务。这个地址只在启动服务的电脑上可用。

也可以运行 `python workbench.py`，终端显示地址后打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。网页服务使用 Python 标准库，模型依赖沿用 `requirements.txt`。

### 500 张演示图库

本机已生成 `lens_gallery/`，启动时直接加载 500 对图文的特征，演示时可离线使用。图 1–10 沿用课程样例，新增的 490 张来自课程根目录 `data.csv`。图库包含 120 张汽车图，还有宠物、甜点、海边、网球等主题。选图窗口的分类用于浏览，模型按相似度对完整候选集排序。图库按课堂演示需要选取，不能用来估计模型在完整数据集上的准确率。

换电脑演示时，复制完整项目目录，包含 `openclip.npz` 和 `lens_gallery/`。这两项和课程根目录的 `data.csv` 均未纳入 Git。仅有源码和权重时，网页默认加载 10 对样例。要重建扩展图库，将课程的 20,000 行 `data.csv` 放在 `clip.py` 同级，联网运行 `python tools/build_gallery.py`，完成后重启网页服务。脚本按照 `demo_data/lens500.json` 取图、校验 SHA-256，分批编码并保存索引。更换模型权重或修改编码器后也需要重建。命令行 `python test.py --check` 始终使用原来的 10 对样例。

### 使用方法

- **文本搜图**　首页输入英文描述或点击示例，每页显示 12 张结果。点击结果下方的“图片搜文”可以对同一张图反向检索。
- **图片搜文**　点击“浏览全部 500 张”，可按分类、图片编号或英文关键词选图，再按相似度查看候选新闻标题和图注。两个单向查询都不需要设置权重。
- **综合搜索**　同时选择参考图并填写英文描述时才显示权重滑块。按回车搜索，拖动滑块实时改变排序。点击“恢复均衡”回到各占 50%。移除参考图可以只用文字搜图，清空文字后点击搜索可以只找相似图片。
- **图片收藏**　点击书签收藏或取消收藏。打开右上角的收藏列表可以查看大图和图注，也可以选中一张作为新的参考图继续搜索。
- **搜索历史**　点击记录可恢复查询条件和权重，也支持两个对照页的查询回放。自动加载的示例不会写入历史。相同查询只保留最新权重，最多保留 30 条，支持单条删除和全部清空。收藏和历史通过浏览器 localStorage 保存在本地，同一浏览器配置和站点地址下的多个标签页会同步。换端口或换浏览器会使用不同的记录。

![Lens 文本搜图首页](results/lens-home.png)

点击结果区右上角的视图按钮，在详细信息和紧凑排图之间切换。点开照片后，用键盘左右方向键浏览当前页的其他照片，按 Esc 返回。综合搜索的权重变化会带动图片移到新的名次。若系统开启“减少动态效果”，结果直接切换。

结果依次出现、网格切换和图片放大使用 [Motion](https://github.com/motiondivision/motion)。前端只打包了 `motion/mini` 的 `animate` 和 `motion` 的 `spring`、`stagger`，文件及[开源许可](workbench_ui/vendor/motion.LICENSE.txt)放在 `workbench_ui/vendor/`，演示不需要 Node.js 或外部 CDN。

演示时先搜 `a car`，再依次点击 `a red sports car` 和 `a blue car`，观察颜色和车型的变化。点击蓝色跑车（图 72）下方的“图片搜文”，可以查到介绍这款兰博基尼的新闻。切换到“综合搜索”，默认用图 72 搭配 `a red vintage car`。将图片权重设为 0%、50%、100%，第一名依次为图 25、51、79。选定参考图时会排除该图本身，剩余 499 张候选。

Python 分别计算候选图与描述、参考图的余弦相似度。设图片权重为 w，浏览器按 `(1 - w) × 文字相似度 + w × 图片相似度` 降序排列。拖动时复用这两组分数，无需重新运行编码器。该分数用于排序，不能解读为命中概率。

![综合搜索与收藏](results/workbench-search.png)

可选的浏览器回归检查使用独立的 Playwright 浏览器上下文。开发环境中安装 Playwright 和 Chromium 后，保持网页服务运行，另开终端执行 `python tools/check_search.py`。服务使用其他端口时，两条命令均加上相同的 `--port` 参数。

### “更多”菜单中的图文检索对照功能

- **文字改写对照** · 输入两条描述，选择 Top‑3、Top‑5 或 Top‑10。页面并排显示图片、图注、余弦分数，并列出全部候选的排名变化、两组结果的重合数和各自的第一、二名分差。
- **图片变化对照** · 从图库选一张图片，比较原图、灰度图和中心裁剪图搜出的文本。中心裁剪约保留长宽各 55% 的区域，再送入课程图像预处理。三种输入共用同一批文本候选，并独立列出原配对文本的分数与名次。

以下对照数据和截图来自原始 10 对样例。把 `a car` 改写为 `a red sports car at an auto show`，第 7 张汽车图两次都排第一，余弦分数从 0.6789 降至 0.6334，第一、二名的分差却从 0.0875 增至 0.1192。Top‑5 只重合 4 张，第二名也换了。在这一组查询中，具体描述改变的是候选的相对区分度，最高分本身反而下降。

用第 7 张图搜文时，配对原文在原图、灰度和中心裁剪下都排第一，分数分别为 0.7899、0.7961 和 0.7770。灰度时第二名换了，说明在这一次实验中，最高名次保持稳定的同时，后续候选仍会受输入变化影响。结论限于这组输入和十条候选。文本编码使用课程的 77 个 token 上限，余弦分数用于排序。

[文字对照截图](results/workbench-text.png) · [图片对照截图](results/workbench-image.png) · [逐项实验结果](results/workbench-examples.json)


## 逐格遮挡实验

在项目根目录执行 `python tools/patch_demo.py`，再打开生成的 `results/patch-demo/patch-demo.html`。按右方向键依次查看灰度图、单格遮挡和全部变更位置，按 R 复位。也可以点击任意一格，查看前两名和分差。网页内嵌预计算结果，复制 HTML 文件即可离线演示。原始分数保存在同目录的 `patch-results.json`。可用 `--output 目录` 改变输出位置。

选用课程第 10 张油画修复照片，因为它在原有十图灰度实验中首两名分差最小。对彩色和灰度版本分别执行课程预处理，在 224 × 224 的输入上按照 ViT-B/32 的图块边界划分 7 × 7 格。每次从未遮挡的输入复制一份，将一格的标准化数值设为零，相当于填入各通道均值。重新编码图片，始终与同一组 10 条英文文本比较。

本机使用 Python 3.13.12、NumPy 2.4.2 和 Pillow 13.0.0。两种版本未遮挡时原文都排第一，领先幅度分别为 0.0962 和 0.0046。逐格独立遮挡后，彩色图有 0 个位置改变第一名，灰度图有 12 个。灰度图遮住第 3 行第 2 列后，米开朗基罗画展的文本以 0.7035 超过油画修复的 0.6912。标记反映这张图在给定填充值和候选集下的排名变化，不能当作模型内部注意力权重或全库准确率。

## 从课程附件提取权重

在 GitHub 克隆或解压源码后，把下方 ZIP 路径改为课程附件的实际位置，从项目根目录执行：

```powershell
tar -xf "$HOME\Downloads\Python_Final_Project.zip" --strip-components 1 Python_Final_Project/openclip.npz
Get-FileHash -Algorithm SHA256 openclip.npz
```

权重大小为 613,030,292 字节，SHA-256 为 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`。该文件超过 GitHub 普通 Git 的单文件限制。默认的十组图片、案例和教师参考已放在 `demo_data/`，运行时可离线读取。

课程附件根目录的 `data.csv` 含 20,000 条来源记录。可用相同的 `tar` 命令提取 `Python_Final_Project/data.csv`。`--full-gallery` 还需要课程目录中的 `datasets/sources.csv`、已恢复的原图和 `openclip_teacher/runs/current/gallery.npz`。本次附件提供的是十组样例验证所需的文件。

## 如何跟着一次查询读代码

| 想弄懂的问题 | 从哪里开始读 |
| --- | --- |
| 一句话怎么找到图片？ | [workbench.py](workbench.py) 的 `text_scores` → [clip.py](clip.py) 的 `encode_text` 和 `similarity`。一张图一行，查询一句话就得到一列分数。 |
| 图片怎样变成一个向量？ | [image_encoder.py](image_encoder.py) 先看 `ImageEncoder.__call__`，再看 `embed` 和 `patchify`。每张图的第 0 行是 CLS，后 49 行对应图块。 |
| 一个注意力头算什么？ | 同一文件的 `MultiHeadAttention.__call__`。Q 与 K 决定每个位置的权重，再按权重汇总 V。 |
| 为什么文本不能也取第 0 行？ | [text_encoder.py](text_encoder.py) 的 `TextEncoder.__call__`。因果注意力只允许看当前和之前的位置，程序取第一个 EOT 处的整句表示。 |
| 图 72 怎样反查新闻？ | [workbench.py](workbench.py) 的 `captions` 取图像矩阵的第 72 行，与文本矩阵比较，返回一行分数。 |
| 滑块为何不用再次编码？ | [workbench.py](workbench.py) 的 `search` 返回两组分数，[app.js](workbench_ui/app.js) 的 `renderRanking` 只重新加权和排序。 |

### 怎样读 NumPy 的三个下标

假设 `x` 的形状是 `[2, 50, 768]`，三个轴依次表示图片、位置、特征。
`x[:, 0, :]` 中第一个冒号选中两张图，数字 0 选中每张图的 CLS，最后一个冒号保留全部 768 个特征。
项目里把这一步展开为循环，结果形状是 `[2, 768]`。

```python
cls_vectors = []
for image_tokens in x:
    cls_vector = image_tokens[0]
    cls_vectors.append(cls_vector)
cls_batch = np.stack(cls_vectors, axis=0)
```

## 代码结构

| 文件 | 功能 |
| --- | --- |
| `preprocess_image.py`、`preprocess_text.py` | 课程提供的图像缩放、中心裁剪、标准化及原始 BPE |
| `image_encoder.py` | 49 个图像块、CLS 和位置编码，12 层视觉 Transformer 和图像特征归一化 |
| `text_encoder.py` | 77 个文本 token、12 层因果 Transformer、首个 EOT 池化及归一化 |
| `clip.py` | 加载权重，计算余弦相似度、双向对比损失及候选排序 |
| `test.py` | 教师参考检查、文本搜图、图片搜文及交互入口 |
| `workbench.py`、`workbench_ui/` | 双向检索、综合搜索、图片收藏、搜索历史、双文本比较及图像变化对照 |
| `tools/check_search.py` | 浏览器中核对加权排序、收藏、历史回放和无效输入 |
| `tools/verify_results.py` | 补充数值核对、自由输入、批量一致性、计时与绘图 |
| `demo_data/` | 十对图文、原始来源记录、案例和独立参考数据 |
| `results/` | 运行记录、逐次耗时、误差统计和相似度矩阵 |

两座编码器都输出单位长度的 512 维向量，因此 `images @ texts.T` 直接给出余弦分数。矩阵按图像排成行、按文本排成列，搜文取一行，搜图取一列。对比损失对应同批次的配对下标，先对分数乘以 `exp(logit_scale)`，再分别计算两个方向的平均交叉熵。

图像切块先分离块网格与块内像素，再调整轴顺序。单做 `reshape` 虽然能得到相同的输出形状，但会改变每块所包含的像素。文本塔读取首个 EOT 位置，因果掩码让后面的 token 无法影响该位置。两塔的普通线性层权重按 `[out,in]` 存储，最终投影按 `[in,out]` 存储。

## 验证结果

课程检查通过了 **5 个文本搜图和 5 个图片搜文案例**。教师参考核对采用 `atol=5e-5`、`rtol=5e-4`，770 个 BPE ID 全部一致，图像和文本各 5,120 个元素均在误差范围内。

| 特征 | 最大绝对误差 | 平均绝对误差 | 最大误差 / 允许误差 |
| --- | ---: | ---: | ---: |
| 图像 | `4.284e-7` | `6.308e-8` | `0.007531` |
| 文本 | `2.310e-7` | `4.450e-8` | `0.004272` |

配对批次损失为 `0.00001292`。把文本循环错移一位后，损失升到 `23.01336`。补充检查还验证了首个 EOT 之后追加文字时的输出、长文本截断及单张/批量结果。自由文本 “a red sports car at an auto show” 找到了第 7 条汽车新闻图片，余弦分数为 `0.6334`。将该示例图转灰度并缩放到 320×240 后查询，仍返回同一条新闻，分数为 `0.7995`。

![十对示例的余弦相似度矩阵](results/similarity_matrix.png)

图中粗体对角线是原始图文配对，编号对应 `demo_data/cases.json` 中的顺序。这里的 10 对样例由课程筛选，用于验证代码和观察分数分布。评估 20,000 条图库的模型效果需要另做独立测评。

### 耗时与复现

实测环境为 Windows 11、AMD Ryzen 7 9700X、Python 3.13.12、NumPy 2.4.2、Pillow 12.1.1，`OPENBLAS_NUM_THREADS=4`。

| 操作 | 本机墙钟时间 |
| --- | ---: |
| `python test.py --check` 完整命令，测 1 次 | 6.706 s |
| 单次权重加载和编码器初始化 | 0.434 s |
| 编码 10 张已预处理图片，3 次中位数 | 2.340 s |
| 编码 10 条已分词文本，3 次中位数 | 2.362 s |

后两项只计编码器前向。完整命令包含进程启动、模型加载、图文预处理、验证和结果打印。原始记录见 [课程检查](results/course-check.txt) 和 [补充验证](results/verification.json)。

```powershell
python tools/verify_results.py
# 可选，重新生成相似度矩阵图
python -m pip install matplotlib==3.11.1
python tools/verify_results.py --plot
```

课程原始说明保存在 [COURSE_README.md](docs/COURSE_README.md)。课程提供模型、预处理、测试和参考数据。本次代码补全、数值验证和说明整理由 Codex 协助完成。
