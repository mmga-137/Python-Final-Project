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

## 图文检索对照实验台

运行 `python workbench.py`，终端显示地址后打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。启动时用本地权重编码十对课程图文，后续查询复用这些图库特征。网页服务使用 Python 标准库，模型依赖沿用 `requirements.txt`。

- **文字改写对照** · 输入两条描述，选择 Top‑3、Top‑5 或 Top‑10。页面并排显示图片、图注、余弦分数，并列出全部候选的排名变化、两组结果的重合数和各自的第一、二名分差。
- **图片变化对照** · 从图库选一张图片，比较原图、灰度图和中心裁剪图搜出的文本。中心裁剪约保留长宽各 55% 的区域，再送入课程图像预处理。三种输入共用同一批文本候选，并独立列出原配对文本的分数与名次。

默认示例把 `a car` 改写为 `a red sports car at an auto show`。第 7 张汽车图两次都排第一，余弦分数从 0.6789 降至 0.6334，第一、二名的分差却从 0.0875 增至 0.1192。Top‑5 只重合 4 张，第二名也换了。在这一组查询中，具体描述改变的是候选的相对区分度，最高分本身反而下降。

用第 7 张图搜文时，配对原文在原图、灰度和中心裁剪下都排第一，分数分别为 0.7899、0.7961 和 0.7770。灰度时第二名换了，说明在这一次实验中，最高名次保持稳定的同时，后续候选仍会受输入变化影响。结论限于这组输入和十条候选。文本编码使用课程的 77 个 token 上限，余弦分数用于排序。

[文字对照截图](results/workbench-text.png) · [图片对照截图](results/workbench-image.png) · [逐项实验结果](results/workbench-examples.json)


## 从课程附件提取权重

在 GitHub 克隆或解压源码后，把下方 ZIP 路径改为课程附件的实际位置，从项目根目录执行：

```powershell
tar -xf 'C:\Users\HuKai\Downloads\Python_Final_Project.zip' --strip-components 1 Python_Final_Project/openclip.npz
Get-FileHash -Algorithm SHA256 openclip.npz
```

权重大小为 613,030,292 字节，SHA-256 为 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`。该文件超过 GitHub 普通 Git 的单文件限制。默认的十组图片、案例和教师参考已放在 `demo_data/`，运行时可离线读取。

课程附件根目录的 `data.csv` 含 20,000 条来源记录。可用相同的 `tar` 命令提取 `Python_Final_Project/data.csv`。`--full-gallery` 还需要课程目录中的 `datasets/sources.csv`、已恢复的原图和 `openclip_teacher/runs/current/gallery.npz`。本次附件提供的是十组样例验证所需的文件。

## 代码结构

| 文件 | 功能 |
| --- | --- |
| `preprocess_image.py`、`preprocess_text.py` | 课程提供的图像缩放、中心裁剪、标准化及原始 BPE |
| `image_encoder.py` | 49 个图像块、CLS 和位置编码，12 层视觉 Transformer 和图像特征归一化 |
| `text_encoder.py` | 77 个文本 token、12 层因果 Transformer、首个 EOT 池化及归一化 |
| `clip.py` | 加载权重，计算余弦相似度、双向对比损失及候选排序 |
| `test.py` | 教师参考检查、文本搜图、图片搜文及交互入口 |
| `workbench.py`、`workbench_ui/` | 本地 Web 实验入口、双文本比较及图像变化对照 |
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
