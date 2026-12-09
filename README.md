# ADC-007 Pipeline Lab

两条独立但在同一页面可见的实验路径：

* TypeScript **forward-only 调度模拟**保留四阶段时间线。同虚拟设备按微批次提交顺序串行，阶段依赖限制启动时间。不是1F1B训练调度，不保证最优调度，不执行GPU。总时间和吞吐使用输入的模拟毫秒。`idleMs`为完整作业窗口减阶段忙碌时间；`tailIdleMs`为全作业结束减该阶段最后结束。激活数值为假设估计，不是实际驻留峰值。
* Python标准库 **CPU真实数值训练**：8维输入、12维tanh隐藏层、标量线性输出、均方损失与一次同步SGD。每个微批次真实前向/反向，所有微批次使用同一版本参数，以实际全局样本数归一；最后才更新参数。含唯一sample ID、原序输出、完整梯度、更新参数、末批分组。原 `train_step` 是顺序执行，不提供通信、检查点迁移、GPU或跨步异步训练。
* 新增独立的 **两阶段交错数值训练入口** `native/pipeline.py`：阶段0和阶段1按微批交错执行真实前向/反向，最多两个微批的激活在途，所有事件标记同一参数版本；全部反向贡献完成后只更新一次。返回事件轨迹、样本输出、全量梯度和更新参数。执行仍是单进程CPU事件顺序，不是物理并行或跨训练步异步更新；它与前向耗时模拟互不驱动。
* 新增 **主路径 + 跨层路径双分支汇合数值训练入口** `native/dual_path.py`：同一输入的共享阶段0 tanh 表征 `a` 同时进入主头（`m=b2+W2·a`）与跨层投影（`c=bc+Wc·a`，把前面表征再次送到汇合点），两路在加法汇合点 `q=m+gate·c` 共同决定唯一标量输出；微批按既有有界交错节奏流式执行（最多两个微批、`max_inflight_samples` 同步上界），所有事件与结果标记同一参数版本/更新步，两路反向贡献按来源分别累加（`gradient_contributions.main/cross`）并在全部微批归约后只更新一次。`cross_gate=0` 即跨层关闭（主前缀与 `pipeline.train_pipeline_step` 逐位一致、跨层贡献严格为零），`cross_gate=1` 为开启，`cancel_cross_to_main` 以 `Wc=-W2、bc=-b2` 构造两路数值精确相消。返回三工况所需的输出、总梯度与分路参数贡献、更新参数、逐样本汇合账本 `merge_ledger`、事件轨迹和在途上限；`verify_dual_ledger` 独立核对前向账本、汇合梯度扇出、贡献可加性、样本/分区不重不漏与单参数版本。配套 `native/dual_path_benchmark.py` 生成 `public/dual-path-benchmark.json`，页面新增只读卡片展示三工况与分段矩阵。

## 运行

环境：Python 3.9+（无需numpy/GPU）；Node 22+。本次验证环境见生成JSON。

```sh
npm ci
npm run test:native
npm run benchmark
npm run benchmark:pipeline
npm run benchmark:dualpath
npm run dev
npm run typecheck
npm test
npm run build
```

`npm run benchmark`更新`public/training-benchmark.json`；开发页面刷新或重新构建后展示它，包括真实输出与梯度。页面调度控件仅改变模拟，不会重新执行Python。页面会明确报告JSON读取失败。文件含源代码SHA256和环境，修改内核后须重新生成；静态网页没有Python执行服务。

`npm run benchmark:pipeline`更新`public/pipeline-benchmark.json`，独立记录交错数值执行和原同步训练在同一输入上的重复墙钟、分轮`tracemalloc`分配峰值，以及对独立整批参考的输出、梯度、参数误差。事件记录含微批编号、阶段、前反向和参数版本。页面另有只读卡片展示这份命令快照；模拟控件不会重新执行数值训练。`tracemalloc`不是进程RSS或显存；该入口不能证明跨设备吞吐。

`npm run benchmark:dualpath`更新`public/dual-path-benchmark.json`（schema 2），对**跨层关闭（gate=0）、跨层开启（gate=1）、两路数值相消（`Wc=-W2、bc=-b2`）**三个工况分别报告：真实输出与 loss、总梯度、按主路/跨层来源分解的参数贡献与六个参数组的 L2/最大绝对值、更新参数、逐样本汇合账本（`main_logit` M、`cross_logit_raw` C、`cross_contribution` gC、`merge_value` M+gC、残差、`upstream_grad`=2r/n、向主路/跨层的汇合梯度、回传共享阶段0的分路 `shared_hidden_grad_main/cross`）、事件轨迹与在途上限；每个工况都与独立整批 `math.fsum` 参考核对输出、总梯度、参数及两支贡献，最大绝对误差门槛 1e-12。关闭工况额外要求主前缀（W1/b1/W2/b2，长度 d·h+2h+1）与 `train_pipeline_step` 的输出/loss/梯度/参数**逐位相等**且跨层数组全零；相消工况要求每样本 `M+C==0`、汇合值与输出精确为 0、共享 W1/b1 的主/跨梯度逐样本反号并在总账中精确抵消，而 `Wc` 梯度等于 `W2` 梯度、`bc` 等于 `b2`（两个头同向叠加）。报告还含固定 11 样本在微批 1/2/3/7/11/20 下的分段矩阵（块数、尾批长度、覆盖样本数、在途微批/样本上限、对整批参考误差、跨分段不变误差、账本判定）与 1025 样本/微批 64 的尾压测（17 块、尾批 1、在途恒定 2 微批/128 样本）。`native/test_dual_path.py` 共 14 个用例：手算相消 oracle（d=h=1、目标 y=1、lr=.25：loss=1、输出 `[0,0]`、总梯度 `[-40,-10,0,-2,0,-2]`、更新参数 `[10,2.5,2,2.5,3,-1.5]`，并验证跨层把 W1 贡献从 -16 追加到 -40）、关闭逐位等价、六种分段对整批参考、单样本/非整除尾批账目、分段间样本身份与输出一致、500 样本尾批在途有界、中心差分覆盖小维度全部参数（含跨层；关闭时跨层参数差分严格为 0）、20 步更新对齐与样本重排恒等、输入参数不被修改、事件版本/顺序、账本篡改可检出、非法微批/gate/lr/维度/重复 ID/形状/非有限输入拒绝；`native/test_dual_path_benchmark.py` 以子进程跑 `--samples 11 --microbatch 3 --repeat 3` 校验 JSON 结构、三工况验收、分段矩阵、尾压测与源码 SHA256。该入口同样是单进程 CPU 事件顺序，不执行物理并行。

独立整批标量参考使用独立前向循环、按列归约梯度；测试还用中心差分检查每个参数梯度。正常、非整除尾批、单样本、不同微批大小、重复ID、非法维度/非有限输入、样本重排和20步更新均覆盖。有限输入仍可能导致算术溢出；原生内核检测非有限输出/梯度/更新并拒绝返回，基准禁止写入NaN/Infinity。模拟时间或派生指标超出浮点表示范围也明确拒绝。新增可手算的tanh(0)梯度与全局均值归一化测试。基准最大绝对误差门槛1e-12适用于内置小规模float64负载；不宣称普遍数值误差保证。

```sh
python3 native/benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-large.json
python3 native/pipeline_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-pipeline-large.json
python3 native/dual_path_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-dual-large.json
```

每轮从相同参数重做一个训练步；预热一次，墙钟`perf_counter_ns`重复7次并保留原值。另做7次`tracemalloc`测内核新增Python分配峰值，不把内存跟踪开销混入墙钟。该值包含返回输出/梯度/参数与sample ID分组，不含预先生成的输入、初始参数、解释器及进程RSS。它不是显存，也不能代表仅激活内存。固定种子保证数据一致，不保证不同机器墙钟一致；基准不是GPU性能。所有候选题仍须逐题建立真实预算和独立P5/P6验收。

## 提示词文档

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-007_提示词_1209.md)，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
