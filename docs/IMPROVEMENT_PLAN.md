# 平台优化计划（借鉴 VLM-AutoYOLO 的工程化经验）

> 状态图例：⬜ 未开始 ｜ 🟡 进行中 ｜ ✅ 已完成 ｜ ➖ 本期不做 / 已具备
> 许可提醒：VLM-AutoYOLO 为 AGPL-3.0，**只借鉴设计思路，代码全部自行实现**。
> 最近更新：2026-12-10

## 一、P0 工程基础

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| P0-1 | 项目 README、`.gitignore` 清理 | `README.md`，忽略 `*.db-wal/shm` | 根目录有 README，含启动、结构、测试说明 | ✅ |
| P0-2 | 数据库迁移（Alembic） | `backend/alembic.ini`、`backend/alembic/` 基线迁移 | `alembic upgrade head` 可在空库建表；迁移测试通过（目录实际为 `backend/migrations/`，避免与 alembic 包重名） | ✅ |
| P0-3 | 统一命令行 `cli.py` | `cli.py`：setup/start/stop/status | `python cli.py --help` 可用，跨平台 | ✅ |
| P0-4 | Docker 部署 | `backend/Dockerfile`、`docker-compose.yml` | compose 文件语法合法，含 backend + PostgreSQL（仅校验 YAML，未实际 build） | ✅ |
| P0-5 | CI | `.github/workflows/ci.yml` | 跑 pytest 与前端构建（仅校验 YAML，需推送后在 GitHub 验证） | ✅ |

## 二、P1 测试体系

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| P1-1 | pytest 配置与工具层单测 | `pytest.ini`、`worker/tests/test_*.py` | splitter、yolo_io 等纯逻辑有单测并全部通过 | ✅ |
| P1-2 | 回归快照测试（框位置漂移） | `worker/tests/test_regression_snapshots.py` + `snapshots/` | 过滤/NMS 输出与基线 JSON 一致，漂移时失败 | ✅ |
| P1-3 | 迁移测试 | `tests/test_alembic_migrations.py` | 空库升级后表齐全 | ✅ |

## 三、P2 功能补强

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| P2-1 | 框过滤与 NMS 去重 | `worker/utils/box_filter.py` | 同类 IoU 去重、最小面积/置信度过滤，有单测 | ✅ |
| P2-2 | 多格式数据集导出 | `worker/utils/dataset_formats.py`：COCO、VOC | 导出文件结构合法，有单测 | ✅ |
| P2-3 | 多格式数据集导入 | 同上：COCO、VOC → YOLO | 往返（YOLO→格式→YOLO）坐标误差小于 1e-3 | ✅ |
| P2-4 | 视频抽帧 SSIM 去重 | `worker/utils/frame_dedup.py` | 相似帧被去除，有单测 | ✅ |
| P2-5 | GPU 管理支持 MPS | `worker/pipeline/gpu_manager.py` | 已支持 CUDA/MPS/CPU | ➖ 已具备 |

## 四、P3 进阶（第二批）

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| P3-1a | 分割标注格式（YOLO-Seg）读写与 mask→多边形 | `worker/utils/seg_io.py` | 多边形与 mask 互转、YOLO-Seg 往返，有单测 | ✅ |
| P3-1b | SAM2 mask 细化器（可选，懒加载） | `worker/pipeline/sam2_refiner.py` | bbox→多边形；模型可注入，单测用假模型；未装权重时给出明确报错 | ✅ |
| P3-4 | 分块上传与断点续传 | `backend/services/chunked_upload.py`、`routers/chunked_upload.py` | init/传块/查询进度/合并；重复块幂等；路径穿越被拒；有单测 | ✅ |
| P3-5 | Playwright E2E 冒烟 | `frontend/playwright.config.ts`、`frontend/e2e/login.spec.ts`、CI 步骤 | 登录页的失败/成功路径（接口 mock）通过 | ✅ |
| P3-6a | NMS 接入打标输出 | `worker/main.py` 保存标签前对结果逐图 NMS（默认 IoU 0.6，请求参数 `nms_iou_threshold` 可调，<=0 关闭；用户预标注不处理） | 结果含 `nms_removed_count`；有单测 | ✅ |
| P3-6b | COCO/VOC 导入接入上传流程 | `backend/services/annotation_import.py`、`POST /api/files/{task_id}/import-annotations`，`check-annotations` 新增 `class_names` | 上传 json/xml 后转成同名 YOLO txt 并写 `classes.txt`，不覆盖已有 txt；有接口测试 | ✅ |
| P3-6c | 前端使用分块上传与标注导入 | `Upload.tsx`、`api/backend.ts`（`uploadChunked`/`uploadAuto`/`importAnnotations`/`processVideo`）、后端 `POST /api/files/process-video` | 大于 32MB 的文件自动分块，失败可续传；视频分块后拆帧；E2E 覆盖续传 | ✅ |

## 四点五、跨机器工作流与断点续跑（M1~M4）

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| M1 | 环境保护与路径可移植 | `backend/services/path_utils.py`、`data.yaml` 相对路径 `path: .`、`raw_boxes.json` 跨机回退、`seed_trainer.py` 与 `local_trainer.py`（支持 `batch` 与本地导出）、`gpu_manager.py` CUDA 错配检测、`cli.py setup --system-python --keep-torch` & `cli.py doctor` | 绝不覆盖 CUDA PyTorch；跨系统路径可解析；单测通过 | ✅ |
| M2 | 服务端 Checkpoint 与「我的任务」续跑 | Alembic `0002_task_checkpoint`、`GET/PATCH /api/tasks/{id}/checkpoint`、`TaskDrawer.tsx`、`App.tsx` 实时 GPU/CPU 徽章与步骤条跳转、`TrainConfig.tsx` CPU→GPU 一键升级配置提示 | 刷新/换机可完整恢复任务；API Key 与 `device='cpu'` 均自动剥离 | ✅ |
| M3 | 单任务迁移包导出/导入（`.cvproj.zip`） | `backend/services/task_bundle.py`、`GET /export-bundle`、`POST /import-bundle`、`cli.py export-task / import-task`、前端导入导出入口 | 排除 API Key；防 Zip-Slip；导入后路径重写并可无缝续跑 | ✅ |
| M4 | 无头 GPU 批跑 CLI | `worker/pipeline/headless_runner.py`、`cli.py run-gpu <task_id>` | CUDA 错配或 `--require-gpu` 无卡时立即中止，防止浪费租赁 GPU 时长 | ✅ |

## 四点六、AI 需求沟通、方案规划与规则引擎重构（R1~R3）

| ID | 事项 | 交付物 | 验收标准 | 状态 |
|----|------|--------|----------|------|
| R1 | 规则引擎 v2 + 算子注册表 + 编译导出 | `worker/pipeline/event_engine.py`、`tracking_runtime.py`、`runtime_session.py`、`frame_adapter.py`、`backend/services/rule_operators.py`、`pipeline_compiler.py` | 支持 11 类规则算子（多边形 ROI、拌线双向计数、目标停稳、油库三角木前后两侧 `flanking_both_sides`、加油枪插仓口 `overlap`、超员/离岗、安全距离、OCR 编号校验、防抖/冷却/时段、AST 沙箱脚本）及工程包同步导出 | ✅ |
| R2 | AI 沟通与方案规划重构 | `conversation_agent.py`、`config_generator_agent.py`、`negotiation_orchestrator.py`、`routers/negotiate.py`、`vlm_algorithm_planner.py`、`algorithm_planner.py`、`routers/algorithm.py` | 首轮两栏拆解 + 快捷确认选项 `suggested_options`；油库仓位/三角木场景范例与兜底；过滤非 Ultralytics 底座；新增 `GET /rule-operators` 与 `PUT /plan/{task_id}/rules` | ✅ |
| R3 | 方案页可视化蓝图与交互画布 | `NegotiationChat.tsx`、`RegionLineCanvas.tsx`、`RuleBlueprintEditor.tsx`、`AlgorithmPlan.tsx` | 快捷回复 chips、4 步大白话落地蓝图、多边形 ROI/拌线交互画布、大白话规则编辑卡片、油库模板一键添加、规则沙箱推演与 `pipeline.json` 预览 | ✅ |
| R4 | 小白一键最佳配置推荐 + 流程体验与视频规则闭环 | `preset_recommender.py`、`POST /recommend-preset`、`SmartPresetCard.tsx`、精简动态步骤条、`Upload.tsx` 自动样图抽帧、`ReviewAutoLabels.tsx` 鉴权修复、`Delivery.tsx` 接受交付、`video_inference.py` + `VideoInferenceDemo.tsx` R1 规则联动与工程包 `run_video.py` | 结合部署设备/需求/真实算力一键同步 6 项全链路配置（保留专家自定义）；视频演示与导出包直接联动多边形 ROI/拌线与 R1 告警事件 | ✅ |
| D1~D2 | 外部系统信号对接、边缘微服务、模型永久留存与难例回流闭环 | `event_engine.py`（`triggered`/`recovered` 状态恢复）、`signal_dispatcher.py`（Webhook+HMAC / MQTT / 纯 Python Modbus TCP）、`edge_runtime_server.py`（RTSP 重连 / 多路鹤位 / REST / MJPEG / `hard_samples/` 难例收集）、`INTEGRATION_API.md` + `Dockerfile.runtime` + 整包 ZIP、`model_retention.py`、`SignalIntegrationPanel.tsx`、`TaskDrawer.tsx` 难例增量快捷入口 | 完整联锁触发/恢复信号；模型永久归档防丢失；一键整包 ZIP 部署；现场 `hard_samples/` 直接拖回平台增量微调 | ✅ |
| UI-B | Fieldnote 工作台 + Liquid Glass 液态磨砂玻璃重构 & 前后端实机联调 | `globals.css`、`App.tsx`、`Login.tsx`、`TaskDrawer.tsx`、`SettingsPanel.tsx`、`SmartPresetCard.tsx`、`TrainingMonitor.tsx`、`Delivery.tsx`、`RegionLineCanvas.tsx`、`VideoInferenceDemo.tsx`、`vite.config.ts`（修复 Windows 盘符大小写导致 Rollup 重复打包 Zustand store） | 左侧黑曜石导航栏 + 悬浮液态磨砂玻璃顶栏/抽屉/弹窗 + 深色黑曜石媒体视口 + 24 段训练状态条；实机后端+Worker 11 项联调与 Playwright E2E 全部通过 | ✅ |

## 已取消

| ID | 事项 | 原因 |
|----|------|------|
| P3-2 | 前端国际化 | 用户决定不做 |
| P3-3 | schemas/repositories 分层 | 用户决定不做 |
## 五、变更记录

- 2026-12-10：创建计划，开始实施。
- 2026-12-10：P0-1~P2-4 完成，pytest 18 项全部通过；P2-5 经核查已具备（gpu_manager 已支持 MPS）；P3 系列留待后续。
- 2026-12-10：P3-2、P3-3 取消；P3 剩余项重新整理为 P3-1a/1b/4/5，开始开发。
- 2026-12-10：P3-1a/1b/4/5 完成。pytest 30 项通过；Playwright 3 项通过。SAM2 细化器仅用假模型测试，未加载真实权重；尚未接入打标流程与 local_trainer 的分割训练。分块上传路由已注册到 main.py。
- 2026-12-10：P3-6a/6b/6c 完成。pytest 48 项、Playwright 5 项通过，tsc 无报错。未在真实 GPU 打标流程和真实浏览器大文件上传中实测。
- 2026-12-11：修复端到端训练 8 处阻断并实跑打标→增强→划分→训练→下载 `best.pt` 闭环；新增统一离线模型仓库 `models/`、`EnvironmentPrep` 修复、YOLO12 与多任务底座；完成跨机两阶段工作流 M1~M4（CUDA PyTorch 保护、路径可移植、服务端 Checkpoint、「我的任务」抽屉、`.cvproj.zip` 导出导入与无头 `cli.py run-gpu`）。
- 2026-12-11：完成 AI 需求沟通、方案规划与规则引擎 R1~R3 重构（11 类可执行规则算子 + 油库仓位识别与车辆停稳后轮胎前后三角木专项打磨 + AST 安全沙箱 + 4 步大白话落地蓝图 + 多边形/拌线交互画布 + 规则沙箱推演）。全量 pytest 74 项、tsc、Vite build 与 Playwright 5 项均通过。
- 2026-12-12：完成方案 B（Fieldnote 完整工作台 + Liquid Glass 液态磨砂玻璃系统）全套前端 UI 重构并执行真实 Backend + Worker + 浏览器前后端联调；联调排查并根治 Windows 盘符大小写导致 Vite/Rollup 重复打包 `authStore`/`settingsStore` 的生产构建隐患（`vite.config.ts` 规范化 `realpathSync.native`），同时优化 1280px 步骤条零溢出与 `<select>` 下拉箭头；11 项实机接口联调、7 项真机浏览器交互验收及 Playwright E2E 5 项全部通过。

