# 04 · 相邻工程知识点（Inbox）

> 这一篇记录学习清单中与 LLM 相邻、但同样在跟踪的主题。先记要点，后续展开成独立文档或实验记录。

## 1. ECS = Elastic Compute Service（弹性计算服务）

- 阿里云的产品名 —— 弹性云服务器，通俗说就是"云上的虚拟机"：按需选 CPU / 内存 / 系统盘 / 带宽，随时升降配。
- 通用含义：Elastic Compute Service，各家云的同类产品还有 AWS EC2、GCP Compute Engine。
- 相关概念：VPC、安全组、公网 IP、快照、带宽计费。

## 2. Android Common Kernel（ACK）

要点备忘（来自学习清单）：

- 内核源码放在独立的 `kernel/common` 仓，即 **Android Common Kernel（ACK）**。
- 需要用 `repo` 工具基于 manifest 单独同步：

```
repo init -u https://android.googlesource.com/kernel/manifest
```

- 使用 **Bazel / Kleaf** 单独构建（Kleaf 是 Android 内核基于 Bazel 的构建系统）。

## 3. 内存抖动（memory jitter）实验

- 概念：内存被频繁、小块、反复地分配与释放，导致延迟毛刺、分配性能抖动，甚至回收压力上升。在 Android 端最常见的原因是频繁创建对象触发 GC。
- 与 OOM 的区别：OOM 是"内存不够崩了"；抖动是"内存够用但反复折腾，表现为时延抖动"。
- 计划：在戴尔 R630（Proxmox 虚拟化环境）上做对照实验，从宿主机侧采集指标（如 `memory.events`、PSI、`vmstat`、`journalctl -k`），用于区分抖动与 OOM。
- 状态：待实验。

## 4. OpenCode 安卓客户端语音识别 bug

- 现象（红米 K80 Ultra）：已授权麦克风，但客户端自带听写按钮提示权限关闭；Gboard 语音输入可正常使用。
- 相关：上游 issue #126；PR #479 提出走服务器转写的 Remote Dictation 方案。
- 状态：跟踪中。

## 5. 待确认的选型观点

- 办公场景（PPT 生成）能力对比：`hy` 办公 vs `ds` —— 缩写含义与结论均待核验，先记为待验证观点。
