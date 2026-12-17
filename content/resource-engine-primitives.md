---
title: 设备无关的资源原语设计与极简跨机实现
date: 2026-12-17
tags: [architecture, remote-execution, resource-engine]
---

跨设备开发工具链通常要在本地与远程 SSH 主机之间切换工作目录。如果上层模块直接区分目标位置，本地调用 `fs` 与 `child_process`，远程再维护一套 SFTP 或独立守护进程，系统很快会分裂出两套行为、两套错误码和两份路径安全校验逻辑，并带来远端手动部署的运维成本。

`ursi-flow` 中的 `resource-engine` 用一套 4300 余行的代码解决了这个问题。它的核心设计可以概括为两点：**面向操作系统的四组位置无关原语**，以及**远端零部署且复用同一份本机实现的单管道多路复用架构**（见图 1）。

![图 1：resource-engine 的设备无关原语与双端复用架构](../../assets/resource-engine-architecture.svg)

## 1. 设备无关的资源管理应该提供哪些原语

要让上层模块彻底摆脱“本地分支 / 远程分支”，资源引擎不能只抽象文件读写，而必须完整覆盖工作台所需的操作系统交互，同时把应用语义隔离在引擎之外。`resource-engine` 将其收敛为**统一寻址**、**四组操作原语**与**统一错误契约**。

### 1.1 统一位置标识

所有操作不再接收裸路径，而是统一接收位置 URI：本机为 `file:///abs/path`，远程为 `ssh://<device>/abs/path`。引擎内部将其解析为 `ResourceTarget { root, device, ssh_args }`。

与位置绑定的两条基础原语是：

- **`realize`**：规范化位置路径，并在**目标所在的机器**上展开 `~`（远程位置返回远端 `$HOME`，而不是调用方本机的主目录）。
- **`ping`**：对已登记的设备执行一次轻量往返探测，返回延迟（RTT）以及对端的版本、操作系统与 CPU 架构。

### 1.2 文件原语：根内安全模型

文件与目录操作采用 **`root + segments`** 的参数模型，而不是拼接后的完整路径字符串。引擎对外暴露 `browse`、`createDir`、`list`、`read`、`download`、`write`、`stat`、`mkdir`、`rename`、`delete` 共 10 个原语，约束如下：

- **路径段强制校验**：`path_guard` 逐段检查 `segments`，拒绝空段、`.`、`..`、`/`、`\`、NUL 字节、控制字符以及超过 255 字符的名称，直接返回 `bad_request`（400）。
- **防符号链接逃逸**：每次解析都在目标机执行 `realpath` 校验，确保最终路径落在规范化根目录之内；写入或建目录时目标尚不存在，则对父目录做 `realpath` 校验后再拼接文件名。越界访问统一返回 `path_outside_root`（403）。
- **根目录 `(dev, ino)` 缓存**：为避免高频操作重复遍历路径 `lstat` 链，引擎在进程内缓存 `原始根 -> (规范根, dev, ino)`，命中时仅需一次 `stat` 核对 inode。目录被删除重建或替换为符号链接时缓存自动失效。
- **并发写乐观锁**：`write` 支持传入 `expectMtime`（来自前一次 `read` 或 `stat`），文件已被他方修改时返回 `conflict`（409）。

### 1.3 进程与终端原语：工作目录模型

与文件不同，进程执行只需提供一个已存在的 `cwd` 位置，不做根内沙箱越界校验，也不注入登录 shell 环境包装（由调用方决定环境变量）。按交互形态收敛为三种原语：

- **`exec`**：一次性命令执行，返回 `{ exitCode, stdout, stderr, timedOut }`，支持超时自动终止。
- **`openPty`**：交互式终端流，返回双向句柄，支持字节写入、窗口尺寸调整（`resize`）与主动关闭。master 端设为非阻塞（`O_NONBLOCK`），写入积压进有界队列并由独立线程排空，保证子进程停止读取（如 `Ctrl-S`）时 `resize` 等控制路径不被阻塞。
- **`spawn`**：非终端管道流式命令，分离输出 `stdout` 与 `stderr`，支持 `writeStdin`、`closeStdin` 以及按进程组发送 `SIGTERM` / `SIGKILL` 清理残余进程。

### 1.4 持续监听原语

针对目录状态同步，提供两类流式监听原语：`watch` 推送目录树内的增删改事件（`create` / `modify` / `remove` / `other`）；`watchDirFiles` 进一步按后缀名过滤，直接推送文件内容增量（`upserts` 与 `removes`）。两者均通过流句柄的取消操作释放资源。

### 1.5 错误契约与语义边界

为了消除本机与远程的报错差异，所有错误统一为 `{ code, status, message }`，其中 11 个 `ErrorCode`（`bad_request` 400、`not_found` 404、`not_dir` 400、`path_outside_root` 403、`exists` 409、`conflict` 409、`too_large` 413、`binary` 415、`ssh_unavailable` 503、`device_not_found` 404、`io` 403/500）构成跨设备契约。

同样重要的是**引擎刻意不覆盖的边界**：

- **不含应用语义**：版本控制（Git）与结构化查询（SQLite）不进入引擎。`@ursi/git` 与 `@ursi/sqlite-query` 作为独立纯 TypeScript 包，只需接收外部注入的 `exec` 函数即可在任意设备上运行。这使引擎与远端代理完全不依赖 `rusqlite` 或特定 CLI 工具，保持最小体积。
- **不持久化状态**：引擎内部不保存设备注册表、目录清单、密码或私钥。远程认证完全依托调用方本机既有的 SSH 配置与凭据代理。

## 2. 如何极简实现：一份代码两处运行

在原语边界清晰的前提下，`resource-engine` 用三个 Rust crate（`core`、`agent`、`napi`）加一层薄 TypeScript 封装实现了全套跨设备能力，核心技巧在于消除重复实现与协议转换。

### 2.1 远端即本机：23 行代码的 Agent 入口

整个引擎的所有系统调用实现都集中在 `core/src/local/` 中（`files.rs`、`process.rs`、`watch.rs`）。控制端在 N-API 宿主机中运行 `core`，而被上传到远端机器的 `ursi-agent` 二进制同样链接 `core`，其 `agent/src/main.rs` 只有 23 行：

1. 收到 `--version` 时输出 `ursi-agent <AGENT_FINGERPRINT>`；
2. 收到 `--stdio` 时直接将标准输入与标准输出交给 `core::mux::serve_stdio(stdin, stdout)`。

`serve_stdio` 解码出一帧 `Request` 后，直接调用 `local::dispatch` 或 `local::open_stream`。**远端没有任何独立的业务逻辑实现**，从而从结构上保证了本机与远程的返回值、边界校验与错误码完全一致。

### 2.2 单一协议形状与三类执行通道

为了避免数据在 JS、Rust、网络协议之间反复转换，`types.rs` 与 `protocol.rs` 定义的 `Request`、`Response` 及各类 DTO 同时承担三种角色：Rust 内部类型、跨机二进制帧的 `bincode` 载荷、以及 N-API 返回给 JS 的 JSON 形状。

`ResourceEngine` 根据目标位置（`Local` 或 `Ssh`）与操作耗时特征，将请求分流至三条通道：

1. **本机同步通道（`dispatch_sync` / `readSync`）**：本机文件读写与 `stat` 通常只需几十微秒，异步调度与 Promise 包装的开销反而更大。N-API 层对本机纯文件操作直接同步返回，`readSync` 更是通过 Buffer 直传绕过 JSON 序列化。
2. **一次性异步通道（`dispatch`）**：本机的 `exec`、`download`、`list` 以及所有远程一次性请求走异步通道，避免阻塞 JS 主线程。
3. **统一流通道（`stream`）**：`openPty`、`spawn` 与 `watch` 返回统一的 `StreamHandle`，封装事件接收端、反向输入发送端（`StreamInput`）与取消动作。本机直接绑定进程/监听的任务句柄，远程则绑定对应的多路复用流 ID。

### 2.3 基于 `ssh -T` 的无状态自举

远程设备无需预先安装服务或开放额外端口。`SshHub` 按设备名维护单飞建连锁，首次连接时拉起系统 `ssh -T -o BatchMode=yes -o LogLevel=ERROR`，并在命令参数中附带一段内嵌的引导脚本：

1. 探测远端 `~/.local/share/ursi/bin/ursi-agent --version`；
2. 将远端返回的指纹与本机编译期生成的源码哈希 `AGENT_FINGERPRINT`（`版本号 + 构建哈希`）比对；
3. 若远端缺失该二进制或指纹不匹配，脚本向标准输出打印 `__URSI_NEED_AGENT__:<os>-<arch>`，随后从标准输入读取字节长度与二进制流，写入临时文件并原子重命名覆盖旧版；
4. 确认就绪后打印 `__URSI_AGENT_READY__`，脚本直接 `exec ursi-agent --stdio` 接管当前标准输入输出管道。

本机升级后无需人工介入，下一次连接会自动完成远端代理的无感替换。

### 2.4 10 字节帧头的单管道多路复用

代理就绪后，同一条 SSH 管道立即切换为全双工二进制帧协议（`mux.rs`）。每帧由固定 10 字节帧头与变长载荷组成（单帧上限 32 MiB，足以覆盖 5 MiB 写文件负载及余量）：

```text
+----------------+----------+----------+----------------+--------------------+
| stream_id: u32 | kind: u8 | flags: u8|   len: u32     |  payload: bincode  |
+----------------+----------+----------+----------------+--------------------+
```

协议仅包含 10 种 `FrameKind`：`Hello` / `HelloAck`（握手与指纹校验）、`Request` / `ResponseOk` / `ResponseErr`（并发乱序请求响应）、`StreamEvent` / `StreamInput`（双向流事件与输入）、`Cancel`（单流取消）以及 `Ping` / `Pong`（心跳与延迟探测）。

控制端 `MuxClient` 维护 `stream_id` 到 `oneshot` 或流通道的映射表，单条 SSH 长连接即可承载上百个并发文件请求与多条终端、监听流。任意一条流触发 `Cancel` 帧时，远端 `serve_stdio` 仅 `abort` 对应 `stream_id` 的任务，同设备上的其他请求不受影响；当 SSH 进程意外退出时，`MuxClient` 一次性将所有在途请求置为 `ssh_unavailable`（503），下一次调用自动触发重连。

## 3. 边界与取舍

- **固定帧长上限**：单帧上限设为 32 MiB，适用于常规源码读写与目录操作，不适合直接传输数百兆甚至数吉字节的超大文件。
- **平台二进制依赖**：无状态自举要求调用方本机缓存目录或 Release 源存在对应远端 `<os>-<arch>` 的 `ursi-agent` 静态二进制；在纯内网且禁用自动下载（`URSI_AGENT_AUTO_DOWNLOAD=0`）的环境下，需提前随安装包携带目标平台产物。
- **同步与异步的显式切分**：本机小文件操作放弃了绝对统一的全异步接口，通过 `callSync` 与 `readSync` 换取微秒级延迟；对上层 TS 调用方而言，这一层差异被封装在异步方法或明确区分的同步接口之后。
