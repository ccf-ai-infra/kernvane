# 模力方舟容器准备与登录（MetaX C550）

本页是云平台操作指南，只负责把开发者带到一个可用的 C550 云端终端，以及说明代码如何传到容器。**如果你已经有自己的 C550 容器和连接方式（Web 终端、SSH、VS Code Remote 等），可以跳过本页，直接从 [Tutorial 的 Phase 1](./tutorial-qwen4-c550.md#phase-1) 开始。**

PyTorch、CMake 兼容层、Kernvane 构建和模型部署等步骤统一由 [Tutorial](./tutorial-qwen4-c550.md) 维护，本页不重复。

返回：[文档总览](./README.md) · 动手部署：[Tutorial](./tutorial-qwen4-c550.md)

## 目录

- [1. 选择容器与镜像](#select)
- [2. 设置密码并连接](#connect)
- [3. 使用 VS Code Remote（可选）](#vscode)
- [4. 传输源码（含 Git bundle）](#transfer)
- [5. 确认已经连对](#verify)
- [6. 常见问题](#issues)
- [7. 保存与清理注意事项](#storage)
- [8. 下一步](#next)

<a id="select"></a>

## 1. 选择容器与镜像

在模力方舟组织工作台打开「算力容器」，已有运行中的实例可以直接复用；新建实例时选择：

| 项目 | 本次选择 |
| --- | --- |
| GPU | 沐曦 MetaX C550，64 GiB × 1 |
| 镜像菜单 | vLLM → 0.30.0 → Python 3.12 → maca 3.9.0.1010 |
| 容器系统 | Ubuntu 24.04.1 LTS，x86_64 |
| 工作目录 | `/data` |

平台镜像菜单可能随版本更新。选择的要点是：**一张 C550 64 GiB、Python 3.12、带 MACA SDK**；镜像里预装的 vLLM 版本不是最终运行版本，后续环境配置见 [Tutorial](./tutorial-qwen4-c550.md)。

镜像菜单中的 `maca 3.9.0.1010` 是平台镜像标签，容器内 `mx-smi` 实测报告的 `MACA Version` 为 `3.9.0.31`。后续一切版本记录以容器内 `mx-smi` 和 `$MACA_PATH/Version.txt` 的输出为准。

<a id="connect"></a>

## 2. 设置密码并连接

1. 在实例列表找到自己的容器，点击「设置密码」，输入两次新密码并确认。
2. 点击同一行的 SSH 图标，复制平台给出的完整连接命令。每台实例的用户名、地址和端口不同，直接使用自己的完整命令，保留用户名中的 `root+vm-` 部分。
3. 在 **本地 PowerShell**（或任意 SSH 客户端）执行，替换尖括号内容：

```powershell
ssh -p <端口> <完整用户名>@<主机地址>
```

1. 首次连接会显示主机密钥指纹。与平台或管理员提供的指纹核对一致后输入 `yes`。
2. 输入刚设置的密码并按回车；输入密码时屏幕不会显示字符或星号。

看到类似下面的提示符，就进入了远端 Linux Bash：

```text
(base) root@容器名:/data#
```

之后的教程命令除特别说明外，都在这台远端容器的 Bash 中执行。

<a id="vscode"></a>

## 3. 使用 VS Code Remote（可选）

如果更喜欢在 VS Code 中编辑和运行命令，可以使用 Remote - SSH 扩展连接同一台容器：

1. 在 VS Code 安装 `Remote - SSH` 扩展。
2. 在 SSH 配置中添加平台提供的主机地址、端口和完整用户名（与上面的 `ssh -p ...` 信息一致）。
3. 连接后输入容器密码，打开 `/data` 目录即可。
4. 也可以使用平台提供的 Web 终端；所有方式最终都进入同一个远端 Bash 环境。

> 远程连接方式和端口转发配置以平台说明为准；本教程的命令在普通 SSH 终端和 VS Code Remote 终端中同样适用。

<a id="transfer"></a>

## 4. 传输源码（含 Git bundle）

### 方式 A：容器可以访问 GitHub

直接在远端容器执行：

```bash
git clone https://github.com/ccf-ai-infra/kernvane.git /data/kernvane
```

### 方式 B：容器无法访问 GitHub

在本地仓库（例如 Windows 的 `D:\kernvane`）打包当前分支，再通过 `scp` 传到容器。先检查本地改动，避免未提交内容没有进入 bundle：

```powershell
git status --short
git log -1 --oneline main
git bundle create D:\kernvane.bundle main
git bundle verify D:\kernvane.bundle
```

在 **本地 PowerShell** 上传，注意 `scp` 端口用大写 `-P`，`ssh` 用小写 `-p`：

```powershell
scp -P <端口> D:\kernvane.bundle <完整用户名>@<主机地址>:/data/kernvane.bundle
```

切回**远端容器 Bash**，检查并克隆：

```bash
cd /data
ls -lh kernvane.bundle
git clone -b main kernvane.bundle kernvane
cd /data/kernvane
git log -1 --oneline
```

使用 bundle 克隆后，`origin` 通常指向这个本地文件；后续如需更新源码，可以重新传入新的 bundle 或配置可访问的远端。具体的提交固定与构建见 [Tutorial Phase 1](./tutorial-qwen4-c550.md#phase-1)。

<a id="verify"></a>

## 5. 确认已经连对

进入容器后，先确认当前目录和 GPU 能看到一张 C550：

```bash
pwd
mx-smi
df -h /data
```

预期至少看到：

```text
/data
Name / GPU-State: MetaX C550 / Available
Attached GPUs: 1
```

<a id="issues"></a>

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| `Permission denied` | 核对实例、SSH 完整用户名（包含 `root+vm-`）和本次设置的密码 |
| 主机密钥变更或 `bad signature` 警告 | 即使出现欢迎界面，也先请平台确认主机身份和密钥配置，保留原始警告 |
| `mx-smi` 看不到 GPU | 确认登录的是分配到 C550 的实例；不要继续安装软件 |
| 不知道当前在本地还是远端 | PowerShell 提示符通常是 `PS C:\Users\...>`；远端提示符类似 `(base) root@容器名:/data#` |
| `git clone` 访问 GitHub 超时 | 使用上面的 Git bundle 方式从本地上传仓库 |

<a id="storage"></a>

## 7. 保存与清理注意事项

- 只有 `/root` 和 `/data` 是持久化目录；本教程统一把源码、venv、wheel、日志和模型放在 `/data`。
- 实例到期、余额不足或销毁时，持久化目录也可能被清空；重要源码、日志和配置请及时备份。
- 更换镜像后需要重新检查 Python、MACA 和已安装包版本。

<a id="next"></a>

## 8. 下一步

环境和连接准备好后，从 [Tutorial Phase 1](./tutorial-qwen4-c550.md#phase-1) 开始检查设备、获取源码并读取构建计划。
