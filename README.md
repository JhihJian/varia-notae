# VARIA NOTAE

个人计算机技术积累站。零框架依赖，极简黑白线条风格，对于尚无内容的部分保持留空。

## 目录结构

- `content/`：存放 Markdown 笔记源文件。以下划线 `_` 开头的文件或 `draft: true` 不会发布。
- `WRITING.md`：文章写作规范（极简、闭环、不清晰之处留空）。
- `src/`：零依赖构建器（`build.mjs`）、Markdown 解析器（`markdown.mjs`）、页面模板（`template.mjs`）、样式（`style.css`）与预览服务（`server.mjs`）。
- `dist/`：生成的纯静态站点输出。

## 写作规范

在 `content/` 下新建任意 `.md` 文件（支持子目录），顶部添加 Frontmatter：

```yaml
---
title: 笔记标题
date: 2026-12-15
tags: [linux, network]
draft: false
---
```

只有已发布文章包含的标签才会出现在页面顶部，没有文章的领域自动隐藏。

## 运行命令

```bash
# 构建静态站点到 dist/
npm run build

# 启动本地预览服务（监听 0.0.0.0:4321，支持文件变更自动重构建）
npm run dev
```
