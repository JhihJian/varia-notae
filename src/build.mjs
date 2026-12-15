import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseFrontmatter, markdownToHtml } from './markdown.mjs';
import { renderIndexPage, renderNotePage } from './template.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const CONTENT_DIR = path.join(ROOT_DIR, 'content');
const DIST_DIR = path.join(ROOT_DIR, 'dist');

function collectMarkdownFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  const files = [];

  for (const entry of entries) {
    if (entry.name.startsWith('_') || entry.name.startsWith('.')) continue;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...collectMarkdownFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith('.md')) {
      files.push(fullPath);
    }
  }
  return files;
}

function writeFileEnsureDir(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content, 'utf8');
}

export function build() {
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(DIST_DIR, { recursive: true });

  // 复制样式表
  fs.copyFileSync(path.join(__dirname, 'style.css'), path.join(DIST_DIR, 'style.css'));

  // 复制静态资源（如 SVG 图示）
  const assetsSrc = path.join(CONTENT_DIR, 'assets');
  if (fs.existsSync(assetsSrc)) {
    fs.cpSync(assetsSrc, path.join(DIST_DIR, 'assets'), { recursive: true });
  }

  const files = collectMarkdownFiles(CONTENT_DIR);
  const notes = [];

  for (const filePath of files) {
    const raw = fs.readFileSync(filePath, 'utf8');
    const { meta, body } = parseFrontmatter(raw);
    if (meta.draft === true) continue;

    const relPath = path.relative(CONTENT_DIR, filePath);
    const slug = relPath.replace(/\.md$/, '').replace(/[\\/]+/g, '-');
    const tags = Array.isArray(meta.tags) ? meta.tags : [];

    notes.push({
      slug,
      title: meta.title || slug,
      date: meta.date || '',
      tags,
      html: markdownToHtml(body),
    });
  }

  // 按日期倒序
  notes.sort((a, b) => (b.date || '').localeCompare(a.date || ''));

  // 仅收集实际存在的标签
  const tagSet = new Set();
  for (const note of notes) {
    for (const tag of note.tags) {
      tagSet.add(tag);
    }
  }
  const allTags = Array.from(tagSet).sort((a, b) => a.localeCompare(b));

  // 生成首页
  writeFileEnsureDir(
    path.join(DIST_DIR, 'index.html'),
    renderIndexPage({ notes, tags: allTags, rootPrefix: './' })
  );

  // 生成各文章页
  for (const note of notes) {
    writeFileEnsureDir(
      path.join(DIST_DIR, 'notes', note.slug, 'index.html'),
      renderNotePage({ note, rootPrefix: '../../' })
    );
  }

  // 生成各标签页
  for (const tag of allTags) {
    const filtered = notes.filter((n) => n.tags.includes(tag));
    writeFileEnsureDir(
      path.join(DIST_DIR, 'tags', tag, 'index.html'),
      renderIndexPage({ notes: filtered, tags: allTags, activeTag: tag, rootPrefix: '../../' })
    );
  }

  console.log(`Built ${notes.length} notes, ${allTags.length} tags -> dist/`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  build();
}
