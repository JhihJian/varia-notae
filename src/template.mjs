import { escapeHtml } from './markdown.mjs';

const SITE_NAME = 'VARIA NOTAE';

function renderLayout({ title, metaText = '', content, rootPrefix = './' }) {
  const fullTitle = title ? `${escapeHtml(title)} / ${SITE_NAME}` : SITE_NAME;
  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${fullTitle}</title>
  <link rel="stylesheet" href="${rootPrefix}style.css">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});"></script>
</head>
<body>
  <div class="container">
    <header class="site-header">
      <a class="site-title" href="${rootPrefix}">${SITE_NAME}</a>
      ${metaText ? `<span class="site-meta">${escapeHtml(metaText)}</span>` : ''}
    </header>
    <main>
      ${content}
    </main>
  </div>
</body>
</html>
`;
}

function renderTagBar(tags, activeTag, rootPrefix) {
  if (!tags.length) return '';
  const allLink = `<a class="tag-link${activeTag ? '' : ' active'}" href="${rootPrefix}">ALL</a>`;
  const items = tags.map((tag) => {
    const isActive = tag === activeTag ? ' active' : '';
    return `<a class="tag-link${isActive}" href="${rootPrefix}tags/${encodeURIComponent(tag)}/">#${escapeHtml(tag)}</a>`;
  });
  return `<nav class="tag-bar" aria-label="技术领域">${allLink}${items.join('')}</nav>`;
}

export function renderIndexPage({ notes, tags, activeTag = null, rootPrefix = './' }) {
  const tagBar = renderTagBar(tags, activeTag, rootPrefix);

  let body;
  if (!notes.length) {
    body = `<div class="empty-void">[ 0000 / VOID ]</div>`;
  } else {
    const rows = notes
      .map((note) => {
        const tagText = note.tags.length ? note.tags.map((t) => `#${t}`).join(' ') : '';
        return `<li class="note-item">
          <a class="note-link" href="${rootPrefix}notes/${encodeURIComponent(note.slug)}/">
            <span class="note-date">${escapeHtml(note.date || '----.--.--')}</span>
            <span class="note-title">${escapeHtml(note.title)}</span>
            <span class="note-tags">${escapeHtml(tagText)}</span>
          </a>
        </li>`;
      })
      .join('\n');
    body = `<ul class="note-list">\n${rows}\n</ul>`;
  }

  const countText = notes.length ? `${String(notes.length).padStart(4, '0')} NOTES` : '';
  return renderLayout({
    title: activeTag ? `#${activeTag}` : '',
    metaText: countText,
    content: `${tagBar}${body}`,
    rootPrefix,
  });
}

export function renderNotePage({ note, rootPrefix = '../../' }) {
  const tagLinks = note.tags
    .map((t) => `<a href="${rootPrefix}tags/${encodeURIComponent(t)}/">#${escapeHtml(t)}</a>`)
    .join(' ');

  const metaParts = [
    note.date ? `<span>${escapeHtml(note.date)}</span>` : '',
    tagLinks ? `<span>${tagLinks}</span>` : '',
  ].filter(Boolean);

  const content = `
    <article>
      <header class="article-header">
        <h1 class="article-title">${escapeHtml(note.title)}</h1>
        ${metaParts.length ? `<div class="article-meta">${metaParts.join('')}</div>` : ''}
      </header>
      <div class="article-body">
        ${note.html}
      </div>
      <a class="back-link" href="${rootPrefix}">← INDEX</a>
    </article>
  `;

  return renderLayout({
    title: note.title,
    metaText: note.date || '',
    content,
    rootPrefix,
  });
}
