import katex from "katex";

const PATTERN = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\$[^$\n]+?\$|\\\([\s\S]+?\\\))/g;

function render(src, display) {
  try {
    return katex.renderToString(src, { displayMode: display, throwOnError: false });
  } catch {
    return src;
  }
}

/** Hiển thị văn bản có công thức LaTeX ($...$, \(...\), \[...\], $$...$$). */
export default function MathText({ text, className }) {
  const parts = text.split(PATTERN);
  return (
    <span className={className}>
      {parts.map((p, i) => {
        if (i % 2 === 0) return <span key={i}>{p}</span>;
        let display = false, body = p;
        if (p.startsWith("$$")) { display = true; body = p.slice(2, -2); }
        else if (p.startsWith("\\[")) { display = true; body = p.slice(2, -2); }
        else if (p.startsWith("\\(")) body = p.slice(2, -2);
        else body = p.slice(1, -1);
        return <span key={i} dangerouslySetInnerHTML={{ __html: render(body, display) }} />;
      })}
    </span>
  );
}
