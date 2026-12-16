export const CITE = /មាត្រា\s*([0-9០-៩]+)/g;

// Khmer digits -> int, so citations match source article numbers.
export const toInt = (s) =>
  parseInt([...s].map((c) => (c >= "០" && c <= "៩" ? c.charCodeAt(0) - 0x17e0 : c)).join(""), 10);

export const articleNumber = (s) => s.metadata?.article_number ?? s.metadata?.article;
